"""Bounded Stage 1 factorial diagnostic. Use separate training and probe images."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from data.stage1_dataset import image_paths, prepare_image
from stage1 import build_model, make_optimizer, make_scheduler, save_checkpoint, seed_everything, train_step
from train_stage1 import now, provenance, sha256, write_json


def tile(path, water, rng=None):
    with Image.open(path) as im:
        im, _ = prepare_image(im, allow_uvtd_reflect=water)
        w, h = im.size
    if rng is None:
        x, y = (w-256)//2, (h-256)//2
    else:
        x, y = rng.randrange(w-255), rng.randrange(h-255)
    return {'path': str(path), 'water': water, 'xy': [x, y]}


def pixels(spec):
    x, y = spec['xy']
    with Image.open(spec['path']) as im:
        im, _ = prepare_image(im, allow_uvtd_reflect=spec['water'])
        return np.array(im.crop((x, y, x+256, y+256)), dtype=np.uint8)


def batch(specs, device):
    arr = np.stack([pixels(spec) for spec in specs])
    digest = hashlib.sha256(arr.tobytes()).hexdigest()
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device).float()
    return x.div_(255).sub_(0.5).div_(0.5), digest


def fingerprint(module):
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def diagnose(model, probes, device, out):
    model.eval()
    out.mkdir()
    scores = []
    for i, (air, water) in enumerate(probes):
        a, _ = batch([air], device)
        u, _ = batch([water], device)
        # Fixed RGB attenuation plus veiling light on exactly the same pixels.
        veil = a.new_tensor([0.05, 0.42, 0.50]).view(1, 3, 1, 1)
        rows = []
        def save_row(name, source, output):
            diff = (output-source).abs().mean().item()
            lum = (output.add(1)*127.5 * output.new_tensor([0.2126,0.7152,0.0722]).view(1,3,1,1)).sum(1)
            span = (torch.quantile(lum, .95)-torch.quantile(lum, .05)).item()
            scores.append(dict(pair=i, kind=name, l1=diff, span_p95_p05=span,
                               cosine=F.cosine_similarity(source.flatten(1),output.flatten(1)).item()))
            joined = torch.cat([source, output], dim=3)[0].permute(1,2,0)
            rows.append(joined.add(1).mul(127.5).clamp(0,255).round().byte().cpu().numpy())
        for alpha in (0., .35, .7):
            inp = ((1-alpha)*(a+1)/2 + alpha*veil)*2-1
            save_row('air_{}'.format(alpha), inp, model.G(model.E(inp)))
        fa, fu = model.E(a), model.E(u)
        save_row('water', u, model.G(fu))
        # Left column gives a pixel-space comparison cue for the latent blend.
        save_row('interpolated', (a+u)/2, model.G([(x+y)/2 for x,y in zip(fa,fu)]))
        Image.fromarray(np.concatenate(rows)).save(out / 'pair_{}.png'.format(i))
    write_json(out/'scores.json', scores)


def run(args, out, progress):
    if not 1 <= args.steps <= 100:
        raise ValueError('steps must be between 1 and 100')
    device = torch.device('cuda:0')
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    meta = provenance(args)
    meta.update(device=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), source=Path(__file__).read_text(encoding='utf8'),
                determinism_warn_only=True, data_source=args.air_source, tf32=False, batch_per_domain=2, crop=256,
                lr=1e-4, adam_betas=[.5,.999], ranking_margin=1,
                vgg_sha256=sha256(args.vgg), start=now())
    if meta['vgg_sha256'] != 'dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44':
        raise ValueError('Unexpected VGG19 digest')
    write_json(out/'run.json',meta)
    waters = image_paths(args.water_root, args.water_manifest)
    airs = image_paths(args.air_root,args.air_manifest)
    eval_a = image_paths(args.air_root,args.probe_air)
    eval_u = image_paths(args.water_root,args.probe_water)
    if set(airs) & set(eval_a) or len(eval_a) != len(eval_u):
        raise ValueError('Require separate training photos and matched probe counts')
    if args.water_manifest and set(waters) & set(eval_u):
        raise ValueError('Water training and probe manifests overlap')
    rng = random.Random(args.seed)
    eligible = sorted(set(waters)-set(eval_u))
    seq = rng.sample(eligible, 2*args.steps)
    plan = []
    for i in range(args.steps):
        plan.append({'air':[tile(rng.choice(airs),False,rng) for _ in range(2)],
                     'water':[tile(p,True,rng) for p in seq[2*i:2*i+2]]})
    probes = [(tile(a,False),tile(u,True)) for a,u in zip(eval_a,eval_u)]
    write_json(out/'plan.json',dict(batches=plan,probes=probes,air_pool=airs,
               files={str(p):sha256(p) for p in set(seq+airs+eval_a+eval_u)}))
    initial = {}
    batches = []
    for arm, init, ranking in [('A','constructor','legacy'),('B','constructor','author-backup'),
                               ('C','author-factory','legacy'),('D','author-factory','author-backup')]:
        progress.update(arm=arm, completed_steps=0)
        sub = out/arm
        sub.mkdir()
        seed_everything(args.seed)
        model = build_model(args.vgg, device, init)
        g = fingerprint(model.G)
        if initial.setdefault(init,g) != g:
            raise RuntimeError('Paired initial states differ')
        opt = make_optimizer(model.G)
        scheduler = make_scheduler(opt)
        cfg = dict(arm=arm, init=init, ranking_protocol=ranking, initial_G=g,
                   vgg=meta['vgg_sha256'], plan=sha256(out/'plan.json'), seed=args.seed,
                   init_gain=.02 if init=='author-factory' else None, start_utc=now())
        write_json(sub/'config.json',cfg)
        with (sub/'steps.jsonl').open('x',encoding='utf8') as log:
            for step in range(args.steps+1):
                if step:
                    a, ah = batch(plan[step-1]['air'],device)
                    u, uh = batch(plan[step-1]['water'],device)
                    if arm == 'A':
                        batches.append((ah,uh))
                    elif (ah,uh) != batches[step-1]:
                        raise RuntimeError('Batch pixels differ across arms')
                    loss = train_step(model,opt,a,u,ranking)
                    progress['completed_steps'] = step
                    print(json.dumps(dict(step=step,air=ah,water=uh,**loss)),file=log,flush=True)
                if step in {0,1,10,50,100,args.steps}:
                    ck = sub/'step_{:03d}.pth'.format(step)
                    save_checkpoint(ck,model,opt,scheduler,0,step,cfg)
                    write_json(ck.with_suffix('.json'),dict(step=step,sha256=sha256(ck)))
                if step in {0,10,50,100,args.steps}:
                    diagnose(model,probes,device,sub/'probe_{:03d}'.format(step))
        write_json(sub/'end.json',dict(end_utc=now(),steps=args.steps,processed_per_domain=2*args.steps,
                   skipped=0,failed=0,status='completed'))
        del model,opt,scheduler
        print(arm,'completed',flush=True)

    # Compare trained diagnostic outputs with the same probes on two fixed SADs.
    for name, path in [('old_epoch100',args.old_g),('released_SAD',args.released_g)]:
        source = torch.load(path,map_location='cpu',weights_only=False)
        state = source['G'] if name=='old_epoch100' else source
        model = build_model(args.vgg,device,'constructor')
        model.G.load_state_dict(state,strict=True)
        diagnose(model,probes,device,out/name)
        write_json(out/name/'source.json',dict(path=str(path),sha256=sha256(path)))
        del source,state,model


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('water-root','air-root','air-manifest','probe-water','probe-air','vgg','old-g','released-g','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--water-manifest',type=Path,help='Optional explicit diagnostic training pool')
    p.add_argument('--air-source',required=True)
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--seed',type=int,default=20261203)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    progress = {}
    try:
        run(args,args.output,progress)
    except Exception as exc:
        write_json(args.output/'failure.json',dict(end_utc=now(),error=repr(exc),**progress))
        raise
    write_json(args.output/'end.json',dict(status='completed',end_utc=now(),arms=4,steps_per_arm=args.steps,
               processed_per_domain=8*args.steps,failed=0,skipped=0))
