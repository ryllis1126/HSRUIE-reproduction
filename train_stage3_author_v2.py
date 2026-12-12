"""Independent P3.0 entry point. No implicit dataset scans or network downloads."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from torch.utils.data import DataLoader

from data.stage1_dataset import image_paths
from data.stage3_dataset import (Stage3Dataset, EXCLUDED_SAMPLE_STEMS, PALETTE,
                                 PREPROCESS_VERSION, read_stems)
from stage1 import seed_everything
from stage3_author_v2 import (build, upstream, new_task, make_optimizer, make_scheduler, task_loss,
                              train_step, check_boundary, save_epoch, restore_epoch, read_epoch,
                              load_modules, P50_SHA256)
from stage3_eval import evaluate, export, probes
from train_stage2_recovery import output_directory
from train_stage3 import now, write_json, smoke, sha256

ROOT = Path(__file__).resolve().parent
SOURCES = ('stage3_author_v2.py','train_stage3_author_v2.py','stage3_eval.py','stage3.py',
           'train_stage3.py','data/stage3_dataset.py','stage1.py','data/stage1_dataset.py',
           'models/FEM.py','models/DenseNet.py','models/networks.py','models/NEDB_IN.py',
           'models/vggloss.py','unet_test/nets/unet.py','unet_test/nets/vgg.py',
           'stage2_author_v2.py','stage2_paired.py','stage2_paired_eval.py',
           'stage2_author_v2_diagnostics.py','compare_stage1.py','train_stage2_recovery.py')


def make_splits(names, pinned, out, seed):
    valid = set(names)-EXCLUDED_SAMPLE_STEMS
    keep = set(pinned)-EXCLUDED_SAMPLE_STEMS
    if len(set(names)) != len(names) or not keep <= valid:
        raise ValueError('Duplicates or unknown probe stems')
    free = sorted(valid-keep)
    random.Random(seed).shuffle(free)
    n = len(valid)
    train_n = 2*round(.4*n)
    val_n = round(.1*n)
    if not len(keep) <= train_n < n-val_n or not val_n:
        raise ValueError('Insufficient samples for 80/10/10')
    hold = n-train_n
    groups = dict(train=sorted(keep | set(free[hold:])),val=sorted(free[:val_n]),
                  test=sorted(free[val_n:hold]))
    for key,stems in groups.items():
        with (out/(key+'.txt')).open('x',encoding='utf-8') as f:
            f.writelines(stem+'.bmp\n' for stem in stems)
    return {k:len(v) for k,v in groups.items()}


def read_splits(directory):
    splits = {k:read_stems(directory/(k+'.txt')) for k in ('train','val','test')}
    names = [s for group in splits.values() for s in group]
    if any(not s.isascii() or not s.isdecimal() for s in names):
        raise ValueError('Expected UVTD numeric stems')
    if len(set(names)) != len(names):
        raise ValueError('Overlapping semantic splits')
    if len(splits['train']) % 2:
        raise ValueError('Use an even train count for batch 2 with no omitted samples')
    return splits


def manifest50(path):
    if sha256(path) != P50_SHA256:
        raise ValueError('Use the original P50 manifest')
    return [Path(line).stem for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest='command',required=True)
    for name in ('split','smoke','train','train-evaluator','p50','evaluate','export'):
        sub = subs.add_parser(name)
        sub.add_argument('--run-id',required=True)
        sub.add_argument('--output-root',required=True,type=Path)
        sub.add_argument('--seed',type=int,default=20261212)
        if name in ('split','smoke','export'):
            sub.add_argument('--manifest',type=Path,required=True)
        if name in ('split','p50'):
            sub.add_argument('--probe-manifest',type=Path,required=True)
        if name == 'split':
            continue
        sub.add_argument('--device',default='cuda:0')
        sub.add_argument('--raw-root',type=Path,required=True)
        if name not in ('p50','export'):
            sub.add_argument('--mask-root',type=Path,required=True)
        if name != 'train-evaluator':
            for arg in ('stage1-checkpoint','stage2-checkpoint','vgg-weights'):
                sub.add_argument('--'+arg,type=Path,required=True)
        if name in ('train','train-evaluator','evaluate'):
            sub.add_argument('--splits',type=Path,required=True)
        if name in ('train','train-evaluator','smoke'):
            sub.add_argument('--vgg16-weights',type=Path)
        if name == 'smoke':
            sub.add_argument('--substitute',action='store_true',
                              help='Only this diagnostic accepts bare published NC and SAD')
        if name in ('train','train-evaluator'):
            sub.add_argument('--end-epoch',type=int,required=True,choices=range(1,101),metavar='1..100')
            sub.add_argument('--resume',type=Path)
        if name in ('train','p50','export','evaluate'):
            sub.add_argument('--variant',choices='BCD' if name=='train' else 'ABCD',default='D')
        if name in ('p50','export','evaluate'):
            sub.add_argument('--checkpoint',type=Path,help='Required for B/C/D. Omit for A.')
        if name in ('p50','evaluate'):
            sub.add_argument('--examples',type=int,default=8)
        if name=='p50':
            sub.add_argument('--with-fd',action='store_true')
        if name=='evaluate':
            sub.add_argument('--subset',choices=['val','test'],default='val')
            mode = sub.add_mutually_exclusive_group(required=True)
            mode.add_argument('--evaluator',type=Path,help='Independent train-evaluator epoch')
            mode.add_argument('--guide',action='store_true',help='Joint T diagnostic only')
    return p


def runtime(device):
    cuda = device.type=='cuda'
    return dict(device=str(device),gpu=torch.cuda.get_device_name(device) if cuda else None,
                torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                python=sys.version,numpy=np.__version__,pillow=PIL.__version__,
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                cpu_threads=torch.get_num_threads(),deterministic_cudnn=True,tf32=False,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled())


def loader_for(a,stems,shuffle):
    dataset = Stage3Dataset(a.raw_root,a.mask_root,stems,ignore_index=255)
    return DataLoader(dataset,batch_size=2,shuffle=shuffle,num_workers=0,
                      pin_memory=a.device.startswith('cuda'))


def train(a,model,device,cfg,out):
    raw = cfg['role']=='raw-evaluator'
    loader = loader_for(a,cfg['splits']['train'],True)
    cfg['steps'] = len(loader)
    opt = (torch.optim.Adam(model.parameters(),lr=1e-4,betas=(.5,.999))
           if raw else make_optimizer(model))
    sch = make_scheduler(opt,50,50)
    start,step = 0,0
    parent = {}
    if a.resume:
        start,step = restore_epoch(a.resume,model,opt,sch,cfg,parent)
    if a.end_epoch <= start:
        raise ValueError('End epoch must follow restored epoch')
    write_json(out/'effective_config.json',dict(training=cfg,parent=parent))
    model.train()
    with (out/'metrics.jsonl').open('x',encoding='utf-8',buffering=1) as log:
        for epoch in range(start+1,a.end_epoch+1):
            check_boundary(opt,sch,epoch-1)
            lr = opt.param_groups[0]['lr']
            losses = []
            for batch in loader:
                x,y = batch['Xu'].to(device),batch['target'].to(device)
                if raw:
                    opt.zero_grad(set_to_none=True)
                    loss = task_loss(model((x+1)*.5),y,255)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),math.inf,error_if_nonfinite=True)
                    opt.step()
                    row = dict(ce=loss.item())
                else:
                    row = train_step(model,opt,x,y,255,audit=(step==0))
                step += 1
                losses.append(row['ce'])
                row.update(epoch=epoch,global_step=step,lr=lr,paths=batch['Xu_path'],
                           crop=[json.loads(t)['crop_xy'] for t in batch['metadata']],
                           valid_pixels=int(batch['valid'].sum()))
                log.write(json.dumps(row,allow_nan=False)+'\n')
            sch.step()
            digest = save_epoch(out/f'epoch_{epoch:04d}.pth',model,opt,sch,cfg,epoch,step)
            print(f'E{epoch} step={step} lr={lr:.7g} CE={np.mean(losses):.6f} {digest}',flush=True)
    return dict(epoch=epoch,global_step=step,processed=(epoch-start)*len(loader.dataset),
                checkpoint_sha256=digest)


def run_eval(a,device,parts,distortion,sources,splits,out):
    if (a.variant=='A') != (a.checkpoint is None):
        raise ValueError('Only A runs without a Stage 3 checkpoint')
    guide = getattr(a,'guide',False)
    if guide and a.variant=='A':
        raise ValueError('A has no joint guide. Use an independent evaluator.')
    model = build(parts,a.variant,task_required=guide)
    meta = dict(variant=a.variant,sources=sources)
    if a.checkpoint:
        pkg,digest = read_epoch(a.checkpoint,'enhance')
        cfg = pkg['config']
        if (cfg['variant'] != a.variant or cfg['sources'] != sources
                or (splits and cfg['splits'] != splits)):
            raise ValueError('Wrong variant, upstream or semantic split')
        load_modules(model,pkg,skip_task=not guide)
        meta.update(checkpoint_sha256=digest,epoch=pkg['epoch'])
        del pkg
    model.to(device).eval()
    if a.command=='evaluate':
        if guide:
            task = model.T
            meta['evaluation'] = 'joint guide only'
        else:
            pkg,digest = read_epoch(a.evaluator,'raw-evaluator')
            if pkg['config']['splits'] != splits:
                raise ValueError('Evaluator trained using a different split')
            task = new_task()
            load_modules(task,pkg)
            meta.update(evaluation='independent Raw U-Net',evaluator_sha256=digest,
                        evaluator_epoch=pkg['epoch'])
            del pkg
            task.to(device).requires_grad_(False).eval()
        paths = [a.raw_root/(stem+'.bmp') for stem in splits[a.subset]]
        meta.update(subset=a.subset,stems=splits[a.subset])
        write_json(out/'effective_config.json',meta)
        evaluate(model,task,paths,a.mask_root,out,device,a.examples)
    elif a.command=='p50':
        meta.update(stems=manifest50(a.probe_manifest),probe_sha256=P50_SHA256)
        paths = image_paths(a.raw_root,a.probe_manifest)
        write_json(out/'effective_config.json',meta)
        probes(model,paths,out,device,a.examples,distortion.to(device) if distortion is not None else None)
    else:
        paths = image_paths(a.raw_root,a.manifest)
        write_json(out/'effective_config.json',meta)
        export(model,paths,out,device)
    return dict(processed=len(paths))


def execute(a,out,record):
    if a.command=='split':
        names = [Path(s.strip()).stem for s in a.manifest.read_text(encoding='utf-8-sig').splitlines()
                 if s.strip()]
        counts = make_splits(names,manifest50(a.probe_manifest),out,a.seed)
        read_splits(out)
        return dict(counts=counts,processed=sum(counts.values()))
    device = torch.device(a.device)
    if device.type not in ('cpu','cuda') or device.type=='cuda' and device.index is None:
        raise ValueError('Use cpu or an explicit cuda:N')
    if device.type=='cuda':
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(4)
    seed_everything(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    splits = read_splits(a.splits) if hasattr(a,'splits') else None
    sources = None
    if a.command!='train-evaluator':
        parts,fd,sources = upstream(a.vgg_weights,a.stage1_checkpoint,a.stage2_checkpoint,
                                    with_fd=getattr(a,'with_fd',False),
                                    substitute=getattr(a,'substitute',False))
    if a.command in ('evaluate','export','p50'):
        return run_eval(a,device,parts,fd,sources,splits,out)
    raw = a.command=='train-evaluator'
    variant = getattr(a,'variant',None if raw else 'D')
    model = (new_task(a.vgg16_weights) if raw else build(parts,variant,a.vgg16_weights)).to(device)
    cfg = dict(role='raw-evaluator' if raw else 'enhance',variant=variant,seed=a.seed,
               sources=sources,runtime=runtime(device),source_sha256=record['source_sha256'],
               raw_root=str(a.raw_root.resolve()),mask_root=str(a.mask_root.resolve()),
               splits=splits,preprocessing=PREPROCESS_VERSION,ignore_index=255,
               palette=[list(rgb) for rgb in sorted(PALETTE,key=PALETTE.get)],
               batch_size=2,crop=256,lr=1e-4,epochs=[50,50],betas=[.5,.999],workers=0,
               task='VGG16 U-Net 8 logits, RGB [0,1], joint CE' if not raw else 'independent Raw CE',
               vgg16_sha256=sha256(a.vgg16_weights) if a.vgg16_weights else None)
    if a.command=='smoke':
        stems = read_stems(a.manifest)
        if len(stems)!=2:
            raise ValueError('Use exactly two smoke samples')
        cfg.update(mode='smoke',role='diagnostic',stems=stems)
        write_json(out/'effective_config.json',cfg)
        opt = make_optimizer(model)
        result = smoke(model,opt,make_scheduler(opt),loader_for(a,stems,False),device,out,cfg)
        write_json(out/'smoke.json',result)
        return dict(processed=2,substitute=a.substitute,ce=result['ce'])
    return train(a,model,device,cfg,out)


def run(a):
    protected = [p for k,p in vars(a).items() if isinstance(p,Path) and k!='output_root']
    out = output_directory(a,protected)
    record = dict(start=now(),args=vars(a),argv=sys.argv,executable=sys.executable,cwd=str(Path.cwd()),
                  purpose='Stage 3 Eq.15 / Table VII',python=sys.version,
                  source_sha256={n:sha256(ROOT/n) for n in SOURCES},
                  source_snapshot={n:(ROOT/n).read_text(encoding='utf-8') for n in SOURCES})
    write_json(out/'run.json',record)
    try:
        result = execute(a,out,record)
        if getattr(a,'device','').startswith('cuda'):
            result.update(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                          peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        write_json(out/'result.json',dict(end=now(),failed=0,skipped=0,**result))
        print(out,result,flush=True)
    except Exception as exc:
        write_json(out/'failure.json',dict(end=now(),error=repr(exc)))
        raise


if __name__=='__main__':
    run(parser().parse_args())
