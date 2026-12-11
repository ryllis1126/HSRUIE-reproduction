"""One local real-pair update per profile using explicitly identified smoke weights."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
from data.stage2_recovery_dataset import RecoveryDataset, audit_pairs
from stage1 import seed_everything
from stage2 import make_optimizer, CLIP_RN50_SHA256
from stage2_author_v2 import build_model
from stage2_author_v2_diagnostics import frozen_fingerprints, verify_frozen
from stage2_recovery import RecoveryModel, rng_fingerprints
from stage2_paired import paired_step, weighted_losses
from stage2_paired_eval import evaluate
from train_stage1 import sha256, write_json, now
from train_stage2 import state_fingerprint
from train_stage2_author_v2 import VGG_SHA256
from train_stage2_recovery import G100_SHA256


def main():
    p = argparse.ArgumentParser()
    for key in ('raw','reference','vgg','clip','g','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    hashes = {k:sha256(getattr(a,k)) for k in ('vgg','clip','g')}
    if hashes['vgg'] != VGG_SHA256 or hashes['clip'] != CLIP_RN50_SHA256 or hashes['g'] not in (
            G100_SHA256,'0d66726fbf23257dead2328bd41afa90fcc145cdc5a41b9d4585a80315c1b63b'):
        raise ValueError('Smoke weight SHA mismatch')
    paths = [a.raw.resolve()/n for n in ('4683.bmp','1059.bmp')]
    pairs = audit_pairs(a.raw.resolve().glob('*.bmp'),a.reference)
    ds = RecoveryDataset(paths,{p:pairs[p] for p in paths})
    result = dict(start=now(), device=torch.cuda.get_device_name(), weights=hashes, pairs=len(pairs), profiles={})
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for profile in ('R4-Ref','R5-Ref'):
        seed_everything(20261206)
        base = build_model(a.vgg,a.clip,a.g,'cuda:0','paper',expected_g_sha256=hashes['g'])
        model = RecoveryModel(base,profile)
        initial = {k:state_fingerprint(getattr(model,k)) for k in ('C','D')}
        if result['profiles'] and initial != result['profiles']['R4-Ref']['initial']:
            raise RuntimeError('Initial weights differ')
        batch = [ds[i] for i in range(2)]
        xu,ref = (torch.stack([s[key] for s in batch]).cuda() for key in ('Xu','Reference'))
        opt = make_optimizer(model)
        frozen = frozen_fingerprints(model)
        eval_dir = a.output / (profile+'-E0')
        eval_dir.mkdir()
        eval_rng = rng_fingerprints()
        evaluate(model,paths,pairs,'cuda:0',eval_dir)
        assert eval_rng == rng_fingerprints()
        torch.cuda.reset_peak_memory_stats()
        rng = rng_fingerprints()
        raw,diag,imgs = paired_step(model,opt,xu,ref,True)
        assert rng == rng_fingerprints() and diag['gradients']['rec']['C'] > 0
        verify_frozen(model,frozen)
        result['profiles'][profile] = dict(initial=initial, frozen=frozen, raw=raw,weighted=weighted_losses(raw,profile),
            paths=[s['Xu_path'] for s in batch],xy=[s['crop_xy'] for s in batch], diagnostic=diag,
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
        for i,img in enumerate(imgs):
            Image.fromarray(img).save(a.output/f'{profile}-{i}.png')
        def weights(m):
            return torch.cat([p.detach().cpu().reshape(-1) for net in (m.C,m.D) for p in net.parameters()])
        observed = weights(model)
        del model,opt,base
        torch.cuda.empty_cache()
        controls = []
        for repeat in range(2):
            seed_everything(20261206)
            base = build_model(a.vgg,a.clip,a.g,'cuda:0','paper',expected_g_sha256=hashes['g'])
            plain = RecoveryModel(base,profile)
            assert initial == {k:state_fingerprint(getattr(plain,k)) for k in ('C','D')}
            plain_opt = make_optimizer(plain)
            plain_loss,_,_ = paired_step(plain,plain_opt,xu,ref,False)
            assert plain_loss == raw
            controls.append(weights(plain))
            del base,plain,plain_opt
            torch.cuda.empty_cache()
        result['profiles'][profile].update(observed_plain_max_abs=(observed-controls[0]).abs().max().item(),
            plain_plain_max_abs=(controls[0]-controls[1]).abs().max().item())
    result['end'] = now()
    write_json(a.output/'smoke.json',result)


if __name__=='__main__':
    main()
