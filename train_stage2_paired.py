"""Independent P2.10 paired-from-scratch entry, with absolute-epoch continuation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch
import torchvision
from torch.utils.data import DataLoader

from data.stage1_dataset import image_paths
from data.stage2_recovery_dataset import RecoveryDataset, audit_pairs
from stage1 import lr_factor, seed_worker
from stage2_author_v2_diagnostics import verify_frozen
from stage2_paired import MARKERS, paired_step, save_package, load_package, weighted_losses
from stage2_paired_eval import evaluate
from stage2_recovery import rng_fingerprints
from train_stage1 import now, sha256, write_json
from train_stage2_author_v2 import SOURCE_FILES, finish
from train_stage2_recovery import prepare, BRANCH_SOURCES, output_directory, P50_SHA256

EXTRA = ('stage2_paired.py','stage2_paired_eval.py','train_stage2_paired.py')


def paired_inventory(entries, ref_root):
    pairs = audit_pairs(entries,ref_root)
    rows = []
    for p in entries:
        q = pairs[p]['reference']
        if p.name != q.name or p.samefile(q):
            raise ValueError(f'Expected distinct files with the same name: {p}, {q}')
        rows.append(dict(filename=p.name, raw_sha256=sha256(p), ref_sha256=sha256(q),
                         size=pairs[p]['size'], padding=pairs[p]['padding']))
    canonical = json.dumps(sorted(rows,key=lambda r:r['filename']),sort_keys=True,separators=(',',':')).encode()
    return pairs,rows,hashlib.sha256(canonical).hexdigest()


def train(parts, config, dataset, probes, pairs, device, out, start, end):
    model,opt,scheduler = parts
    step = start*config['steps_per_epoch']
    if not start:
        if not (out/'checkpoint_source.json').is_file():
            raise ValueError('Missing initialization record')
        initial_sha = save_package(out/'epoch_0000.pth',parts,config,0,0)
        initial_eval = out/'E0'
        initial_eval.mkdir()
        write_json(initial_eval/'checkpoint_source.json',dict(path=str((out/'epoch_0000.pth').resolve()),
            sha256=initial_sha,epoch=0,global_step=0,profile=model.profile))
        evaluate(model,probes,pairs,device,initial_eval)
        verify_frozen(model,config['frozen_sha256'])
        finish(initial_eval,'evaluation completed',0,len(probes),epoch=0)
    loader = DataLoader(dataset,batch_size=2,shuffle=True,num_workers=0,worker_init_fn=seed_worker)
    if len(loader) != config['steps_per_epoch']:
        raise ValueError('Dataset/epoch length changed')
    processed = 0
    with (out/'metrics.jsonl').open('x',encoding='utf-8',buffering=1) as log:
        for epoch in range(start+1,end+1):
            lr = opt.param_groups[0]['lr']
            if lr != .0001*lr_factor(epoch-1,100,100) or scheduler.get_last_lr()!=[lr] or scheduler.last_epoch!=epoch-1:
                raise ValueError('Unexpected paired LR boundary')
            for item in loader:
                step += 1
                marked = step in MARKERS
                raw,diag,images = paired_step(model,opt,item['Xu'].to(device),item['Reference'].to(device),marked)
                record = dict(epoch=epoch,global_step=step,lr=lr,raw=raw,weighted=weighted_losses(raw,model.profile),
                              paths=item['Xu_path'],crop_xy=torch.stack(item['crop_xy'],1).tolist())
                if marked:
                    diag['frozen'] = verify_frozen(model,config['frozen_sha256'])
                    folder = out/f'step_{step:06}'
                    folder.mkdir()
                    for i,img in enumerate(images):
                        Image.fromarray(img).save(folder/f'pair_{i}.png')
                    write_json(folder/'diagnostics.json',dict(record,**diag))
                    if step == 1:
                        initial = dict(diag,updates={b:dict(l2=0.,relative=0.) for b in ('C','D')})
                        write_json(out/'step_000000.json',dict(record,global_step=0,epoch=0,**initial,
                            observation='pre-first-update, first training batch', panels='step_000001'))
                log.write(json.dumps(record,allow_nan=False)+'\n')
                processed += len(item['Xu_path'])
            verify_frozen(model,config['frozen_sha256'])
            scheduler.step()
            digest = save_package(out/f'epoch_{epoch:04}.pth',parts,config,epoch,step)
            print(f'E{epoch} step={step} sha256={digest}',flush=True)
    finish(out,'completed' if end==200 else 'paused at epoch boundary',step,processed,epoch=end,checkpoint_sha256=digest)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['train','evaluate'])
    for name in ('underwater-root','reference-root','underwater-manifest','probe-manifest','inventory','source-config',
                 'stage1-checkpoint','vgg-weights','clip-weights','output-root'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--profile',choices=['R4-Ref','R5-Ref'],required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--pair-sha256',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--expected-epoch',type=int,choices=range(201),metavar='E')
    p.add_argument('--checkpoint-sha256')
    p.add_argument('--end-epoch',type=int,default=20,choices=range(1,201),metavar='E')
    return p


def run(a):
    restoring = a.checkpoint is not None
    if (restoring != bool(a.checkpoint_sha256) or restoring != (a.expected_epoch is not None)
            or a.command=='evaluate' and not restoring):
        raise ValueError('Checkpoint, expected epoch and expected digest are required together')
    if a.command=='train' and restoring and a.end_epoch<=a.expected_epoch:
        raise ValueError('End must follow source epoch')
    protected = [p for k,p in vars(a).items() if isinstance(p,Path) and k!='output_root']
    out = output_directory(a,protected)
    root = Path(__file__).resolve().parent
    sources = (*SOURCE_FILES,*BRANCH_SOURCES,*EXTRA)
    record = dict(run_id=a.run_id,start_utc=now(), argv=sys.argv,cwd=str(Path.cwd()),executable=sys.executable,
                  python=sys.version,versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,
                  numpy=np.__version__,Pillow=pillow_version),source_sha256={n:sha256(root/n) for n in sources},
                  source_snapshot={n:(root/n).read_text(encoding='utf-8') for n in sources})
    write_json(out/'run.json',record)
    try:
        entries,_,device,model,opt,sched,cfg = prepare(a,record)
        cfg.pop('parent_sha256')  # prepare() creates fresh C/D and a fresh optimizer. No E5 load occurs.
        pairs,rows,digest = paired_inventory(entries,a.reference_root)
        write_json(out/'pair_manifest.json',dict(sha256=digest,reference_root=a.reference_root.resolve(),pairs=rows))
        if digest!=a.pair_sha256 or sha256(a.probe_manifest)!=P50_SHA256:
            raise ValueError('Paired dataset or fixed P50 digest mismatch')
        if [r['raw_sha256'] for r in rows]!=[r['sha256'] for r in cfg['parent_training']['data']]:
            raise ValueError('Raw content differs from authenticated history')
        probes = image_paths(a.underwater_root.resolve(),a.probe_manifest)
        if len(probes)!=50 or not set(probes)<=set(pairs):
            raise ValueError('Invalid fixed P50')
        cfg.update(pair_sha256=digest,reference_root=str(a.reference_root.resolve()),probe_sha256=P50_SHA256,
                   initialization='fresh formal factory D then C',reference_hypothesis='UVTD same-name Reference')
        write_json(out/'effective_config.json',dict(mode=a.command,training=cfg))
        parts = model,opt,sched
        epoch = a.expected_epoch if restoring else 0
        step = load_package(a.checkpoint,a.checkpoint_sha256,parts,cfg,epoch) if restoring else 0
        verify_frozen(model,cfg['frozen_sha256'])
        write_json(out/'checkpoint_source.json',dict(path=str(a.checkpoint.resolve()) if restoring else None,
            sha256=a.checkpoint_sha256,epoch=epoch,global_step=step,rng=rng_fingerprints(),
            factory_initial_cd=cfg['parent_training']['initial_cd'],adam_state_entries=len(opt.state),
            scheduler=sched.state_dict(),frozen_sha256=cfg['frozen_sha256']))
        if a.command=='train':
            train(parts,cfg,RecoveryDataset(entries,pairs),probes,pairs,device,out,epoch,a.end_epoch)
        else:
            evaluate(model,probes,pairs,device,out)
            verify_frozen(model,cfg['frozen_sha256'])
            finish(out,'evaluation completed',step,50,epoch=epoch)
    except Exception as error:
        write_json(out/'failure.json',dict(end_utc=now(),error=repr(error)))
        raise


if __name__=='__main__':
    run(parser().parse_args())
