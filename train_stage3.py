"""Independent Stage3 data/source checks, one-batch smoke and epoch-boundary training.

No legacy Options, downloads, implicit splits or writes to original data/checkpoints.
"""
import argparse
import copy
import json
import math
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision
from torch.utils.data import DataLoader

from data.stage3_dataset import (CLASS_NAMES, PALETTE, PREPROCESS_VERSION, Stage3Dataset,
                                 check_labels, label_inventory, read_stems)
from stage1 import seed_everything, seed_worker
from stage3 import (BRANCHES, CODE_VERSION, FORMAL_STAGE2_SHA256, FROZEN, TRAINABLE,
                    build_model, load_checkpoint, make_optimizer, make_scheduler,
                    read_sources, save_checkpoint, sha256, train_step)


SOURCE_FILES = ('stage3.py','train_stage3.py','data/stage3_dataset.py',
                'stage1.py','stage2.py','data/stage1_dataset.py','models/FEM.py',
                'models/DenseNet.py','models/NEDB_IN.py','models/vggloss.py',
                'models/networks.py','unet_test/nets/unet.py','unet_test/nets/vgg.py')


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    with open(path,'x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,default=str,allow_nan=False)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('data-check','source-check','smoke','train'),required=True)
    p.add_argument('--raw-root',type=Path)
    p.add_argument('--mask-root',type=Path)
    p.add_argument('--manifest',type=Path,help='Smoke only; explicit stems or BMP basenames')
    p.add_argument('--train-manifest',type=Path)
    p.add_argument('--val-manifest',type=Path)
    p.add_argument('--split-protocol',help='User-approved split provenance; no automatic split')
    p.add_argument('--expected-label-count',type=int,default=5379)
    p.add_argument('--ignore-index',type=int,default=255,help='Approved padding-only255; original white is Class_7')
    p.add_argument('--vgg-weights',type=Path)
    p.add_argument('--stage1-checkpoint',type=Path)
    p.add_argument('--stage2-checkpoint',type=Path)
    p.add_argument('--stage2-config',type=Path,help='Independent Stage2 effective_config.json')
    p.add_argument('--stage2-sha256',default=FORMAL_STAGE2_SHA256)
    p.add_argument('--vgg16-weights',type=Path,help='Optional explicit trusted VGG16; loaded AFTER initialization')
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--fixed-epochs',type=int,default=50)
    p.add_argument('--decay-epochs',type=int,default=50)
    p.add_argument('--num-workers',type=int,default=0)
    p.add_argument('--seed',type=int,default=20261115)
    p.add_argument('--resume',type=Path)
    return p


def provenance(args):
    repo=Path(__file__).resolve().parent
    def git(*argv):
        r=subprocess.run(['git','-C',str(repo),*argv],capture_output=True,text=True)
        return {'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
    return {'start_utc':now(),'purpose':'Stage3 paper p47 Eq15 independent reconstruction',
        'argv':sys.argv,'arguments':vars(args),'cwd':str(Path.cwd()),'python':sys.version,
        'executable':sys.executable,'platform':platform.platform(),
        'versions':{'torch':torch.__version__,'torchvision':torchvision.__version__,
                    'numpy':np.__version__,'Pillow':PIL.__version__,'cuda':torch.version.cuda},
        'git_head':git('rev-parse','HEAD'),'git_status':git('status','--short'),
        'git_diff':git('diff','--','*.py'),
        'source_sha256':{f:sha256(repo/f) for f in SOURCE_FILES},
        'source_snapshot':{f:(repo/f).read_text(encoding='utf-8') for f in SOURCE_FILES},
        'pairing_scope':'No full Raw/Mask pairing audit; selected Dataset accesses validate native sizes',
        'forward':'E/C frozen prefix; LOW-on; MIDDLE(.5DEM+.5SEM); HIGH3SEM; frozen differentiable G; (Xenh+1)/2; VGG16Unet8; CE'}


def cpu_state(value):
    if isinstance(value,torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value,dict): return {k:cpu_state(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return type(value)(cpu_state(v) for v in value)
    return copy.deepcopy(value)


def equal_state(a,b):
    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(equal_state(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)): return type(a)==type(b) and len(a)==len(b) and all(equal_state(x,y) for x,y in zip(a,b))
    return a==b


def smoke(model,optimizer,scheduler,loader,device,run_dir,config):
    batch=next(iter(loader)); x=batch['Xu'].to(device); y=batch['target'].to(device)
    if tuple(x.shape)!=(2,3,256,256) or tuple(y.shape)!=(2,256,256):
        raise ValueError('Real-model smoke requires batch2 RGB/Long masks at256')
    frozen={n:cpu_state(getattr(model,n).state_dict()) for n in FROZEN}
    before={n:cpu_state(model.get_submodule(n).state_dict()) for n in BRANCHES}
    result=train_step(model,optimizer,x,y,config['ignore_index'],audit=True)
    if result['shapes']['Fe']!=[[2,64,256,256],[2,128,128,128],[2,256,64,64]] or result['shapes']['logits']!=[2,8,256,256]:
        raise AssertionError('Original three-scale / task shape contract failed')
    for name in FROZEN:
        m=getattr(model,name)
        if m.training or any(p.requires_grad or p.grad is not None for p in m.parameters()) or not equal_state(frozen[name],m.state_dict()):
            raise AssertionError('Frozen parameter/buffer/mode failure: '+name)
    changed={n:sum(not torch.equal(v,before[n][k]) for k,v in cpu_state(model.get_submodule(n).state_dict()).items()) for n in BRANCHES}
    if not all(changed.values()): raise AssertionError('All four enhancement branches and T must update')
    expected={n:cpu_state(getattr(model,n).state_dict()) for n in TRAINABLE}
    op_state,sch_state=cpu_state(optimizer.state_dict()),cpu_state(scheduler.state_dict())
    path=run_dir/'smoke_checkpoint.pth'
    save_checkpoint(path,model,optimizer,scheduler,0,1,config)
    model.eval()
    with torch.no_grad(): reference=model(x)['logits'].clone()
    expected_rng=(random.random(),np.random.rand(),torch.rand(3))
    with torch.no_grad():
        for n in TRAINABLE:
            for p in getattr(model,n).parameters(): p.zero_()
    optimizer.state.clear(); optimizer.param_groups[0]['lr']=9.; scheduler.last_epoch=999
    epoch,step=load_checkpoint(path,model,optimizer,scheduler,config,mode='smoke')
    actual_rng=(random.random(),np.random.rand(),torch.rand(3))
    with torch.no_grad(): restored=model(x)['logits']
    if (epoch!=0 or step!=1 or not torch.allclose(reference,restored,atol=1e-6,rtol=1e-5) or
            any(not equal_state(expected[n],getattr(model,n).state_dict()) for n in TRAINABLE) or
            not equal_state(op_state,optimizer.state_dict()) or not equal_state(sch_state,scheduler.state_dict()) or
            not equal_state(expected_rng,actual_rng)):
        raise AssertionError('Checkpoint model/output/optimizer/scheduler/RNG recovery failed')
    for n in FROZEN:
        if not equal_state(frozen[n],getattr(model,n).state_dict()): raise AssertionError('Frozen state changed after recovery')
    result.update(changed_parameters=changed,checkpoint_recovery=True,rng_recovery=True,
                  checkpoint_sha256=sha256(path),processed_images=2,global_step=1,
                  Xu_paths=batch['Xu_path'],mask_paths=batch['mask_path'],preprocessing=batch['metadata'],
                  valid_pixels=int(batch['valid'].sum()),padding_pixels=int((~batch['valid']).sum()),
                  note='one batch only; completed_epoch0; not a completed train epoch')
    return result


def validate_args(args):
    if not args.run_id or args.run_id in ('.','..') or any(c in args.run_id for c in '/\\:'):
        raise ValueError('run-id must be a single new directory name')
    if args.num_workers<0 or args.seed<0 or args.expected_label_count<1 or type(args.ignore_index)!=int or 0<=args.ignore_index<8:
        raise ValueError('Invalid workers/seed/count/padding ignore index')
    if args.mode!='source-check' and (args.raw_root is None or args.mask_root is None):
        raise ValueError('Data modes require explicit Raw and semantic root paths')
    if args.resume and args.mode!='train': raise ValueError('Resume is train epoch-only')
    if args.mode in ('source-check','smoke','train'):
        if any(getattr(args,n) is None for n in ('vgg_weights','stage1_checkpoint','stage2_checkpoint','stage2_config')):
            raise ValueError('Require actual VGG, formal Stage1/2 packages and independent Stage2 effective_config')
    if args.mode in ('smoke','train'):
        if args.batch_size!=2 or args.lr!=1e-4 or args.fixed_epochs!=50 or args.decay_epochs!=50:
            raise ValueError('Stage3 requires paper batch2/Adam1e-4/50+50')
        if args.mode=='smoke' and args.manifest is None: raise ValueError('Smoke requires explicit manifest with >=2 unique members')
    if args.mode=='train':
        if not args.split_protocol or args.train_manifest is None or args.val_manifest is None:
            raise ValueError('Train requires user-approved split protocol and train/val manifests')
        if args.expected_label_count!=5379: raise ValueError('Formal train requires full remaining5379 labels')
    if torch.device(args.device).type not in ('cpu','cuda'): raise ValueError('Only CPU or single CUDA device supported')


def selected_check(dataset):
    state=random.getstate(); records=[]
    try:
        random.seed(20261115)
        for i in range(len(dataset)):
            try:
                s=dataset[i]
                if tuple(s['Xu'].shape)!=(3,256,256) or s['target'].dtype!=torch.long:
                    raise ValueError('Selected data tensor contract failed')
                records.append({'raw':s['Xu_path'],'mask':s['mask_path'],'metadata':json.loads(s['metadata'])})
            except (OSError,ValueError) as exc:
                raise ValueError('selected Dataset check failed: '+str(exc)) from exc
    finally: random.setstate(state)
    return records


def run(args):
    validate_args(args)
    run_dir=args.output_root.resolve()/args.run_id
    run_dir.mkdir(parents=True,exist_ok=False)
    step=processed=0
    try:
        origin=provenance(args); write_json(run_dir/'run.json',origin)
        if args.mode=='source-check':
            source=read_sources(args.vgg_weights,args.stage1_checkpoint,args.stage2_checkpoint,args.stage2_config,args.stage2_sha256)
            write_json(run_dir/'source_check.json',source['metadata'])
            write_json(run_dir/'end.json',{'status':'source-check passed','end_utc':now(),'processed_images':0})
            return
        inventory=label_inventory(args.mask_root,args.manifest if args.mode=='smoke' else None)
        if args.mode=='smoke' and len(inventory['paths'])<2: raise ValueError('Smoke requires >=2 unique members')
        report=check_labels(inventory['paths']); report['excluded']=inventory['excluded']
        report['scope']='manifest only' if args.mode=='smoke' else 'full remaining semantic domain; no full Raw pairing audit'
        if args.mode!='smoke' and report['count']!=args.expected_label_count:
            report['data_ready']=False
            report['errors'].append({'error':'Expected {} remaining labels, found {}'.format(args.expected_label_count,report['count'])})
        write_json(run_dir/'data_check.json',report)
        print(json.dumps({'data_ready':report['data_ready'],'count':report['count'],'report':str(run_dir/'data_check.json')}))
        if not report['data_ready']: raise ValueError('data-check blocked; no unknown colors or corrupt labels filtered')
        if args.mode=='data-check':
            write_json(run_dir/'end.json',{'status':'data-check passed','end_utc':now(),'processed_labels':report['count'],
                                        'excluded':inventory['excluded'],'skipped':0,'failed':0})
            return
        if args.mode=='smoke': stems=[p.stem for p in inventory['paths']]
        else:
            stems=read_stems(args.train_manifest); val=read_stems(args.val_manifest)
            eligible={p.stem for p in inventory['paths']}
            if set(stems)&set(val) or set(stems)|set(val)!=eligible:
                raise ValueError('Explicit train/val manifests must be disjoint and cover remaining5379; no automatic split')
        dataset=Stage3Dataset(args.raw_root,args.mask_root,stems,args.ignore_index)
        # Smoke checks every chosen Raw/Mask crop. Formal train checks each pair when
        # consumed; no additional full pairing sweep is introduced here.
        selected=selected_check(dataset) if args.mode=='smoke' else []
        write_json(run_dir/'selected_data_check.json',{'records':selected,'scope':'smoke selected members only' if selected else 'native dimensions checked at Dataset access'})
        seed_everything(args.seed)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        device=torch.device(args.device)
        model,source_metadata=build_model(args.vgg_weights,args.stage1_checkpoint,args.stage2_checkpoint,args.stage2_config,
                                         device,expected_stage2_sha256=args.stage2_sha256,vgg16_weights=args.vgg16_weights)
        if any(p.is_floating_point() and p.dtype!=torch.float32 for p in model.parameters()):
            raise ValueError('Stage3 requires FP32 model parameters')
        optimizer=make_optimizer(model,args.lr); scheduler=make_scheduler(optimizer,args.fixed_epochs,args.decay_epochs)
        label_records=report['records']
        frozen_weights={name:{'path':str(path.resolve()),'sha256':sha256(path)} for name,path in
                        (('VGG',args.vgg_weights),('G',args.stage1_checkpoint),('C',args.stage2_checkpoint))}
        # Save selected Raw hashes without re-auditing their correspondence.
        data_records=[{'stem':s,'raw_path':str((args.raw_root/(s+'.bmp')).resolve()),
                       'raw_sha256':sha256(args.raw_root/(s+'.bmp'))} for s in stems]
        write_json(run_dir/'data_inventory.json',{'labels':label_records,'selected_raw':data_records,
                                                'excluded':inventory['excluded'],'training_stems':stems,
                                                'validation_stems':val if args.mode=='train' else None})
        config={n:getattr(args,n) for n in ('mode','batch_size','lr','fixed_epochs','decay_epochs','num_workers','seed','device','ignore_index')}
        config.update({'code_version':CODE_VERSION,'code_sha256':origin['source_sha256'],
            'weights':frozen_weights,'source_metadata':source_metadata,
            'label_palette':[{'rgb':list(rgb),'id':i,'name':CLASS_NAMES[i]} for rgb,i in PALETTE.items()],
            'label_semantics':'Candidate SUIM palette by user decision; not UVTD official semantics',
            'preprocess':PREPROCESS_VERSION,'excluded':inventory['excluded'],
            'data':{'labels':label_records,'raw':data_records,'train_stems':stems,
                    'val_stems':val if args.mode=='train' else None,'split_protocol':args.split_protocol},
            'forward':'LOW-on; original MIDDLE .5/.5; HDE1x1; MEEMstride1; SEM residual scale1',
            'task_input':'(Xenh+1)/2; differentiable; no clamp/extra normalization',
            'initialization':'normal(0,.02) new enhancement modules and Unet; pretrained features loaded last if explicit',
            'vgg16':{'path':str(args.vgg16_weights.resolve()),'sha256':sha256(args.vgg16_weights)} if args.vgg16_weights else 'explicit random initialization; no pretrained VGG16',
            'adam_defaults':optimizer.defaults,'precision':'FP32; AMP/TF32/compile disabled',
            'sampling':'shuffle; keep tail; nonpersistent workers; one pass each train sample per epoch',
            'software':origin['versions'],'determinism':{'cudnn_benchmark':False,'cudnn_deterministic':torch.backends.cudnn.deterministic,
                 'deterministic_algorithms':torch.are_deterministic_algorithms_enabled()}})
        write_json(run_dir/'effective_config.json',{'training':config,'device_name':torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
                   'cudnn':torch.backends.cudnn.version(),'resume':str(args.resume) if args.resume else None,
                   'resume_sha256':sha256(args.resume) if args.resume else None})
        loader=DataLoader(dataset,batch_size=2,shuffle=True,num_workers=args.num_workers,
                          worker_init_fn=seed_worker,drop_last=False,persistent_workers=False,
                          pin_memory=device.type=='cuda')
        if args.mode=='smoke':
            result=smoke(model,optimizer,scheduler,loader,device,run_dir,config)
            write_json(run_dir/'end.json',dict(result,status='smoke passed',end_utc=now(),failed=0,skipped=0))
            print(json.dumps(result)); return
        epoch=0
        if args.resume: epoch,step=load_checkpoint(args.resume,model,optimizer,scheduler,config)
        if epoch>=100: raise ValueError('Stage3 schedule already completed')
        with open(run_dir/'metrics.jsonl','x',encoding='utf-8') as metrics:
            for current in range(epoch+1,101):
                for batch in loader:
                    values=train_step(model,optimizer,batch['Xu'].to(device,non_blocking=device.type=='cuda'),
                                      batch['target'].to(device,non_blocking=device.type=='cuda'),args.ignore_index)
                    step+=1; processed+=len(batch['Xu'])
                    metrics.write(json.dumps(dict(values,epoch=current,global_step=step,lr=optimizer.param_groups[0]['lr']),allow_nan=False)+'\n')
                metrics.flush(); scheduler.step()
                checkpoint=run_dir/('epoch_{:04d}.pth'.format(current))
                save_checkpoint(checkpoint,model,optimizer,scheduler,current,step,config)
        write_json(run_dir/'end.json',{'status':'completed','end_utc':now(),'global_step':step,'processed_images':processed,'failed':0,'skipped':0,
                                    'validation':'Explicit split recorded; no automatic model selection or early stopping'})
    except Exception as exc:
        write_json(run_dir/'failure.json',{'status':'failed','end_utc':now(),'error':repr(exc),'global_step':step,'processed_images':processed})
        raise


if __name__=='__main__': run(parser().parse_args())
