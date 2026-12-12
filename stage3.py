"""Independent Stage3; original author modules, user-approved engineering contracts."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from stage1 import make_scheduler, restore_rng, rng_state, validate_image
from stage2 import sha256


CODE_VERSION = 'stage3-original-low-on-ce8-padding-ignore-v1'
FORMAL_STAGE2_SHA256 = '56884718dbe398d1b737f8acef5049dbadf7c7361bb2884cd3dc30990f943b1d'
TRAINABLE = ('LOW', 'HIGH2', 'HIGH3', 'T')
BRANCHES = ('LOW', 'HIGH2.low', 'HIGH2.high', 'HIGH3', 'T')
FROZEN = ('E', 'C', 'G')


def canonical(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        # TorchVersion is a str subclass; JSON round-trips it as plain str.
        return str(value)
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [canonical(v) for v in value]
    return value


def config_differences(a, b, path='$'):
    a, b = canonical(a), canonical(b)
    if type(a) is not type(b):
        return [{'path': path, 'checkpoint': a, 'external': b}]
    if isinstance(a, dict):
        result = []
        for key in sorted(a.keys() | b.keys()):
            if key not in a or key not in b:
                result.append({'path': path+'.'+key, 'checkpoint_present': key in a,
                               'external_present': key in b})
            else:
                result.extend(config_differences(a[key], b[key], path+'.'+key))
        return result
    if isinstance(a, list):
        if len(a) != len(b):
            return [{'path': path, 'checkpoint_length': len(a), 'external_length': len(b)}]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in config_differences(x, y, path+'[{}]'.format(i))]
    return [] if a == b else [{'path': path, 'checkpoint': a, 'external': b}]


def read_sources(vgg_path, stage1_path, stage2_path, stage2_config_path, expected_stage2_sha256):
    """Trusted local training pickle packages only. No download or fabricated acceptance."""
    if (not isinstance(expected_stage2_sha256, str) or len(expected_stage2_sha256) != 64 or
            any(c not in '0123456789abcdef' for c in expected_stage2_sha256)):
        raise ValueError('Expected Stage2 SHA-256 must be complete lowercase hex')
    hashes = {name: sha256(path) for name, path in (('VGG',vgg_path),('G',stage1_path),('C',stage2_path))}
    if hashes['C'] != expected_stage2_sha256:
        raise ValueError('Stage2 SHA-256 mismatch')
    c = torch.load(stage2_path, map_location='cpu', weights_only=False)
    if not isinstance(c, dict) or not isinstance(c.get('effective_config'), dict):
        raise ValueError('Expected Stage2 training package with effective_config')
    external = json.loads(Path(stage2_config_path).read_text(encoding='utf-8'))
    if not isinstance(external, dict) or not isinstance(external.get('training'), dict):
        raise ValueError('Stage2 external effective_config.json must contain training object')
    differences = config_differences(c['effective_config'], external['training'])
    if differences:
        raise ValueError('Stage2 effective_config mismatch: '+json.dumps(differences, ensure_ascii=False))
    cfg = c['effective_config']
    if (c.get('stage') != 'stage2' or c.get('mode') != 'train' or c.get('completed_epoch') != 200 or
            c.get('global_step') != 538000 or cfg.get('mode') != 'train' or
            cfg.get('fixed_epochs') != 100 or cfg.get('decay_epochs') != 100 or
            cfg.get('diagnostic_stage1') is not False or
            c.get('code_version') != 'stage2-fe18-rn50-spatial234-bicubic-aa-fp32-v1'):
        raise ValueError('Formal Stage2 epoch/mode/schedule/code/source contract failed')
    for key in ('G','VGG'):
        if cfg.get('weights',{}).get(key,{}).get('sha256') != hashes[key]:
            raise ValueError('Stage2 source {} SHA-256 mismatch'.format(key))
    g = torch.load(stage1_path, map_location='cpu', weights_only=False)
    required = {'G','config','epoch','global_step','optimizer','scheduler','rng'}
    if not isinstance(g, dict) or not required.issubset(g):
        raise ValueError('Expected complete Stage1 training checkpoint package')
    gc = g['config']
    if (g['epoch'] != 100 or g['global_step'] < 1 or gc.get('mode') != 'train' or
            gc.get('fixed_epochs') != 50 or gc.get('decay_epochs') != 50 or
            gc.get('vgg_sha256') != hashes['VGG']):
        raise ValueError('Formal Stage1 epoch/mode/schedule/VGG contract failed')
    for name, state in (('G',g['G']),('C',c.get('C'))):
        if not isinstance(state,dict) or not state or any(not isinstance(v,torch.Tensor) or not torch.isfinite(v).all() for v in state.values()):
            raise ValueError('Invalid/nonfinite {} state'.format(name))
    return {'G':g['G'], 'C':c['C'], 'metadata':{
        'hashes':hashes, 'stage2_epoch':200, 'stage2_global_step':538000,
        'stage1_epoch':100, 'stage1_global_step':g['global_step'],
        'effective_config_match':True, 'config_differences':[],
        'stage2_config_sha256':sha256(stage2_config_path),
        'stage2_effective_config':canonical(cfg)}}


def task_loss(logits, target, ignore_index=None):
    if (logits.ndim != 4 or logits.shape[1] != 8 or logits.dtype != torch.float32 or
            target.dtype != torch.long or tuple(target.shape) != (logits.shape[0],*logits.shape[2:]) or
            target.device != logits.device or not target.numel()):
        raise ValueError('Expected FP32 Bx8xHxW logits and Long BxHxW targets on one device')
    if ignore_index is not None and (type(ignore_index) is not int or 0 <= ignore_index < 8):
        raise ValueError('Ignore index must be an explicit integer outside classes0..7')
    valid = torch.ones_like(target,dtype=torch.bool) if ignore_index is None else target != ignore_index
    if not torch.isfinite(logits).all() or not valid.any() or not ((target[valid]>=0)&(target[valid]<8)).all():
        raise ValueError('Nonfinite logits, unknown ID, or no valid supervised pixels')
    # Selecting valid spatial positions gives exactly mean CE over original pixels.
    # Padding-only ignore never repairs unknown RGB or changes Class_7 white.
    loss = F.cross_entropy(logits.permute(0,2,3,1)[valid], target[valid])
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite cross-entropy loss')
    return loss


class Stage3(nn.Module):
    trainable_groups = TRAINABLE
    branches = BRANCHES

    def __init__(self, encoder, content, generator, task, low=None, middle=None, high=None):
        super().__init__()
        from models.FEM import DetailEnhancement, MIDDLE, FEM
        self.E, self.C, self.G, self.T = encoder, content, generator, task
        self.LOW = low if low is not None else DetailEnhancement(64,64,nn.GroupNorm,nn.ReLU)
        self.HIGH2 = middle if middle is not None else MIDDLE()
        self.HIGH3 = high if high is not None else FEM(256,256)
        owned = [id(p) for name in TRAINABLE+FROZEN for p in getattr(self,name).parameters()]
        if len(set(owned)) != len(owned):
            raise ValueError('Stage3 components may not share parameters')
        for name in FROZEN:
            getattr(self,name).requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        for name in FROZEN:
            getattr(self,name).eval()
        return self

    def forward(self, xu):
        validate_image(xu)
        if xu.shape[-1] % 16 or xu.shape[-2] % 16:
            raise ValueError('Stage3 original network requires spatial multiples of16')
        with torch.no_grad():
            fc = self.C(self.E(xu))
        fe = [self.LOW(xu,fc[0]), self.HIGH2(xu,fc[1]), self.HIGH3(fc[2])]
        enhanced = self.G(fe)  # frozen weights, deliberately KEEP autograd input path
        logits = self.T((enhanced+1)*.5)
        return {'logits':logits, 'Xenh':enhanced, 'Fe':fe}


def build_model(vgg_path, stage1_path, stage2_path, stage2_config_path, device,
                expected_stage2_sha256=FORMAL_STAGE2_SHA256, vgg16_weights=None):
    from models.DenseNet import FE, SAD
    from models.FEM import DetailEnhancement, MIDDLE, FEM
    from models.vggloss import Vgg19_out
    from models.networks import init_weights
    from unet_test.nets.unet import Unet
    source = read_sources(vgg_path,stage1_path,stage2_path,stage2_config_path,expected_stage2_sha256)
    c,g = FE(),SAD()
    c.load_state_dict(source['C'],strict=True); g.load_state_dict(source['G'],strict=True)
    low,middle,high = DetailEnhancement(64,64,nn.GroupNorm,nn.ReLU),MIDDLE(),FEM(256,256)
    task = Unet(num_classes=8,pretrained=False,backbone='vgg')
    for module in (low,middle,high,task):
        init_weights(module,init_type='normal',init_gain=.02)
    if vgg16_weights is not None:
        state = torch.load(vgg16_weights,map_location='cpu',weights_only=False)
        if not isinstance(state,dict):
            raise ValueError('Expected a VGG16 state_dict')
        features = {k[len('features.'):]:v for k,v in state.items() if k.startswith('features.')}
        extra = [k for k in state if not k.startswith(('features.','classifier.'))]
        if extra or not features or any(not torch.isfinite(v).all() for v in features.values()):
            raise ValueError('Invalid VGG16 feature state')
        # VGG19 has additional feature keys/shapes and fails this strict VGG16 load.
        task.vgg.features.load_state_dict(features,strict=True)
    e = Vgg19_out(weight_path=str(vgg_path),device='cpu')
    model = Stage3(e,c,g,task,low,middle,high).to(device)
    return model,source['metadata']


def make_optimizer(model, lr=1e-4):
    if not model.trainable_groups:
        raise ValueError('Table VII A is an inference-only baseline')
    return torch.optim.Adam([{'params':model.get_submodule(name).parameters(),'name':name}
                             for name in model.trainable_groups],
                            lr=lr,betas=(.5,.999))


def check_optimizer(model, optimizer):
    expected={id(p) for n in model.trainable_groups for p in model.get_submodule(n).parameters()}
    actual=[id(p) for group in optimizer.param_groups for p in group['params']]
    if set(actual)!=expected or len(actual)!=len(expected):
        raise ValueError('Optimizer must own exactly LOW/HIGH2/HIGH3/T parameters')


def gradient_report(model, measure_norms=True):
    report={}
    for name in model.branches:
        ps=list(model.get_submodule(name).parameters())
        grads=[p.grad for p in ps]
        if not grads or any(g is None for g in grads):
            raise RuntimeError(name+' missing gradient')
        if not torch.stack([torch.isfinite(g).all() for g in grads]).all() or not torch.stack([g.ne(0).any() for g in grads]).any():
            raise RuntimeError(name+' requires finite nonzero gradients')
        # Norm is for audit only; computed from actual gradients in float64.
        if measure_norms:
            norm=torch.stack([g.detach().double().square().sum() for g in grads]).sum().sqrt().item()
            report[name]={'parameter_tensors':len(ps),'gradient_l2':norm}
    return report


def train_step(model, optimizer, xu, target, ignore_index=None, audit=False):
    check_optimizer(model,optimizer)
    model.train(); optimizer.zero_grad(set_to_none=True)
    out=model(xu)
    if audit:
        active = [out['Fe'][i] for i in getattr(model,'active_scales',(0,1,2))]
        for tensor in [out['Xenh']]+active: tensor.retain_grad()
    loss=task_loss(out['logits'],target,ignore_index)
    loss.backward()
    report=gradient_report(model,measure_norms=audit)
    if any(p.requires_grad or p.grad is not None for n in FROZEN for p in getattr(model,n).parameters()):
        raise RuntimeError('Frozen E/C/G parameter gradient contract failed')
    if audit:
        for tensor in [out['Xenh']]+active:
            if tensor.grad is None or not torch.isfinite(tensor.grad).all() or not tensor.grad.ne(0).any():
                raise RuntimeError('Generator input/output gradient contract failed')
    optimizer.step()
    if not torch.stack([torch.isfinite(p).all() for n in model.trainable_groups for p in model.get_submodule(n).parameters()]).all():
        raise RuntimeError('Nonfinite parameters after optimizer update')
    result={'ce':loss.detach().item()}
    if audit:
        result.update(gradients=report,fe_gradient_l2=[f.grad.double().norm().item() for f in active],
                      xenh_gradient_l2=out['Xenh'].grad.double().norm().item(),
                      shapes={'Fe':[list(f.shape) for f in out['Fe']], 'Xenh':list(out['Xenh'].shape),
                              'logits':list(out['logits'].shape)})
    return result


def save_checkpoint(path, model, optimizer, scheduler, completed_epoch, global_step, config):
    if completed_epoch<0 or global_step<1:
        raise ValueError('Invalid checkpoint epoch/step')
    payload={'stage':'stage3','code_version':CODE_VERSION,'mode':config['mode'],
             **{n:getattr(model,n).state_dict() for n in TRAINABLE},
             'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
             'completed_epoch':completed_epoch,'global_step':global_step,'rng':rng_state(),
             'effective_config':canonical(config)}
    with open(path,'xb') as stream: torch.save(payload,stream)


def load_checkpoint(path, model, optimizer, scheduler, config, mode='train'):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if (payload.get('stage')!='stage3' or payload.get('code_version')!=CODE_VERSION or payload.get('mode')!=mode or
            config_differences(payload.get('effective_config'),config)):
        raise ValueError('Stage3 checkpoint stage/code/mode/effective_config mismatch')
    epoch,step=payload['completed_epoch'],payload['global_step']
    if epoch<(1 if mode=='train' else 0) or step<1:
        raise ValueError('Only completed train epoch packages resume training')
    for name in TRAINABLE: getattr(model,name).load_state_dict(payload[name],strict=True)
    optimizer.load_state_dict(payload['optimizer']); scheduler.load_state_dict(payload['scheduler'])
    restore_rng(payload['rng'])
    return epoch,step
