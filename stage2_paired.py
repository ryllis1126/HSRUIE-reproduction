"""Paired supervision, diagnostics and epoch packages for the P2.10 experiment."""
import copy
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from stage1 import restore_rng, rng_state
from stage2_author_v2_diagnostics import _feature_statistics
from stage2_recovery import COMPONENTS, PROFILES, rng_fingerprints, tensor_l2
from train_stage1 import checkpoint_digest, sha256

FORMAT = 'stage2-author-v2/paired-from-scratch-v1'
MARKERS = {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000}


def save_package(path, parts, config, epoch, step):
    model, optimizer, scheduler = parts
    if not 0 <= epoch <= 200 or step != epoch*config['steps_per_epoch'] or scheduler.last_epoch != epoch:
        raise ValueError('Invalid paired checkpoint boundary')
    with path.open('xb') as handle:
        torch.save(dict(format=FORMAT, config=config, epoch=epoch, global_step=step,
                        model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), rng=rng_state()), handle)
    return checkpoint_digest(path)


def load_package(path, expected, parts, config, expected_epoch):
    digest = sha256(path)
    if digest != expected or path.with_suffix('.pth.sha256').read_text().split() != [digest,path.name]:
        raise ValueError('Paired checkpoint digest mismatch')
    state = torch.load(path, map_location='cpu', weights_only=False)
    if (state['format'] != FORMAT or state['config'] != config or state['epoch'] != expected_epoch
            or not 0 <= expected_epoch <= 200 or state['global_step'] != expected_epoch*config['steps_per_epoch']
            or state['scheduler']['last_epoch'] != expected_epoch):
        raise ValueError('Paired checkpoint configuration or boundary mismatch')
    model, optimizer, scheduler = parts
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    restore_rng(state['rng'])
    return state['global_step']


def weighted_losses(values, profile):
    spec = PROFILES[profile]
    return {key: values[key]*w for key,w in zip((*COMPONENTS,'rec'),(*spec.weights,spec.reconstruction))}


def gradient_report(losses, groups, profile):
    params = groups['C'] + groups['D']
    rec = torch.autograd.grad(losses['rec'], params, retain_graph=True, allow_unused=True)
    split = len(groups['C'])
    reference = {'C':rec[:split], 'D':rec[split:]}
    norms, angles = {}, {}
    for key in ('rec', *COMPONENTS):
        grads = rec if key == 'rec' else torch.autograd.grad(losses[key], params, retain_graph=True, allow_unused=True)
        norms[key] = {}
        angles[key] = {}
        for branch, vector in [('C',grads[:split]), ('D',grads[split:])]:
            n = tensor_l2(vector)
            if n is not None and not math.isfinite(n):
                raise RuntimeError('Nonfinite component gradient')
            norms[key][branch] = n
            denom = (n or 0)*(norms['rec'].get(branch) or 0)
            if denom:
                dot = sum((u*v).sum() for u,v in zip(vector,reference[branch]) if u is not None and v is not None)
                cosine = max(-1., min(1., dot.item()/denom))
                angles[key][branch] = dict(cosine=cosine,degrees=math.degrees(math.acos(cosine)))
            else:
                angles[key][branch] = None
    if norms['rec']['D'] is not None or norms['rec']['C'] is None:
        raise RuntimeError('Unexpected reconstruction gradient connectivity')
    weights = weighted_losses({k:1 for k in losses}, profile)
    scaled = {k:{b:None if n is None else n*weights[k] for b,n in v.items()} for k,v in norms.items()}
    return dict(gradients=norms, weighted_gradients=scaled, rec_angles=angles)


def paired_step(model, optimizer, xu, ref, detailed=False):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if detailed:
        pre_rng = rng_state()
        shadow = copy.copy(model)
        shadow._modules = model._modules.copy()
        shadow.C, shadow.D = copy.deepcopy(model.C), copy.deepcopy(model.D)
    graph = model.features(xu)
    losses = model.losses(graph, ref)
    losses['total'].backward()
    raw = {k:v.detach().item() for k,v in losses.items()}
    del graph,losses
    groups = {b:tuple(getattr(model,b).parameters()) for b in ('C','D')}
    if any(p.grad is not None for net in (model.E,model.G,model.clip) for p in net.parameters()):
        raise RuntimeError('Frozen module accumulated gradient')
    for params in groups.values():
        if any(p.grad is None for p in params) or not torch.stack([p.grad.isfinite().all() for p in params]).all():
            raise RuntimeError('Missing or invalid total gradients')
    optimizer.step()
    if not torch.stack([p.isfinite().all() for ps in groups.values() for p in ps]).all():
        raise RuntimeError('Nonfinite parameters after update')
    if not detailed:
        return raw, {}, None
    post_rng = rng_state()
    try:
        restore_rng(pre_rng)
        shadow_groups = {b:tuple(getattr(shadow,b).parameters()) for b in groups}
        updates = {}
        for b,ps in groups.items():
            old = shadow_groups[b]
            delta = tensor_l2([p.detach()-v.detach() for p,v in zip(ps,old)])
            updates[b] = dict(l2=delta,relative=delta/tensor_l2(old))
        graph = shadow.features(xu)
        replay = shadow.losses(graph,ref)
        detail = gradient_report(replay,shadow_groups,model.profile)
        detail.update(updates=updates,replay_loss_max_abs=max(abs(v.item()-raw[k]) for k,v in replay.items()))
        detail['features'] = {k:[_feature_statistics(t.detach()) for t in graph[k]] for k in ('fu','fc','fd')}
        detail['sep_by_scale'] = [(u-c-d).detach().abs().mean().item() for u,c,d in zip(graph['fu'],graph['fc'],graph['fd'])]
        imgs = torch.cat([xu,ref,graph['xc'].detach(),graph['xidt'].detach()],dim=3)
        pixels = imgs.permute(0,2,3,1).add(1).mul(127.5).clamp(0,255).round().byte().cpu().numpy()
        return raw,detail,pixels
    finally:
        restore_rng(post_rng)


@torch.no_grad()
def reference_metrics(x, ref):
    # Float RGB in [0,1], Gaussian 11x11 valid windows, population covariance.
    a,b = (v.double().add(1).mul(.5) for v in (x,ref))
    mse = (a-b).square().mean().item()
    axis = torch.arange(-5,6,device=x.device,dtype=a.dtype)
    kernel = torch.softmax(-axis.square()/(2*1.5**2),dim=0)
    horizontal = kernel.view(1,1,1,11).expand(3,1,1,11).contiguous()
    vertical = kernel.view(1,1,11,1).expand(3,1,11,1).contiguous()
    def smooth(values):
        return F.conv2d(F.conv2d(values,horizontal,groups=3),vertical,groups=3)
    u,v = smooth(a),smooth(b)
    score = ((2*u*v+.01**2)*(2*(smooth(a*b)-u*v)+.03**2) /
             ((u.square()+v.square()+.01**2)*(smooth(a.square())-u.square()+smooth(b.square())-v.square()+.03**2)))
    return dict(rec=(x-ref).abs().mean().item(), psnr_db=-10*math.log10(mse) if mse else None,
                perfect_match=mse==0, ssim=score.mean().item())
