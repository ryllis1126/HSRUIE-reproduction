"""P3.0: frozen author-v2 upstream, Table VII routing and independent epoch state."""
from pathlib import Path

import torch
from torch import nn

from stage1 import lr_factor, make_scheduler, restore_rng, rng_state, validate_image
from stage2_author_v2 import load_generator
from stage2_paired import FORMAT
from stage3 import Stage3, make_optimizer, train_step, task_loss
from train_stage1 import checkpoint_digest, sha256
from train_stage2_recovery import G100_SHA256, VGG_SHA256, P50_SHA256

R5_OBJECTIVE = dict(weights=[1, 1, 1, 2], lr=1e-4, reconstruction=10)
EPOCH_FORMAT = 'stage3-author-v2/epoch-v1'
ROUTES = {
    'A': ((), ()),
    'B': (('HIGH2.high', 'HIGH3', 'T'), (1, 2)),
    'C': (('LOW', 'HIGH2.low', 'T'), (0, 1)),
    'D': (('LOW', 'HIGH2.low', 'HIGH2.high', 'HIGH3', 'T'), (0, 1, 2)),
}


class Hierarchy(Stage3):
    def __init__(self, *args, variant='D', **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = variant
        self.branches, self.active_scales = ROUTES[variant]
        self.trainable_groups = ('LOW','HIGH2','HIGH3','T') if variant == 'D' else self.branches
        self.requires_grad_(False)
        for name in self.trainable_groups:
            self.get_submodule(name).requires_grad_(True)

    def features(self, xu):
        validate_image(xu)
        if any(n % 16 for n in xu.shape[-2:]):
            raise ValueError('Expected a multiple of 16')
        with torch.no_grad():
            fu = self.E(xu)
            fc = self.C(fu)
        fe = list(fc)
        if self.variant in ('C','D'):
            fe[0] = self.LOW(xu, fc[0])
        if self.variant == 'D':
            fe[1] = self.HIGH2(xu, fc[1])
        elif self.variant == 'B':
            fe[1] = self.HIGH2.high(fc[1])
        elif self.variant == 'C':
            fe[1] = self.HIGH2.low(xu, fc[1])
        if self.variant in ('B','D'):
            fe[2] = self.HIGH3(fc[2])
        return fu, fc, fe

    def forward(self, xu):
        _, _, fe = self.features(xu)
        # Only the fixed prefix is detached. CE needs the Jacobian of G at all active scales.
        enhanced = self.G(fe)
        return dict(Fe=fe, Xenh=enhanced, logits=self.T((enhanced+1)*.5))

    @torch.no_grad()
    def images(self, xu):
        fu, fc, fe = self.features(xu)
        xc = self.G(fc)
        return dict(Raw=xu, Xc=xc, Xenh=xc if self.variant == 'A' else self.G(fe),
                    Fu=fu, Fc=fc, Fe=fe)


def checked_package(path):
    """Trusted local packages only; compare a single digest to the original sidecar."""
    path = Path(path)
    digest = sha256(path)
    if path.with_suffix('.pth.sha256').read_text().split() != [digest, path.name]:
        raise ValueError('Checkpoint sidecar mismatch: '+str(path))
    return torch.load(path, map_location='cpu', weights_only=False), digest


def finite_load(module, state):
    if not state or any(not torch.is_tensor(t) or not torch.isfinite(t).all() for t in state.values()):
        raise ValueError('Missing or nonfinite tensor state')
    module.load_state_dict(state, strict=True)


def read_r5(package, encoder, generator, content, distortion=None):
    config = package['config']
    epoch = package['epoch']
    if (package['format'] != FORMAT or config['profile'] != 'R5-Ref'
            or config['objective'] != R5_OBJECTIVE or config['steps_per_epoch'] != 2690
            or config['probe_sha256'] != P50_SHA256
            or type(epoch) is not int or not 1 <= epoch <= 200
            or package['global_step'] != epoch*2690 or package['scheduler']['last_epoch'] != epoch
            or not {'optimizer','rng'} <= package.keys()):
        raise ValueError('Expected a completed R5-Ref epoch')
    weights = config['parent_training']['weights']
    if weights['G']['sha256'] != G100_SHA256 or weights['VGG']['sha256'] != VGG_SHA256:
        raise ValueError('Upstream training weights differ')
    def part(name):
        return {k[len(name)+1:]:v for k,v in package['model'].items() if k.startswith(name+'.')}
    for name, module in [('E',encoder), ('G',generator)]:
        saved, actual = part(name), module.state_dict()
        if saved.keys() != actual.keys() or any(
                saved[k].dtype != v.dtype or not torch.equal(saved[k],v) for k,v in actual.items()):
            raise ValueError('R5 frozen state differs from external '+name)
    finite_load(content,part('C'))
    if distortion is not None:
        finite_load(distortion,part('D'))
        distortion.requires_grad_(False).eval()


def upstream(vgg, g_path, c_path, *, with_fd=False, substitute=False):
    from models.vggloss import Vgg19_out
    from models.DenseNet import FE
    if sha256(vgg) != VGG_SHA256:
        raise ValueError('Expected VGG19 dcbb9e9d')
    encoder = Vgg19_out(weight_path=str(vgg),device='cpu')
    generator, origin = load_generator(g_path,VGG_SHA256,expected_sha256=None if substitute else G100_SHA256)
    content = FE()
    distortion = FE() if with_fd else None
    if substitute:
        if origin['format'] != 'sad-state-dict' or with_fd:
            raise ValueError('Substitute smoke requires bare published states')
        finite_load(content,torch.load(c_path,map_location='cpu',weights_only=True))
        identity = dict(substitute=True, C=sha256(c_path))
    else:
        if origin['epoch'] != 100:
            raise ValueError('Expected formal D-final E100')
        package, digest = checked_package(c_path)
        read_r5(package, encoder, generator, content, distortion)
        identity = dict(substitute=False, C=digest, R5_epoch=package['epoch'],
                        R5_step=package['global_step'], profile='R5-Ref')
    identity.update(VGG=VGG_SHA256,G=origin['sha256'],G_epoch=origin['epoch'])
    return (encoder,content,generator), distortion, identity


def new_task(backbone=None):
    from models.networks import init_weights
    from unet_test.nets.unet import Unet
    task = Unet(num_classes=8,pretrained=False,backbone='vgg')
    init_weights(task,'normal',.02)
    if backbone:
        state = torch.load(backbone,map_location='cpu',weights_only=True)
        features = {k[9:]:v for k,v in state.items() if k.startswith('features.')}
        finite_load(task.vgg.features,features)
    return task


def build(parts, variant, backbone=None, task_required=True):
    from models.networks import init_weights
    from models.FEM import DetailEnhancement, MIDDLE, FEM
    blocks = (DetailEnhancement(64,64,nn.GroupNorm,nn.ReLU), MIDDLE(), FEM(256,256))
    for block in blocks:
        init_weights(block,'normal',.02)
    task = new_task(backbone) if task_required else nn.Identity()
    return Hierarchy(*parts,task,*blocks,variant=variant)


def check_boundary(opt, sch, epoch):
    expected = 1e-4 * lr_factor(epoch)
    if (sch.last_epoch != epoch or sch.get_last_lr() != [expected]*len(opt.param_groups)
            or any(group['lr'] != expected or group['betas'] != (.5,.999) for group in opt.param_groups)):
        raise ValueError('Unexpected Adam or scheduler boundary')


def epoch_modules(model):
    if isinstance(model, Hierarchy):
        return {k:model.get_submodule(k) for k in model.trainable_groups}
    return {'T':model}


def save_epoch(path, model, opt, sch, cfg, epoch, step):
    check_boundary(opt, sch, epoch)
    if not 1 <= epoch <= 100 or step != epoch*cfg['steps']:
        raise ValueError('Incomplete Stage 3 epoch')
    with path.open('xb') as f:
        torch.save(dict(format=EPOCH_FORMAT, epoch=epoch, global_step=step, config=cfg,
                        modules={k:v.state_dict() for k,v in epoch_modules(model).items()},
                        optimizer=opt.state_dict(), scheduler=sch.state_dict(), rng=rng_state()),f)
    return checkpoint_digest(path)


def read_epoch(path, role, expected=None):
    pkg, digest = checked_package(path)
    cfg, epoch = pkg['config'], pkg['epoch']
    if (pkg['format'] != EPOCH_FORMAT or cfg['role'] != role or not 1 <= epoch <= 100
            or pkg['global_step'] != cfg['steps']*epoch or pkg['scheduler']['last_epoch'] != epoch
            or (expected is not None and cfg != expected)):
        raise ValueError('Incompatible Stage 3 role/configuration/epoch')
    return pkg,digest


def load_modules(model, pkg, skip_task=False):
    modules = epoch_modules(model)
    if modules.keys() != pkg['modules'].keys():
        raise ValueError('Checkpoint branch mismatch')
    for name,module in modules.items():
        if name != 'T' or not skip_task:
            finite_load(module,pkg['modules'][name])


def restore_epoch(path, model, opt, sch, cfg, record=None):
    pkg,digest = read_epoch(path,cfg['role'],cfg)
    load_modules(model,pkg)
    opt.load_state_dict(pkg['optimizer'])
    sch.load_state_dict(pkg['scheduler'])
    check_boundary(opt,sch,pkg['epoch'])
    if record is not None:
        record.update(resume_sha256=digest, resume_epoch=pkg['epoch'])
    restore_rng(pkg['rng'])
    return pkg['epoch'],pkg['global_step']
