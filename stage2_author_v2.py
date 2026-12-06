"""Author-v2 Stage 2. Paper loss weights with the backup's FE and RN50 paths."""
import importlib.util
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from stage1 import validate_image
from stage2 import (CLIP_RN50_SHA256, Stage2 as LegacyStage2, make_optimizer,
                    sha256, stage2_losses as paper_losses, train_step)


CODE_VERSION = 'stage2-author-v2-fe-factory-rn50-123-fp32-v1'
PROTOCOLS = ('paper', 'identity-ablation')
CLIP_LAYERS = ('layer1', 'layer2', 'layer3')
CLIP_RETURN_NAMES = ('relu3', *CLIP_LAYERS, 'attnpool')
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_PREPROCESS = {
    'input_range': [-1, 1],
    'rescale': '(x+1)/2',
    'size': [224, 224],
    'interpolation': 'bilinear',
    'align_corners': False,
    'antialias': False,
    'mean': list(CLIP_MEAN),
    'std': list(CLIP_STD),
}


def clip_preprocess(x):
    """Tensor Resize/Normalize using explicit torchvision 0.15-era defaults."""
    validate_image(x)
    x = F.interpolate((x + 1) * 0.5, size=(224, 224), mode='bilinear',
                      align_corners=False, antialias=False)
    mean = x.new_tensor(CLIP_MEAN)[None, :, None, None]
    std = x.new_tensor(CLIP_STD)[None, :, None, None]
    return (x - mean) / std


class ClipImageEncoder(nn.Module):
    """Run the repository's encode_image implementation with only the visual tower."""
    def __init__(self, visual, encode_image):
        super().__init__()
        self.visual = visual
        self._encode_image = encode_image

    @property
    def dtype(self):
        return self.visual.conv1.weight.dtype

    def forward(self, x):
        outputs = self._encode_image(self, x)
        b = x.shape[0]
        shapes = ((b, 64, 112, 112), (b, 256, 56, 56), (b, 512, 28, 28),
                  (b, 1024, 14, 14), (b, 1024))
        if (not isinstance(outputs, (list, tuple)) or len(outputs) != len(shapes) or
                any(not isinstance(f, torch.Tensor) or f.shape != shape or f.dtype != torch.float32
                    for f, shape in zip(outputs, shapes))):
            raise ValueError('Unexpected FP32 CLIP RN50 five-slot contract')
        if not torch.stack([torch.isfinite(f).all() for f in outputs]).all():
            raise ValueError('Nonfinite CLIP RN50 feature')
        return outputs


def load_clip_rn50(path, device):
    """Strictly load the official local RN50 archive's visual state."""
    if sha256(path) != CLIP_RN50_SHA256:
        raise ValueError('CLIP RN50 SHA-256 differs from the published archive')
    archive = torch.jit.load(str(path), map_location='cpu')
    state = {k[len('visual.'):]: v for k, v in archive.state_dict().items()
             if k.startswith('visual.')}
    # Import the original model definitions without importing the tokenization/downloader stack.
    source = Path(__file__).resolve().parent / 'CLIP/clip/model.py'
    spec = importlib.util.spec_from_file_location('hsruie_author_v2_clip_model', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    visual = module.ModifiedResNet(layers=(3, 4, 6, 3), output_dim=1024,
                                  heads=32, input_resolution=224, width=64).float()
    visual.load_state_dict(state, strict=True)
    return ClipImageEncoder(visual.to(device), module.CLIP.encode_image).eval().requires_grad_(False)


def load_generator(path, vgg_sha256, device='cpu', expected_sha256=None):
    """Load a trusted local Stage 1 epoch package or complete bare SAD state."""
    from models.DenseNet import SAD

    path = Path(path).resolve(strict=True)
    digest = sha256(path)
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError('G SHA-256 differs from expected checkpoint')
    # Full Stage 1 packages contain Python/NumPy RNG state. Only use trusted files.
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError('Expected a Stage 1 checkpoint mapping or a bare SAD state')
    origin = {'path': str(path), 'sha256': digest, 'format': 'sad-state-dict',
              'epoch': None, 'global_step': None, 'vgg_sha256': None}
    state = payload
    if 'G' in payload:
        required = {'G', 'epoch', 'global_step', 'config', 'optimizer', 'scheduler', 'rng'}
        if not required.issubset(payload) or payload.get('kind') == 'diagnostic':
            raise ValueError('Expected a complete Stage 1 epoch package')
        epoch, step, config = payload['epoch'], payload['global_step'], payload['config']
        if (type(epoch) is not int or epoch < 1 or type(step) is not int or step < 1 or
                not isinstance(config, Mapping)):
            raise ValueError('Invalid Stage 1 epoch/step/config metadata')
        if config.get('vgg_sha256') != vgg_sha256:
            raise ValueError('Stage 1/Stage 2 VGG SHA-256 mismatch')
        origin.update(format='stage1-epoch-package', epoch=epoch, global_step=step,
                      vgg_sha256=config['vgg_sha256'])
        state = payload['G']
    if (not isinstance(state, Mapping) or not state or
            any(not isinstance(k, str) or not isinstance(v, torch.Tensor) or
                not torch.isfinite(v).all() for k, v in state.items())):
        raise ValueError('Expected a nonempty finite G tensor mapping')
    if all(k.startswith('module.') for k in state):
        state = {k[len('module.'):]: v for k, v in state.items()}
    generator = SAD().float()
    expected = set(generator.state_dict())
    actual = set(state)
    if actual != expected:
        raise RuntimeError('SAD state keys differ. Missing {!r}. Unexpected {!r}.'.format(
            sorted(expected - actual), sorted(actual - expected)))
    generator.load_state_dict(state, strict=True)
    if any(not torch.isfinite(v).all() for v in generator.state_dict().values()):
        raise ValueError('Nonfinite SAD state after FP32 load')
    return generator.to(device).eval().requires_grad_(False), origin


def build_extractors(device):
    from models.networks import define_G

    device = torch.device(device)
    ids = [] if device.type == 'cpu' else [device.index if device.index is not None
                                            else torch.cuda.current_device()]
    extractors = []
    for _ in ('D', 'C'):
        module = define_G(3, 3, 64, 'FE', init_type='normal', init_gain=0.02, gpu_ids=ids)
        extractors.append(module.module if isinstance(module, nn.DataParallel) else module)
    return tuple(extractors)


def stage2_losses(fu, fc, fd, clip_u, clip_c, fidt, xidt, xc, protocol='paper'):
    if protocol not in PROTOCOLS:
        raise ValueError('Unknown author-v2 Stage 2 loss protocol: ' + str(protocol))
    losses = paper_losses(fu, fc, fd, clip_u, clip_c, fidt, xidt, xc)
    if protocol == 'identity-ablation':
        losses['total'] = losses['sep'] + losses['clip'] + losses['idt1'] + 2 * losses['idt2']
        if not torch.isfinite(losses['total']):
            raise ValueError('Nonfinite Stage 2 loss')
    return losses


class Stage2(LegacyStage2):
    """Reuse frozen eval-mode enforcement and expose author-v2 forward features."""
    def __init__(self, encoder, generator, clip, content, distortion, protocol='paper'):
        if protocol not in PROTOCOLS:
            raise ValueError('Unknown author-v2 Stage 2 loss protocol: ' + str(protocol))
        super().__init__(encoder, generator, clip, content, distortion)
        self.protocol = protocol

    def features(self, xu, diagnostics=False):
        validate_image(xu)
        with torch.no_grad():
            fu = self.E(xu)
            clip_u_full = self.clip(clip_preprocess(xu))
            if diagnostics:
                direct = self.G(fu)
        fc, fd = self.C(fu), self.D(fu)
        xc = self.G(fc)
        fidt = self.E(xc)
        xidt = self.G(fidt)
        clip_c_full = self.clip(clip_preprocess(xc))
        values = dict(fu=fu, fc=fc, fd=fd, xc=xc, fidt=fidt, xidt=xidt,
                      clip_u=clip_u_full[1:4], clip_c=clip_c_full[1:4])
        if diagnostics:
            values.update(direct=direct, clip_u_full=clip_u_full, clip_c_full=clip_c_full)
        return values

    def losses(self, values):
        names = ('fu', 'fc', 'fd', 'clip_u', 'clip_c', 'fidt', 'xidt', 'xc')
        return stage2_losses(*(values[name] for name in names), protocol=self.protocol)

    def forward(self, xu):
        return self.losses(self.features(xu))


def build_model(vgg_path, clip_path, g_path, device, protocol='paper', expected_g_sha256=None):
    from models.vggloss import Vgg19_out

    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('Stage 2 author-v2 supports CPU or single CUDA GPU')
    encoder = Vgg19_out(weight_path=str(vgg_path), device=device)
    distortion, content = build_extractors(device)
    generator, origin = load_generator(g_path, sha256(vgg_path), device, expected_g_sha256)
    clip = load_clip_rn50(clip_path, device)
    model = Stage2(encoder, generator, clip, content, distortion, protocol).to(
        device=device, dtype=torch.float32)
    model.g_source = origin
    return model
