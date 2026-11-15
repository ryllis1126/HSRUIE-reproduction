"""Stage3 paired RGB masks. Approved engineering policy; never write source data."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.stage1_dataset import UVTD_PADDING


PALETTE = {(0, 0, 0): 0, (0, 0, 255): 1, (0, 255, 0): 2, (0, 255, 255): 3,
           (255, 0, 0): 4, (255, 0, 255): 5, (255, 255, 0): 6, (255, 255, 255): 7}
CLASS_NAMES = ['Class_{}'.format(i) for i in range(8)]
EXCLUDED_SAMPLE_STEMS = frozenset({'2261'})
EXCLUSION_REASON = 'Local official-copy audit: semantic_labels/2261.bmp contains a photograph, not a semantic mask; user-approved exclusion'
PREPROCESS_VERSION = 'stage3-d11-reflect16-padding-only-ignore-shared-crop256-v1'


def decode_mask(image, path='<mask>'):
    """Validate every original pixel before cropping; no RGB conversion or repair."""
    image.load()
    if image.mode != 'RGB':
        raise ValueError('{}: expected native RGB label, got {}'.format(path, image.mode))
    pixels = np.asarray(image, dtype=np.uint8)
    binary = ((pixels == 0) | (pixels == 255)).all(axis=2)
    if not binary.all():
        colors, counts = np.unique(pixels[~binary], axis=0, return_counts=True)
        unknown = [(tuple(map(int, rgb)), int(count)) for rgb, count in zip(colors, counts)]
        raise ValueError('{}: unknown RGB and pixel counts {}'.format(path, unknown))
    ids = (pixels[:, :, 0] // 255) * 4 + (pixels[:, :, 1] // 255) * 2 + pixels[:, :, 2] // 255
    return torch.from_numpy(ids.astype(np.int64, copy=True))


def read_stems(manifest):
    names = Path(manifest).read_text(encoding='utf-8-sig').splitlines()
    stems = []
    for name in names:
        name = name.strip()
        if not name:
            continue
        p = Path(name)
        stem = p.stem if p.suffix.lower() == '.bmp' else name
        if p.name != name or '/' in name or '\\' in name or ':' in name or stem in ('.', '..'):
            raise ValueError('Manifest requires sample stems or BMP basenames, no paths: '+name)
        if stem in EXCLUDED_SAMPLE_STEMS:
            raise ValueError('Manifest explicitly includes excluded sample: '+stem)
        stems.append(stem)
    if not stems or len(set(stems)) != len(stems):
        raise ValueError('Manifest must be nonempty and unique')
    return stems


def label_inventory(mask_root, manifest=None):
    root = Path(mask_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Not a label directory: '+str(root))
    by_stem = {}
    for path in sorted(root.iterdir()):
        if path.is_file():
            if path.suffix.lower() != '.bmp':
                raise ValueError('Unexpected non-BMP file in semantic domain: '+str(path))
            resolved = path.resolve(strict=True)
            if root not in resolved.parents or path.stem in by_stem:
                raise ValueError('Duplicate or outside-domain label: '+str(path))
            by_stem[path.stem] = resolved
    excluded = [{'stem': stem, 'path': str(root/(stem+'.bmp')), 'present': stem in by_stem,
                 'reason': EXCLUSION_REASON} for stem in sorted(EXCLUDED_SAMPLE_STEMS)]
    if manifest is None:
        stems = sorted(set(by_stem) - EXCLUDED_SAMPLE_STEMS)
    else:
        stems = read_stems(manifest)
    if not stems:
        raise ValueError('No eligible semantic labels')
    missing = [stem for stem in stems if stem not in by_stem]
    if missing:
        raise ValueError('Missing semantic labels: '+repr(missing))
    return {'paths': [by_stem[s] for s in stems], 'excluded': excluded,
            'discovered_bmp': len(by_stem), 'eligible_count': len(set(by_stem)-EXCLUDED_SAMPLE_STEMS)}


def check_labels(paths):
    """Full color-only semantic-domain gate; deliberately no full Raw pairing sweep."""
    records, errors = [], []
    counts, coverage = Counter(), Counter()
    for path in paths:
        path = Path(path)
        if path.stem in EXCLUDED_SAMPLE_STEMS:
            raise ValueError('Excluded sample must not be decoded: '+str(path))
        try:
            with Image.open(path) as image:
                target = decode_mask(image, path)
                if image.format != 'BMP':
                    raise ValueError('{}: label container must be BMP'.format(path))
                per_class = torch.bincount(target.flatten(), minlength=8).tolist()
                record = {'path': str(path), 'stem': path.stem, 'size': list(image.size),
                          'mode': image.mode, 'class_pixels': per_class,
                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            records.append(record)
            for i, n in enumerate(per_class):
                counts[i] += n
                coverage[i] += int(n > 0)
        except (OSError, ValueError) as exc:
            errors.append({'path': str(path), 'error': str(exc)})
    return {'count': len(paths), 'readable_valid': len(records), 'records': records,
            'errors': errors, 'data_ready': bool(paths) and not errors,
            'class_pixels': [counts[i] for i in range(8)],
            'image_coverage': [coverage[i] for i in range(8)],
            'unknown_policy': 'error; never ignore/quantize/filter', 'skipped': 0}


def resize_pair(raw, mask, size):
    """Explicit utility only, NOT used by default Dataset; discrete masks use NEAREST."""
    return raw.resize(size, Image.Resampling.BICUBIC), mask.resize(size, Image.Resampling.NEAREST)


def prepare_pair(raw, label, ignore_index=None):
    if ignore_index is not None and (type(ignore_index) is not int or 0 <= ignore_index < 8):
        raise ValueError('Padding ignore_index must be an explicit integer outside 0..7')
    raw.load()
    pixels = np.array(raw.convert('RGB'), copy=True)
    target = label.numpy().copy()
    w, h = raw.size
    if label.dtype != torch.long or target.shape != (h, w) or not ((target >= 0) & (target < 8)).all():
        raise ValueError('Raw/label native dimensions or decoded ID contract mismatch')
    padding = (0, 0, 0, 0)
    if min(w, h) < 256:
        if (w, h) not in UVTD_PADDING or ignore_index is None:
            raise ValueError('Unsupported/unconfirmed short-image padding: '+repr((w, h)))
        padding = UVTD_PADDING[(w, h)]
    left, top, right, bottom = padding
    valid = np.ones((h, w), dtype=bool)
    if any(padding):
        axes = ((top, bottom), (left, right))
        pixels = np.pad(pixels, axes+((0, 0),), mode='reflect')
        target = np.pad(target, axes, mode='constant', constant_values=ignore_index)
        valid = np.pad(valid, axes, mode='constant', constant_values=False)
    return pixels, target, valid, {'original_size': [w, h], 'padding': list(padding),
        'padded_size': [pixels.shape[1], pixels.shape[0]], 'policy': PREPROCESS_VERSION,
        'strategy': 'reflect_raw_padding_ignore_then_crop' if any(padding) else 'random_crop256',
        'ignore_index': ignore_index}


class Stage3Dataset(Dataset):
    def __init__(self, raw_root, mask_root, stems, ignore_index=None):
        self.raw_root = Path(raw_root).resolve(strict=True)
        self.mask_root = Path(mask_root).resolve(strict=True)
        self.stems = list(stems)
        if not self.stems or len(set(self.stems)) != len(self.stems):
            raise ValueError('Samples must be nonempty and unique')
        for stem in self.stems:
            if stem in EXCLUDED_SAMPLE_STEMS:
                raise ValueError('Stage3 excluded sample: '+stem)
            if not isinstance(stem, str) or Path(stem).name != stem or any(c in stem for c in '/\\:.'):
                raise ValueError('Samples must be plain stems')
        self.ignore_index = ignore_index

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, index):
        stem = self.stems[index]
        raw_path, mask_path = (root/(stem+'.bmp') for root in (self.raw_root, self.mask_root))
        for root, path in ((self.raw_root, raw_path), (self.mask_root, mask_path)):
            resolved = path.resolve(strict=True)
            if root not in resolved.parents:
                raise ValueError('Selected image outside domain: '+str(path))
        with Image.open(mask_path) as mask:
            label = decode_mask(mask, mask_path)
        with Image.open(raw_path) as raw:
            pixels, target, valid, metadata = prepare_pair(raw, label, self.ignore_index)
        h, w = target.shape
        x, y = random.randint(0, w-256), random.randint(0, h-256)
        image = torch.from_numpy(pixels[y:y+256, x:x+256].copy()).permute(2,0,1).contiguous().float().div_(255).sub_(.5).div_(.5)
        metadata['crop_xy'] = [x, y]
        return {'Xu': image, 'target': torch.from_numpy(target[y:y+256, x:x+256].copy()),
                'valid': torch.from_numpy(valid[y:y+256, x:x+256].copy()),
                'Xu_path': str(raw_path), 'mask_path': str(mask_path),
                'metadata': json.dumps(metadata, sort_keys=True)}
