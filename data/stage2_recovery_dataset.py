"""Stage 2 crop provenance and an optional synchronized Reference target."""

from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from data.stage1_dataset import EXTENSIONS, UVTD_PADDING, prepare_image


def audit_pairs(raw_paths, reference_root):
    """Validate complete one-to-one coverage and geometry without writing images."""
    def index(paths):
        result = {}
        for path in paths:
            key = path.stem.casefold()
            if key in result:
                raise ValueError(f"Duplicate pair stem: {path}")
            result[key] = path
        return result

    raw = index(Path(p) for p in raw_paths)
    root = Path(reference_root).resolve(strict=True)
    refs = index(p.resolve() for p in root.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not raw or raw.keys() != refs.keys():
        raise ValueError(f"Reference coverage differs: missing={len(raw.keys()-refs.keys())}, "
                         f"extra={len(refs.keys()-raw.keys())}")
    pairs = {}
    for key, path in raw.items():
        with Image.open(path) as xu, Image.open(refs[key]) as reference:
            w, h = xu.size
            if xu.size != reference.size or (min(xu.size) < 256 and xu.size not in UVTD_PADDING):
                raise ValueError(f"Unsupported or mismatched pair size: {path}, {xu.size} {reference.size}")
            if xu.mode != "RGB" or reference.mode != "RGB":
                raise ValueError(f"Expected RGB pair: {path}")
            pairs[path] = {"reference": refs[key], "size": [w,h],
                           "padding": list(UVTD_PADDING.get((w,h), (0,0,0,0)))}
    return pairs


def to_normalized_crop(image, box):
    pixels = np.array(image.crop(box), dtype=np.uint8, copy=True)
    return torch.from_numpy(pixels).permute(2,0,1).contiguous().float().div_(255).sub_(0.5).div_(0.5)


class RecoveryDataset(Dataset):
    def __init__(self, raw_paths, pairs=None):
        self.paths = [Path(path) for path in raw_paths]
        if not self.paths or len(self.paths) != len(set(self.paths)):
            raise ValueError("Expected nonempty unique Raw paths")
        if pairs is not None and set(pairs) != set(self.paths):
            raise ValueError("Reference coverage differs from the selected Raw paths")
        self.pairs = pairs

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as source:
            image, meta = prepare_image(source, allow_uvtd_reflect=True)
            w,h = image.size
            x,y = random.randint(0,w-256), random.randint(0,h-256)
            box = (x,y,x+256,y+256)
            row = {"Xu": to_normalized_crop(image, box), "Xu_path": str(path),
                   "crop_xy": [x,y], "padding": list(meta["padding"].values())}
        if self.pairs is not None:
            pair = self.pairs[path]
            with Image.open(pair["reference"]) as source:
                reference, ref_meta = prepare_image(source, allow_uvtd_reflect=True)
                if meta != ref_meta or list(source.size) != pair["size"]:
                    raise ValueError(f"Pair geometry changed after preflight: {path}")
                row.update(Reference=to_normalized_crop(reference, box),
                           Reference_path=str(pair["reference"]))
        return row
