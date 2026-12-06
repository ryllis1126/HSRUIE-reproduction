"""Stage 2 author-v2 real-model gradient and fixed-probe diagnostics."""
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from compare_stage1 import batch, tile
from train_stage2 import sha256, state_fingerprint, write_json


FROZEN = ("E", "G", "clip")
TRAINABLE = ("C", "D")
OUTPUTS = ("Xu", "G(Fu)", "Xc", "Xidt")
CLIP_RETURNS = ("relu3", "layer1", "layer2", "layer3", "attnpool")


def frozen_fingerprints(model):
    return {name: state_fingerprint(getattr(model, name)) for name in FROZEN}


def verify_frozen(model, expected):
    actual = frozen_fingerprints(model)
    for name in FROZEN:
        module = getattr(model, name)
        if (actual[name] != expected[name] or any(m.training for m in module.modules())
                or any(p.requires_grad or p.grad is not None for p in module.parameters())):
            raise AssertionError(f"Frozen Stage 2 component changed or left eval mode: {name}")
    return actual


def training_snapshot(model):
    return {
        name: {key: p.detach().cpu().clone() for key, p in getattr(model, name).named_parameters()}
        for name in TRAINABLE
    }


def _norms(gradients, label, require_each=False):
    if not gradients or any(g is None for g in gradients):
        raise AssertionError(f"Disconnected Stage 2 gradient: {label}")
    norms = torch.stack([torch.linalg.vector_norm(g.detach()) for g in gradients])
    if not torch.isfinite(norms).all() or not norms.gt(0).any():
        raise AssertionError(f"Nonfinite or all-zero Stage 2 gradient: {label}")
    if require_each and not norms.gt(0).all():
        raise AssertionError(f"Zero Stage 2 gradient at an audited output: {label}")
    return norms.cpu().tolist()


def update_report(model, before):
    """Check one or more effective Adam updates and the last backward pass."""
    result = {}
    for name in TRAINABLE:
        params = dict(getattr(model, name).named_parameters())
        if set(params) != set(before[name]):
            raise AssertionError(f"Stage 2 parameter names changed: {name}")
        changed = sum(not torch.equal(p.detach().cpu(), before[name][key]) for key, p in params.items())
        if not changed:
            raise AssertionError(f"No Stage 2 parameter update: {name}")
        grads = _norms([p.grad for p in params.values()], name)
        result[name] = {"changed_parameter_tensors": changed, "parameter_tensors": len(params),
                        "last_parameter_grad_l2": sum(n * n for n in grads) ** 0.5}
    return result


def _describe(x):
    if x.dtype != torch.float32 or not torch.isfinite(x).all():
        raise AssertionError("Expected finite FP32 Stage 2 output")
    return {"shape": list(x.shape), "dtype": str(x.dtype)}


def gradient_audit(model, xu):
    """Prove image paths independently on a real batch, without an optimizer step."""
    n = len(xu)
    if tuple(xu.shape) != (n, 3, 256, 256) or not n:
        raise ValueError("Gradient audit requires a nonempty RGB 256x256 batch")
    was_training = model.training
    model.eval()
    captures = {name: [] for name in CLIP_RETURNS}

    def capture(name):
        def record(module, inputs, output):
            captures[name].append(output)
        return record

    hooks = [getattr(model.clip.visual, name).register_forward_hook(capture(name))
             for name in CLIP_RETURNS]
    try:
        with torch.enable_grad():
            graph = model.features(xu, diagnostics=True)
            losses = model.losses(graph)
        feature_shapes = [(n, 64, 256, 256), (n, 128, 128, 128), (n, 256, 64, 64)]
        features = {}
        for name in ("fu", "fc", "fd", "fidt"):
            tensors = graph[name]
            if [tuple(x.shape) for x in tensors] != feature_shapes:
                raise AssertionError(f"Unexpected VGG/FE three-scale shapes: {name}")
            features[name] = [_describe(x) for x in tensors]
        for name in ("direct", "xc", "xidt"):
            tensor = graph[name]
            if tensor.shape != xu.shape:
                raise AssertionError(f"Unexpected SAD image shape: {name}")
            features[name] = _describe(tensor)
        shapes = [(n, 64, 112, 112), (n, 256, 56, 56), (n, 512, 28, 28),
                  (n, 1024, 14, 14), (n, 1024)]
        for index, branch in enumerate(("clip_u", "clip_c")):
            returned = graph[branch + "_full"]
            if [tuple(x.shape) for x in returned] != shapes:
                raise AssertionError(f"Unexpected RN50 return shapes: {branch}")
            if any(len(captures[name]) != 2 or returned[i] is not captures[name][index]
                   for i, name in enumerate(CLIP_RETURNS)):
                raise AssertionError(f"RN50 return module mapping failed: {branch}")
            if len(graph[branch]) != 3 or any(a is not b for a, b in zip(graph[branch], returned[1:4])):
                raise AssertionError(f"RN50 selected features must be from layers 1/2/3: {branch}")
            features[branch + "_full"] = {name: _describe(x) for name, x in zip(CLIP_RETURNS, returned)}

        per_loss = {}
        params = tuple(model.C.parameters())
        for name in ("clip", "idt1", "idt2"):
            # idt1 has a direct Fc term. Its dL/dXc must also be nonzero
            # to demonstrate that the generated VGG branch remains attached.
            outputs = (graph["xc"], *graph["fc"])
            if name == "clip":
                outputs += tuple(graph["clip_c"])
            if name == "idt2":
                outputs += (graph["xidt"], *graph["fidt"])
            gradients = torch.autograd.grad(losses[name], (*outputs, *params),
                                            retain_graph=True, allow_unused=True)
            norms = _norms(gradients[:len(outputs)], name, require_each=True)
            param_norms = _norms(gradients[len(outputs):], f"{name} to C")
            per_loss[name] = {"xc_l2": norms[0], "fc_l2": norms[1:4],
                              "C_parameter_grad_l2": sum(x * x for x in param_norms) ** 0.5}
            if name == "clip":
                per_loss[name]["clip_layers_1_2_3_l2"] = norms[4:]
            if name == "idt2":
                per_loss[name].update(xidt_l2=norms[4], fidt_l2=norms[5:])
        total_grads = torch.autograd.grad(losses["total"], (*graph["fc"], *graph["fd"]),
                                          allow_unused=True)
        total_norms = _norms(total_grads, "total to Fc/Fd", require_each=True)
        return {"feature_contract": features, "losses": {k: v.item() for k, v in losses.items()},
                "per_loss_gradient_norms": per_loss,
                "total_gradient_norms": {"fc_l2": total_norms[:3], "fd_l2": total_norms[3:]}}
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)


def image_metrics(rgb):
    """Measure stored RGB PNGs in 8-bit code values (no contrast stretching)."""
    y = rgb @ np.array([.2126, .7152, .0722])
    contrasts = np.percentile(y, [5, 95])
    dy, dx = np.diff(y, axis=0), np.diff(y, axis=1)
    return {"span_p95_p05_codes": float(contrasts[1] - contrasts[0]),
            "gradient_mae_codes": float((np.abs(dy).sum() + np.abs(dx).sum()) / (dy.size + dx.size))}


def _feature_statistics(tensor):
    return {"mean": tensor.mean().item(), "std_population": tensor.std(unbiased=False).item(),
            "min": tensor.min().item(), "max": tensor.max().item(),
            "abs_mean": tensor.abs().mean().item()}


def _cross_image_mae(images):
    # Widen before subtracting unsigned bytes.
    images = [image.astype(np.int16) for image in images]
    values = [float(np.abs(x - y).mean()) for x, y in combinations(images, 2)]
    return {"pairs": len(values), "mean_codes": float(np.mean(values)) if values else None,
            "median_codes": float(np.median(values)) if values else None}


@torch.no_grad()
def evaluate_probes(model, probe_paths, device, out_dir, batch_size=2):
    """Save every fixed center crop and output, plus per-probe stats and a representative grid."""
    paths = [Path(path).resolve(strict=True) for path in probe_paths]
    if not paths or len(set(paths)) != len(paths) or batch_size < 1:
        raise ValueError("Expected unique, nonempty Stage 2 probes and positive batch size")
    out = Path(out_dir)
    out.mkdir(exist_ok=False)
    probes = [dict(tile(path, water=True), sha256=sha256(path)) for path in paths]
    was_training = model.training
    model.eval()
    records = []
    images = {name: [] for name in OUTPUTS}
    try:
        for pos in range(0, len(probes), batch_size):
            specs = probes[pos:pos + batch_size]
            xu, _ = batch(specs, device)
            graph = model.features(xu, diagnostics=True)
            tensors = (xu, graph["direct"], graph["xc"], graph["xidt"])
            if any(x.shape != xu.shape or not torch.isfinite(x).all() for x in tensors):
                raise AssertionError("Invalid Stage 2 probe image")
            rgb = [x.permute(0, 2, 3, 1).add(1).mul(127.5).clamp(0, 255).round().byte().cpu().numpy()
                   for x in tensors]
            for offset, spec in enumerate(specs):
                index = pos + offset
                single = {k: (tuple(x[offset:offset + 1] for x in v) if isinstance(v, (list, tuple))
                              else v[offset:offset + 1])
                          for k, v in graph.items()}
                losses = {k: v.item() for k, v in model.losses(single).items()}
                stats = {k: [_feature_statistics(x) for x in single[k]] for k in ("fu", "fc", "fd")}
                sep = [(u - c - d).abs().mean().item()
                       for u, c, d in zip(single["fu"], single["fc"], single["fd"])]
                metrics = {}
                tiles = [x[offset] for x in rgb]
                for name, image in zip(OUTPUTS, tiles):
                    images[name].append(image)
                    metrics[name] = image_metrics(image)
                panel = f"probe_{index:03d}.png"
                Image.fromarray(np.concatenate(tiles, axis=1)).save(out / panel)
                records.append({"index": index, **spec, "panel": panel, "losses": losses,
                                "feature_statistics": stats, "sep_l1_by_scale": sep,
                                "image_metrics": metrics})
        side = 160
        count = min(8, len(records))
        montage = Image.new("RGB", (side * len(OUTPUTS), 26 + side * count), "white")
        labels = ImageDraw.Draw(montage)
        for col, name in enumerate(OUTPUTS):
            labels.text((col * side + 6, 6), name, fill="black")
            for row in range(count):
                thumb = Image.fromarray(images[name][row]).resize((side, side), Image.Resampling.LANCZOS)
                montage.paste(thumb, (col * side, 26 + row * side))
        montage.save(out / "comparison.png")
        summary = {
            "processed_probes": len(records), "failed": 0, "skipped": 0,
            "losses": {k: float(np.mean([r["losses"][k] for r in records])) for k in records[0]["losses"]},
            "images": {name: {
                **{key: float(np.mean([r["image_metrics"][name][key] for r in records]))
                   for key in ("span_p95_p05_codes", "gradient_mae_codes")},
                "cross_image_rgb_mae": _cross_image_mae(images[name]),
            } for name in OUTPUTS},
            "montage_probe_indices": list(range(count)),
        }
        write_json(out / "probes.json", {"summary": summary, "probes": records})
        return summary
    finally:
        model.train(was_training)
