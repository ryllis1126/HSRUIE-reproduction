"""Independent Stage 2 experiment contracts and same-forward instrumentation."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import pickle

import torch

from stage1 import restore_rng, rng_state
from stage2_author_v2 import Stage2
from train_stage1 import checkpoint_digest, sha256
from train_stage2_author_v2 import read_epoch


@dataclass(frozen=True)
class Profile:
    weights: tuple
    lr: float = 1e-4
    reconstruction: float = 0.0


PROFILES = {
    "R0": Profile((1,1,2,1)), "R1": Profile((1,1,2,1), lr=1e-5),
    "R2": Profile((1,1,1,1)), "R3": Profile((1,1,1,2)),
    "R4-Ref": Profile((1,1,2,1), reconstruction=10),
    "R5-Ref": Profile((1,1,1,2), reconstruction=10),
}
COMPONENTS = ("sep","clip","idt1","idt2")
BRANCH_FORMAT = "stage2-author-v2/recovery-epoch-v1"
P28_R0_E20_SHA256 = "caa7f10cab8b0085510649f27d98ec13b96cc5aaea55e1df3b343d9bc4d998c7"
P29_MIGRATION_MANIFEST = Path(__file__).with_name("stage2_recovery_p29_migration.json")
P29_CHANGED_SOURCES = {"train_stage2_recovery.py", "stage2_recovery.py"}


def max_recovery_epoch(profile):
    return 200 if profile == "R0" else 20


def branch_loss(raw, profile, xc=None, reference=None):
    spec = PROFILES[profile]
    losses = {key: raw[key] for key in COMPONENTS}
    w = spec.weights
    total = w[0]*losses["sep"] + w[1]*losses["clip"] + w[2]*losses["idt1"] + w[3]*losses["idt2"]
    if spec.reconstruction:
        if (xc is None or reference is None or xc.shape != reference.shape
                or not torch.isfinite(reference).all() or (reference.abs()>1).any()):
            raise ValueError("Expected a finite, aligned Reference tensor in [-1,1]")
        losses["rec"] = (xc-reference).abs().mean()
        total = total + spec.reconstruction * losses["rec"]
    elif reference is not None:
        raise ValueError("Reference is only supported by the paired profiles")
    losses["total"] = total
    if not torch.stack(list(losses.values())).isfinite().all():
        raise ValueError("Nonfinite branch loss")
    return losses


class RecoveryModel(Stage2):
    def __init__(self, model, profile):
        super().__init__(model.E, model.G, model.clip, model.C, model.D, protocol="paper")
        self.profile = profile

    def losses(self, graph, reference=None):
        return branch_loss(super().losses(graph), self.profile, graph["xc"], reference)

    def forward(self, xu, reference=None):
        return self.losses(self.features(xu), reference)


def _apply_state(payload, model, optimizer, scheduler):
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    restore_rng(payload["rng"])
    return payload["epoch"], payload["global_step"]


def load_parent(path, expected_sha256, expected_config, model, optimizer, scheduler, profile):
    if sha256(path) != expected_sha256:
        raise ValueError("Parent SHA-256 mismatch")
    payload = read_epoch(path)
    if payload["epoch"] != 5 or payload["config"] != expected_config:
        raise ValueError("Parent epoch or config mismatch")
    epoch, step = _apply_state(payload, model, optimizer, scheduler)
    if profile == "R1":
        lr = PROFILES[profile].lr
        scheduler.base_lrs = [lr] * len(optimizer.param_groups)
        scheduler._last_lr = scheduler.base_lrs.copy()
        optimizer.defaults["lr"] = lr
        for group in optimizer.param_groups:
            group.update(lr=lr, initial_lr=lr)
    return epoch, step


def save_branch(path, model, optimizer, scheduler, epoch, step, config):
    if (not 6 <= epoch <= max_recovery_epoch(config.get("profile"))
            or step != epoch*config["steps_per_epoch"] or scheduler.last_epoch != epoch):
        raise ValueError("Invalid recovery checkpoint boundary")
    with path.open("xb") as stream:
        torch.save(dict(format=BRANCH_FORMAT, epoch=epoch, global_step=step, config=config,
                        model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), rng=rng_state()), stream)
    return checkpoint_digest(path)


def _matches_p28_r0_e20(payload, config, digest, expected_sha256):
    """Translate only the source digests of the authenticated P2.8 R0 E20."""
    if (digest != P28_R0_E20_SHA256 or expected_sha256 != digest
            or config.get("profile") != "R0" or payload.get("epoch") != 20
            or payload.get("global_step") != 53800):
        return False
    transitions = json.loads(P29_MIGRATION_MANIFEST.read_text(encoding="utf-8"))
    if set(transitions) != P29_CHANGED_SOURCES:
        raise ValueError("Invalid P2.9 source migration manifest")
    previous = dict(config["source_sha256"])
    for name, transition in transitions.items():
        if previous.get(name) != transition["to"]:
            return False
        previous[name] = transition["from"]
    return payload["config"] == dict(config, source_sha256=previous)


def read_branch(path, config, expected_sha256=None):
    digest = sha256(path)
    if (path.with_suffix(".pth.sha256").read_text(encoding="ascii").split() != [digest,path.name]
            or (expected_sha256 is not None and digest != expected_sha256)):
        raise ValueError("Recovery checkpoint SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (payload.get("format") != BRANCH_FORMAT
            or (payload.get("config") != config
                and not _matches_p28_r0_e20(payload, config, digest, expected_sha256))):
        raise ValueError("Recovery checkpoint format or config mismatch")
    epoch = payload["epoch"]
    if (type(epoch) is not int or not 6 <= epoch <= max_recovery_epoch(config.get("profile"))
            or payload["global_step"] != epoch*config["steps_per_epoch"]
            or payload["scheduler"]["last_epoch"] != epoch):
        raise ValueError("Invalid recovery epoch/step/scheduler")
    return payload


def restore_branch(path, model, optimizer, scheduler, config, expected_sha256=None):
    return _apply_state(read_branch(path, config, expected_sha256), model, optimizer, scheduler)


def is_detailed(t):
    return t in {1,2,5,10,20,50,100,200,500,1000} or 240 <= t <= 260


def rng_fingerprints():
    state = rng_state()
    digest = lambda data: hashlib.sha256(data).hexdigest()
    return {"python":digest(pickle.dumps(state["python"], protocol=4)),
            "numpy":digest(pickle.dumps(state["numpy"], protocol=4)),
            "torch":digest(state["torch"].numpy().tobytes()),
            "cuda":[digest(x.numpy().tobytes()) for x in state["cuda"]] if state["cuda"] is not None else None}


def tensor_l2(parts):
    flat_norms = [torch.linalg.vector_norm(v.detach()) for v in parts if v is not None]
    return torch.linalg.vector_norm(torch.stack(flat_norms)).item() if flat_norms else None


def gradient_details(losses, groups):
    params = groups["C"] + groups["D"]
    vectors, norms, cosines = {}, {}, {}
    for loss in (*COMPONENTS, "total"):
        full = torch.autograd.grad(losses[loss], params, retain_graph=True, allow_unused=True)
        vectors[loss] = {"C": full[:len(groups["C"])], "D": full[len(groups["C"]):]}
        norms[loss] = {name:tensor_l2(g) for name,g in vectors[loss].items()}
        for name, norm in norms[loss].items():
            if norm is not None and not math.isfinite(norm):
                raise RuntimeError(f"Nonfinite {loss} gradient on {name}")
    for i, left in enumerate(COMPONENTS):
        for right in COMPONENTS[i+1:]:
            cosines[f"{left}:{right}"] = {}
            for name in groups:
                a,b = norms[left][name],norms[right][name]
                terms = [(u.detach()*v.detach()).sum() for u,v in zip(vectors[left][name],vectors[right][name])
                         if u is not None and v is not None]
                cosines[f"{left}:{right}"][name] = torch.stack(terms).sum().item()/(a*b) if a and b and terms else None
    return norms, cosines


def diagnostic_step(model, optimizer, xu, detailed=False, panel_writer=None):
    groups = {name:tuple(getattr(model,name).parameters()) for name in ("C","D")}
    ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    expected = [id(p) for group in groups.values() for p in group]
    if ids != expected:
        raise ValueError("Expected Adam parameter order C then D")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    graph = model.features(xu)
    losses = model.losses(graph)
    report = {}
    if detailed:
        rng_before = rng_fingerprints()
        report["gradients"], report["gradient_cosines"] = gradient_details(losses, groups)
        feature = [[t.detach().abs().mean().item() for t in graph[k]] for k in ("fu","fc","fd")]
        report["features"] = dict(zip(("fu","fc","fd"),feature))
        for name, items in zip(("fc_over_fu","fd_over_fu"), feature[1:]):
            report["features"][name] = [a/b if b else None for a,b in zip(items,feature[0])]
        report["features"]["sep_by_scale"] = [(u-c-d).detach().abs().mean().item()
                                                for u,c,d in zip(graph["fu"],graph["fc"],graph["fd"])]
        xc = graph["xc"].detach()
        luma = .2126*xc[:,0]+.7152*xc[:,1]+.0722*xc[:,2]
        report["xc_pre"] = dict(min=xc.min().item(),max=xc.max().item(), abs_mean=xc.abs().mean().item(),
                                mean_abs_luma_dx=luma.diff(dim=2).abs().mean().item(),
                                mean_abs_luma_dy=luma.diff(dim=1).abs().mean().item())
        if panel_writer is not None:
            pixels = torch.cat((xu.detach(),xc),dim=3).permute(0,2,3,1)
            panel_writer(pixels.add(1).mul(127.5).clamp(0,255).round().byte().cpu().numpy())
        if rng_before != rng_fingerprints() or any(p.grad is not None for group in groups.values() for p in group):
            raise RuntimeError("Diagnostics changed RNG or populated .grad")
    losses["total"].backward()
    before = {}
    report["total_gradient_l2"] = {}
    for name, params in groups.items():
        norm = tensor_l2([p.grad for p in params])
        if any(p.grad is None for p in params) or not norm or not math.isfinite(norm):
            raise RuntimeError(f"Stage 2 {name} requires finite nonzero gradients")
        report["total_gradient_l2"][name] = norm
        before[name] = [p.detach().clone() for p in params]
    if any(p.grad is not None for m in (model.E,model.G,model.clip) for p in m.parameters()):
        raise RuntimeError("Frozen modules accumulated gradients")
    optimizer.step()
    report["updates"] = {}
    for name, params in groups.items():
        delta = tensor_l2([p.detach()-old for p,old in zip(params,before[name])])
        base = tensor_l2(before[name])
        if not math.isfinite(delta):
            raise RuntimeError(f"Nonfinite {name} parameter update")
        report["updates"][name] = dict(delta_l2=delta, relative_l2=delta/base if base else None)
    return {name:value.detach().item() for name,value in losses.items()}, report
