import random

import numpy as np
from PIL import Image
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import torch
from torch import nn
from torch.utils.data import DataLoader

from data.stage1_dataset import read_crop
from data.stage2_dataset import Stage2Dataset
from data.stage2_recovery_dataset import RecoveryDataset, audit_pairs
from stage1 import make_scheduler, restore_rng, rng_state
from stage2 import make_optimizer, train_step
from stage2_author_v2_diagnostics import frozen_fingerprints
from stage2_recovery import (
    PROFILES, branch_loss, diagnostic_step, is_detailed, load_parent,
    restore_branch, rng_fingerprints, save_branch,
)
from train_stage1 import sha256
from train_stage2_author_v2 import save_epoch
import train_stage2_recovery as cli


class Toy(nn.Module):
    def __init__(self, profile="R0"):
        super().__init__()
        self.C = nn.Conv2d(3, 3, 1)
        self.D = nn.Conv2d(3, 3, 1)
        self.E, self.G, self.clip = (nn.Identity() for _ in range(3))
        self.profile = profile

    def features(self, x):
        fc, fd = self.C(x), self.D(x)
        return dict(xc=fc, fu=[x], fc=[fc], fd=[fd])

    def losses(self, graph):
        u, c, d = (graph[k][0] for k in ("fu", "fc", "fd"))
        raw = dict(sep=(c+d-u).abs().mean(), clip=c.square().mean(),
                   idt1=c.abs().mean(), idt2=(c+.1).square().mean())
        return branch_loss(raw, self.profile)

    def forward(self, x):
        return self.losses(self.features(x))

    def train(self, mode=True):
        super().train(mode)
        self.E.eval()
        self.G.eval()
        self.clip.eval()
        return self


class RecoveryTests(unittest.TestCase):
    def test_train_entry_continues_two_epochs_with_independent_full_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [root / f"{i}.bmp" for i in range(2)]
            for i, path in enumerate(paths):
                Image.new("RGB",(256,256),(30+i,80,160)).save(path)
            parent = root / "epoch_0005.pth"
            initial = Toy().train()
            opt = make_optimizer(initial)
            sched = make_scheduler(opt,100,100)
            for _ in range(5):
                train_step(initial,opt,torch.rand(2,3,4,4))
                sched.step()
            parent_config = dict(steps_per_epoch=1,root=str(root))
            save_epoch(parent,initial,opt,sched,5,5,parent_config)
            digest = sha256(parent)
            snapshot = rng_state()
            first = next(iter(DataLoader(RecoveryDataset(paths),batch_size=2,shuffle=True,num_workers=0)))
            restore_rng(snapshot)
            first_names = tuple(Path(p).name for p in first["Xu_path"])
            model = Toy("R2").train()
            opt = make_optimizer(model)
            sched = make_scheduler(opt,100,100)
            config = dict(steps_per_epoch=1,parent_training=parent_config,profile="R2",
                          frozen_sha256=frozen_fingerprints(model))
            inv = {"files":{p.name:{"sha256":sha256(p)} for p in paths}}
            arguments = SimpleNamespace(parent_checkpoint=parent,resume=None,end_epoch=7,profile="R2")
            out = root/"isolated"
            out.mkdir()
            state = dict(step=0,processed=0)
            with patch.multiple(cli,E5_SHA256=digest,N_PER_EPOCH=1,FIRST_E6=first_names):
                cli.train(arguments,out,(paths,inv,torch.device("cpu"),model,opt,sched,config),state)
            self.assertEqual(sha256(parent),digest)
            self.assertEqual(state,{"step":7,"processed":4})
            end = json.loads((out/"end.json").read_text(encoding="utf-8"))
            self.assertEqual((end["status"],end["epoch"]),("completed",7))
            for epoch in (6,7):
                path = out/f"epoch_{epoch:04}.pth"
                self.assertEqual(restore_branch(path,model,opt,sched,config),(epoch,epoch))
            lines = [json.loads(line) for line in (out/"metrics.jsonl").read_text().splitlines()]
            self.assertEqual([row["t_from_e5"] for row in lines],[1,2])
            self.assertEqual(len(list((out/"step_probes").glob("*.png"))),4)

    def test_recovery_sampler_matches_formal_for_two_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp) / f"{i}.bmp" for i in range(5)]
            for i, file in enumerate(files):
                image = np.random.default_rng(i).integers(0, 255, (272, 288, 3), dtype=np.uint8)
                Image.fromarray(image).save(file)
            before = rng_state()
            original = DataLoader(Stage2Dataset(files), batch_size=2, shuffle=True, num_workers=0)
            expected = [batch for _ in range(2) for batch in original]
            after = rng_fingerprints()
            restore_rng(before)
            observed = DataLoader(RecoveryDataset(files), batch_size=2, shuffle=True, num_workers=0)
            batches = [batch for _ in range(2) for batch in observed]
            self.assertEqual(len(batches), 6)
            for old, new in zip(expected, batches):
                self.assertEqual(old["Xu_path"], new["Xu_path"])
                self.assertTrue(torch.equal(old["Xu"], new["Xu"]))
            self.assertEqual(rng_fingerprints(), after)

    def test_reflect_crop_matches_formal_and_keeps_rng(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        tmp_path = Path(temporary.name)
        raw = tmp_path / "raw"
        reference = tmp_path / "Reference"
        raw.mkdir()
        reference.mkdir()
        rgb = np.random.default_rng(7).integers(0, 200, (224, 352, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(raw / "9.bmp")
        Image.fromarray(rgb + 10).save(reference / "9.bmp")
        pairs = audit_pairs([raw / "9.bmp"], reference)
        paired = RecoveryDataset([raw / "9.bmp"], pairs)
        random.seed(80)
        expected = read_crop(raw / "9.bmp", allow_uvtd_reflect=True)
        expected_state = random.getstate()
        random.seed(80)
        row = paired[0]
        assert torch.equal(row["Xu"], expected)
        assert torch.allclose(row["Reference"] - row["Xu"], torch.full_like(expected, 20/255), atol=2e-7)
        assert random.getstate() == expected_state
        x, y = row["crop_xy"]
        assert 0 <= x <= 96 and y == 0 and row["padding"] == [0, 16, 0, 16]
        Image.fromarray(rgb[:200]).save(reference / "9.bmp")
        with self.assertRaisesRegex(ValueError, "size"):
            audit_pairs([raw / "9.bmp"], reference)


    def test_missing_extra_and_duplicate_pair_stem(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        tmp_path = Path(temporary.name)
        raw = tmp_path / "a.bmp"
        ref = tmp_path / "ref"
        ref.mkdir()
        Image.new("RGB", (256, 256)).save(raw)
        with self.assertRaisesRegex(ValueError, "coverage"):
            audit_pairs([raw], ref)
        for name in ("a.bmp", "a.png"):
            Image.new("RGB", (256, 256)).save(ref / name)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit_pairs([raw], ref)


    def test_profiles_and_reconstruction_have_gradients(self):
        assert [PROFILES[k].lr for k in ("R0","R1","R2","R3")] == [1e-4,1e-5,1e-4,1e-4]
        raw = dict(zip(("sep","clip","idt1","idt2"), map(torch.tensor, (1.,2.,3.,4.))))
        assert [branch_loss(raw, k)["total"].item() for k in ("R0","R1","R2","R3")] == [13,13,10,14]
        with self.assertRaisesRegex(ValueError, "Reference"):
            branch_loss(raw, "R4-Ref")
        with self.assertRaisesRegex(ValueError, "Reference"):
            branch_loss(raw, "R0", torch.zeros(1), torch.ones(1))
        xc = torch.zeros(2,3,4,4, requires_grad=True)
        ref = torch.ones_like(xc)
        result = branch_loss(raw, "R4-Ref", xc, ref)
        assert result["rec"].item() == 1 and result["total"].item() == 23
        assert branch_loss(raw, "R5-Ref", xc, ref)["total"].item() == 24
        result["total"].backward()
        self.assertAlmostEqual(xc.grad.abs().sum().item(), 10, places=5)


    def test_parent_fork_lr_and_strict_branch_resume(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        tmp_path = Path(temporary.name)
        torch.manual_seed(7)
        model = Toy()
        opt = make_optimizer(model)
        scheduler = make_scheduler(opt, 100, 100)
        for _ in range(5):
            train_step(model, opt, torch.rand(2,3,4,4))
            scheduler.step()
        parent = tmp_path / "epoch_0005.pth"
        config = dict(steps_per_epoch=1)
        save_epoch(parent, model, opt, scheduler, 5, 5, config)
        source_digest = sha256(parent)
        fork = Toy("R1")
        fo = make_optimizer(fork)
        fs = make_scheduler(fo, 100, 100)
        with self.assertRaisesRegex(ValueError, "SHA"):
            load_parent(parent, "0"*64, config, fork, fo, fs, "R1")
        with self.assertRaisesRegex(ValueError, "config"):
            load_parent(parent, source_digest, dict(config, other=True), fork, fo, fs, "R1")
        assert load_parent(parent, source_digest, config, fork, fo, fs, "R1") == (5,5)
        assert all(torch.equal(p,q) for p,q in zip(model.parameters(),fork.parameters()))
        for a,b in zip(opt.state.values(),fo.state.values()):
            assert all(torch.equal(a[k],b[k]) for k in ("exp_avg","exp_avg_sq","step"))
        assert fs.last_epoch == 5 and fs.base_lrs == [1e-5] and fs.get_last_lr() == [1e-5]
        assert fo.param_groups[0]["initial_lr"] == fo.param_groups[0]["lr"] == 1e-5
        train_step(fork,fo,torch.rand(2,3,4,4))
        fs.step()
        assert fo.param_groups[0]["lr"] == 1e-5
        child = tmp_path / "epoch_0006.pth"
        child_config = dict(steps_per_epoch=1, profile="R1", parent_sha256=source_digest)
        save_branch(child,fork,fo,fs,6,6,child_config)
        with self.assertRaisesRegex(ValueError, "config"):
            restore_branch(child,fork,fo,fs,dict(child_config,profile="R2"))
        assert restore_branch(child,fork,fo,fs,child_config) == (6,6)
        with self.assertRaises(FileExistsError):
            save_branch(child,fork,fo,fs,6,6,child_config)

    def test_panel_audit_cannot_consume_rng(self):
        model = Toy()
        opt = make_optimizer(model)
        xu = torch.zeros(2,3,4,4)
        panels = []
        diagnostic_step(model,opt,xu,detailed=True,panel_writer=panels.append)
        self.assertEqual(panels[0].shape,(2,4,8,3))
        with self.assertRaisesRegex(RuntimeError,"changed RNG"):
            diagnostic_step(model,opt,xu,detailed=True,panel_writer=lambda _:random.random())


    def test_dense_instrumentation_preserves_update_and_rng(self):
        torch.manual_seed(32)
        a,b = Toy(),Toy()
        b.load_state_dict(a.state_dict())
        a_opt,b_opt = make_optimizer(a),make_optimizer(b)
        batch = torch.rand(2,3,4,4)
        snapshot = rng_state()
        wanted = train_step(a,a_opt,batch)
        rand = torch.rand(6)
        restore_rng(snapshot)
        got, diagnostics = diagnostic_step(b,b_opt,batch,detailed=True)
        assert got == wanted
        assert torch.equal(torch.rand(6),rand)
        assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters()))
        assert diagnostics["gradients"]["sep"]["D"] > 0
        assert diagnostics["gradients"]["clip"]["D"] is None
        assert diagnostics["updates"]["C"]["delta_l2"] > 0
        assert all(is_detailed(t) for t in range(240,261)) and not is_detailed(239)
