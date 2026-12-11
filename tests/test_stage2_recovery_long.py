"""Regression coverage for the R0 E20 → E200 continuation."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from stage1 import make_scheduler, rng_state
from stage2 import make_optimizer, train_step
from stage2_author_v2_diagnostics import frozen_fingerprints
import stage2_recovery as recovery
from test_stage2_recovery import Toy
from train_stage1 import sha256
from train_stage2 import equal_state
import train_stage2_recovery as cli


def fixture_model(completed_epochs=0):
    model = Toy().train()
    optimizer = make_optimizer(model)
    scheduler = make_scheduler(optimizer, 100, 100)
    for _ in range(completed_epochs):
        train_step(model, optimizer, torch.rand(2, 3, 4, 4))
        scheduler.step()
    return model, optimizer, scheduler


class RecoveryLongTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def assert_rng_equal(self, left, right):
        for key in ("python", "torch", "cuda"):
            self.assertTrue(equal_state(left[key], right[key]), key)
        self.assertEqual(left["numpy"][0], right["numpy"][0])
        np.testing.assert_array_equal(left["numpy"][1], right["numpy"][1])
        self.assertEqual(left["numpy"][2:], right["numpy"][2:])

    def test_cli_long_run_requires_existing_r0_resume(self):
        common = [
            "--underwater-root", "raw", "--underwater-manifest", "raw.txt",
            "--inventory", "inventory.json", "--source-config", "config.json",
            "--vgg-weights", "vgg.pth", "--clip-weights", "clip.pt",
            "--stage1-checkpoint", "g.pth", "--output-root", "runs", "--run-id", "p29",
        ]
        train = cli.parser().parse_args(
            ["train", *common, "--profile", "R0", "--resume", "epoch_0020.pth",
             "--checkpoint-sha256", "a"*64, "--end-epoch", "200"]
        )
        cli.require_source_args(train)
        for wrong_args in ({"profile": "R2"}, {"resume": None, "parent_checkpoint": Path("epoch_0005.pth"),
                                             "checkpoint_sha256": None}):
            with self.assertRaisesRegex(ValueError, "R0"):
                cli.require_source_args(SimpleNamespace(**{**vars(train), **wrong_args}))
        evaluation = cli.parser().parse_args(
            ["evaluate", *common, "--profile", "R0", "--checkpoint", "epoch_0200.pth",
             "--checkpoint-sha256", "b"*64, "--expected-epoch", "200", "--probe-manifest", "p50.txt"]
        )
        cli.require_source_args(evaluation)

    def test_pinned_e20_migration_keeps_payload_and_rejects_other_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = {"steps_per_epoch": 2690, "profile": "R0", "manifest_sha256": "stable",
                   "source_sha256": {"train_stage2_recovery.py": "a"*64,
                                     "stage2_recovery.py": "b"*64, "stage2.py": "c"*64}}
            new = copy.deepcopy(old)
            changed = {"train_stage2_recovery.py": "d"*64, "stage2_recovery.py": "e"*64}
            new["source_sha256"].update(changed)
            manifest = root/"migration.json"
            manifest.write_text(json.dumps({name: {"from":old["source_sha256"][name], "to":digest}
                                            for name,digest in changed.items()}), encoding="utf-8")
            model, opt, sched = fixture_model(20)
            original = root/"epoch_0020.pth"
            recovery.save_branch(original, model, opt, sched, 20, 53800, old)
            expected = sha256(original)
            fresh = fixture_model()
            with patch.multiple(recovery, P28_R0_E20_SHA256=expected, P29_MIGRATION_MANIFEST=manifest):
                found = recovery.read_branch(original, new, expected)
                self.assertEqual(found["config"], old)
                self.assertEqual(recovery.restore_branch(original, *fresh, new, expected), (20,53800))
                self.assertEqual(fresh[2].get_last_lr(), [1e-4])
                self.assertTrue(equal_state(found["optimizer"], fresh[1].state_dict()))
                self.assertTrue(equal_state(found["scheduler"], fresh[2].state_dict()))
                self.assertTrue(equal_state(found["model"], fresh[0].state_dict()))
                self.assert_rng_equal(found["rng"], rng_state())
                for path,value in (("manifest_sha256","different"),("profile","R2")):
                    with self.assertRaisesRegex(ValueError, "config"):
                        recovery.read_branch(original, {**new, path:value}, expected)
                for name in ("stage2.py","stage2_recovery.py"):
                    with self.assertRaisesRegex(ValueError, "config"):
                        recovery.read_branch(original, dict(new,source_sha256={**new["source_sha256"], name:"f"*64}), expected)
                with self.assertRaisesRegex(ValueError, "SHA"):
                    recovery.read_branch(original, new, "0"*64)
                with self.assertRaisesRegex(ValueError, "config"):
                    recovery.read_branch(original, new)
            self.assertEqual(sha256(original), expected)

    def test_e21_to_e200_epoch_steps_scheduler_and_resumed_intermediate_state(self):
        # One synthetic update per epoch. The real absolute-step mapping is checked separately.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model, opt, sched = fixture_model(20)
            config = dict(profile="R0",steps_per_epoch=1,frozen_sha256=frozen_fingerprints(model),
                          parent_training=dict(root=str(root)))
            start = root/"epoch_0020.pth"
            recovery.save_branch(start,model,opt,sched,20,20,config)

            class SyntheticLoader:
                def __iter__(self):
                    yield dict(Xu=torch.rand(2,3,4,4),Xu_path=["1.bmp","2.bmp"])

            def continue_from(source, to_epoch, folder):
                directory = root/folder
                directory.mkdir()
                args = SimpleNamespace(profile="R0",parent_checkpoint=None,resume=source,
                    checkpoint_sha256=sha256(source),end_epoch=to_epoch)
                runtime = ([root/"1.bmp"],{},torch.device("cpu"),*fixture_model(),config)
                with patch.multiple(cli,N_PER_EPOCH=1,DENSE_STEPS=15,
                                    DataLoader=lambda *args,**kwargs:SyntheticLoader()), \
                     patch.object(cli,"diagnostic_step",side_effect=AssertionError("Diagnostics were replayed")), \
                     patch("builtins.print"):
                    cli.train(args,directory,runtime,dict(step=0,processed=0))
                return directory

            direct = continue_from(start,200,"direct")
            middle = continue_from(start,125,"middle")
            tail = continue_from(middle/"epoch_0125.pth",200,"resumed")
            logs = [json.loads(line) for line in (direct/"metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["global_step"] for r in logs],list(range(21,201)))
            self.assertEqual(len(list(direct.glob("*.pth.sha256"))),180)
            self.assertEqual({r["epoch"]:r["lr"] for r in logs if r["epoch"] in (21,101,102,200)},
                             {21:1e-4,101:1e-4,102:1e-4*(1-1/100),200:1e-4*(1-99/100)})
            self.assertEqual((tail/"metrics.jsonl").read_bytes(),
                             b"".join((direct/"metrics.jsonl").read_bytes().splitlines(keepends=True)[105:]))
            single, split = [recovery.read_branch(folder/"epoch_0200.pth",config) for folder in (direct,tail)]
            for key in ("model","optimizer","scheduler"):
                self.assertTrue(equal_state(single[key], split[key]),key)
            self.assert_rng_equal(single["rng"], split["rng"])
            self.assertEqual(single["scheduler"]["_last_lr"],[0.0])
            self.assertEqual(json.loads((direct/"end.json").read_text())["epoch"],200)

    def test_real_step_numbering_from_e20_to_e21_without_dense_diagnostics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            states = fixture_model(20)
            config = dict(profile="R0", steps_per_epoch=2690, parent_training=dict(root=str(root)),
                          frozen_sha256=frozen_fingerprints(states[0]))
            source = root/"epoch_0020.pth"
            recovery.save_branch(source,*states,20,53800,config)
            args = SimpleNamespace(profile="R0",parent_checkpoint=None,resume=source,
                                   checkpoint_sha256=sha256(source),end_epoch=21)
            runtime = ([root/"1.bmp"],{},torch.device("cpu"),*fixture_model(),config)
            folder = root/"e21"
            folder.mkdir()
            state = dict(step=0,processed=0)
            batch = dict(Xu=torch.rand(2,3,4,4),Xu_path=["1.bmp","2.bmp"])
            with patch.object(cli,"DataLoader",return_value=[batch]*2690), \
                 patch.object(cli,"diagnostic_step",side_effect=AssertionError("Diagnostics were replayed")), \
                 patch("builtins.print"):
                cli.train(args,folder,runtime,state)
            with (folder/"metrics.jsonl").open() as f:
                first = json.loads(next(f))
            self.assertEqual((first["epoch"],first["global_step"],first["t_from_e5"],first["lr"]),
                             (21,53801,40351,1e-4))
            last = recovery.read_branch(folder/"epoch_0021.pth",config)
            self.assertEqual((last["epoch"],last["global_step"]), (21,56490))
