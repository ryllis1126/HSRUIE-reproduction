import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image

import torch
from torch import nn

from stage1 import make_scheduler, seed_everything
from stage2 import make_optimizer
from stage2_recovery import branch_loss, rng_fingerprints
from train_stage2 import equal_state
from stage2_paired import paired_step, save_package, load_package, reference_metrics
from stage2_author_v2_diagnostics import frozen_fingerprints
from data.stage2_recovery_dataset import RecoveryDataset, audit_pairs
from train_stage1 import sha256
from train_stage2_paired import train


class Toy(nn.Module):
    def __init__(self, profile):
        super().__init__()
        self.profile = profile
        self.C, self.D = nn.Conv2d(3, 3, 1), nn.Conv2d(3, 3, 1)
        self.G, self.E, self.clip = nn.Identity(), nn.Identity(), nn.Identity()

    def train(self, mode=True):
        super().train(mode)
        for frozen in (self.G,self.E,self.clip):
            frozen.eval()
        return self

    def features(self, x):
        c, d = self.C(x), self.D(x)
        return dict(fu=[x]*3, fc=[c]*3, fd=[d]*3, xc=c, xidt=c*.9)

    def losses(self, g, ref):
        c, d, u = (g[k][0] for k in ('fc','fd','fu'))
        raw = dict(sep=(c+d-u).abs().mean(), clip=c.square().mean(),
                   idt1=c.abs().mean(), idt2=(c+.2).abs().mean())
        return branch_loss(raw, self.profile, c, ref)


class PairedTests(unittest.TestCase):
    def test_observation_and_resume_match_continuous(self):
        for profile in ('R4-Ref','R5-Ref'):
            def fresh():
                model = Toy(profile)
                opt = make_optimizer(model)
                return model, opt, make_scheduler(opt,100,100)
            def update(parts, detailed):
                x = torch.rand(2,3,12,12) * random.random()
                return paired_step(parts[0], parts[1], x, x*.8, detailed)
            with tempfile.TemporaryDirectory() as tmp:
                cfg = dict(profile=profile, steps_per_epoch=1)
                seed_everything(7)
                a = fresh()
                update(a, False)
                a[2].step()
                expected = update(a, False)[0]
                state = rng_fingerprints()
                seed_everything(7)
                b = fresh()
                _, diag, _ = update(b, True)
                self.assertIsNone(diag['gradients']['rec']['D'])
                self.assertGreater(diag['gradients']['rec']['C'],0)
                b[2].step()
                p = Path(tmp)/'epoch_0001.pth'
                digest = save_package(p, b, cfg, 1, 1)
                c = fresh()
                with self.assertRaises(ValueError):
                    load_package(p, '0'*64, c, cfg, 1)
                with self.assertRaises(ValueError):
                    load_package(p, digest, c, dict(cfg,profile='other'), 1)
                load_package(p, digest, c, cfg, 1)
                self.assertEqual(update(c, True)[0],expected)
                self.assertEqual(rng_fingerprints(),state)
                for left,right in zip(a,c):
                    self.assertTrue(equal_state(left.state_dict(),right.state_dict()))

    def test_reference_metrics(self):
        x = torch.zeros(1,3,16,16)
        m = reference_metrics(x,x)
        self.assertEqual(m['rec'],0)
        self.assertAlmostEqual(m['ssim'],1,places=6)
        self.assertAlmostEqual(reference_metrics(x,x+1)['psnr_db'],6.0206,places=4)

    def test_epoch_files_and_shuffled_crop_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for domain in ('raw','ref'):
                (root/domain).mkdir()
                for i in range(4):
                    path = root/domain/f'{i}.bmp'
                    Image.new('RGB',(270,266),(i*45,100,150)).save(path)
                    if domain=='raw':
                        paths.append(path)
            pairs = audit_pairs(paths,root/'ref')
            data = RecoveryDataset(paths,pairs)
            def execute(name,end,source=None):
                out = root/name
                out.mkdir()
                (out/'checkpoint_source.json').write_text('{}')
                seed_everything(23)
                model = Toy('R4-Ref').train()
                opt = make_optimizer(model)
                parts = model,opt,make_scheduler(opt,100,100)
                cfg = dict(profile='R4-Ref',steps_per_epoch=2,frozen_sha256=frozen_fingerprints(model))
                if source:
                    load_package(source,sha256(source),parts,cfg,1)
                with patch('train_stage2_paired.evaluate'):
                    train(parts,cfg,data,paths,pairs,'cpu',out,int(bool(source)),end)
                return parts
            complete = execute('continuous',2)
            execute('first',1)
            resumed = execute('restored',2,root/'first/epoch_0001.pth')
            for a,b in zip(complete,resumed):
                self.assertTrue(equal_state(a.state_dict(),b.state_dict()))
            self.assertEqual((root/'continuous/metrics.jsonl').read_bytes(),
                             (root/'first/metrics.jsonl').read_bytes()+(root/'restored/metrics.jsonl').read_bytes())
            self.assertTrue((root/'first/epoch_0000.pth.sha256').is_file())
            self.assertTrue((root/'first/step_000000.json').is_file())
