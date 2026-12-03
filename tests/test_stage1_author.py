import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from stage1 import build_model, ranking_loss, stage1_losses


class AuthorProtocolTests(unittest.TestCase):
    def test_mixed_batch_and_hinge_boundary(self):
        air = torch.ones(2, requires_grad=True)
        water = torch.tensor([-1., 1.], requires_grad=True)
        self.assertEqual(ranking_loss(air, water).item(), 0.5)
        loss = ranking_loss(air, water, 'author-backup')
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(torch.equal(air.grad, torch.zeros(2)))
        self.assertTrue(torch.equal(water.grad, torch.zeros(2)))
        for air_sim, water_sim, expected in [(1., -1., 0.), (0., 0.5, 1.5)]:
            a = torch.full((2,), air_sim, requires_grad=True)
            u = torch.full((2,), water_sim, requires_grad=True)
            sr = ranking_loss(a, u, 'author-backup')
            self.assertEqual(sr.item(), expected)
            sr.backward()
            self.assertTrue(torch.equal(a.grad, torch.full_like(a, -0.5 if expected else 0.)))
            self.assertTrue(torch.equal(u.grad, -a.grad))

    def test_author_objective_and_gradients_match_backup(self):
        torch.manual_seed(7)
        a, u, ya, yu = [torch.rand(2, 3, 4, 4).mul(2).sub(1) for _ in range(4)]
        ya.requires_grad_()
        yu.requires_grad_()

        def similarity(x, y):
            dims = (1, 2, 3)
            denominator = x.square().sum(dims).sqrt() * y.square().sum(dims).sqrt()
            return ((x*y).sum(dims) / (denominator + 1e-8)).mean()

        ref = (1 - (similarity(a, ya) - similarity(u, yu))).relu()
        ref = ref + F.l1_loss(ya, a) + 0.1*F.l1_loss(yu, u)
        actual = stage1_losses(a, u, ya, yu, 'author-backup')['total']
        torch.testing.assert_close(actual, ref)
        for got, want in zip(torch.autograd.grad(actual, (ya, yu)), torch.autograd.grad(ref, (ya, yu))):
            torch.testing.assert_close(got, want)

    def test_zero_and_near_zero_norm(self):
        x = torch.full((1, 3, 1, 1), 1e-5)
        for scale in (0., 0.01):
            y = (x*scale).requires_grad_()
            losses = stage1_losses(x, x, y, -y, 'author-backup')
            expected = (3e-10*scale) / (3e-10*scale + 1e-8)
            self.assertAlmostEqual(losses['sa'].item(), expected, places=8)
            losses['total'].backward()
            self.assertTrue(y.grad.isfinite().all())

    def test_cpu_factory_matches_published_initialization_and_keys(self):
        from models.networks import define_G
        with patch('models.vggloss.Vgg19_out', return_value=torch.nn.Identity()):
            torch.manual_seed(123)
            model = build_model('unused', torch.device('cpu'), 'author-factory')
        torch.manual_seed(123)
        direct = define_G(3, 3, 64, 'SAD', init_type='normal', init_gain=0.02, gpu_ids=[])
        self.assertEqual(list(direct.state_dict()), list(model.G.state_dict()))
        for key, val in direct.state_dict().items():
            self.assertTrue(torch.equal(val, model.G.state_dict()[key]), key)

    def test_original_sqrt_zero_norm_backward_and_finite_candidate(self):
        x = torch.ones(1, 3, 1, 1)
        y = torch.zeros_like(x, requires_grad=True)
        num = (x*y).sum()
        (num / (x.square().sum().sqrt() * y.square().sum().sqrt() + 1e-8)).backward()
        self.assertTrue(torch.isnan(y.grad).any())
        from stage1 import author_similarity
        y.grad = None
        author_similarity(x, y).sum().backward()
        torch.testing.assert_close(y.grad, x / 1e-8)

    def test_checkpoint_resume_preserves_protocol_and_next_update(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from test_stage1 import tiny_model
        from stage1 import load_checkpoint, make_optimizer, make_scheduler, save_checkpoint, train_step

        for protocol in ('legacy', 'author-backup'):
            with self.subTest(protocol=protocol), TemporaryDirectory() as tmp:
                src = tiny_model()
                opt = make_optimizer(src.G)
                sched = make_scheduler(opt)
                x = torch.rand(2,3,256,256)*2-1
                train_step(src,opt,x,-x,protocol)
                ck = Path(tmp)/'end.pth'
                # Historical fixtures lack the ranking field; legacy is its only valid interpretation.
                saved = {} if protocol=='legacy' else {'ranking_protocol':protocol}
                save_checkpoint(ck,src,opt,sched,1,1,saved)
                restored = tiny_model()
                restored.E.load_state_dict(src.E.state_dict())
                opt2 = make_optimizer(restored.G)
                sched2 = make_scheduler(opt2)
                wrong = 'legacy' if protocol=='author-backup' else 'author-backup'
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    load_checkpoint(ck,restored,opt2,sched2,{'ranking_protocol':wrong})
                self.assertEqual(load_checkpoint(ck,restored,opt2,sched2,{'ranking_protocol':protocol}),(1,1))
                train_step(src,opt,-x,x,protocol)
                train_step(restored,opt2,-x,x,protocol)
                for key, v in src.G.state_dict().items():
                    self.assertTrue(torch.equal(v,restored.G.state_dict()[key]))
