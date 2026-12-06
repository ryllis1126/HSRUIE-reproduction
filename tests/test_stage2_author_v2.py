"""Regression contracts for the explicit author-v2 Stage 2 path."""
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from stage2_author_v2 import Stage2, build_extractors, clip_preprocess, load_generator, stage2_losses
from stage2 import sha256


class FeatureEncoder(nn.Module):
    def forward(self, x):
        return [x, F.avg_pool2d(x, 2), F.avg_pool2d(x, 4)]


class ImageDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(3, 3, 1)

    def forward(self, fs):
        return self.project(sum(F.interpolate(x, size=fs[0].shape[-2:], mode='nearest')
                                for x in fs)).tanh()


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Conv2d(3, 3, 1) for _ in range(3))

    def forward(self, fs):
        return [layer(x) for layer, x in zip(self.layers, fs)]


class FiveSlotVisual(nn.Module):
    def forward(self, x):
        sizes = (112, 56, 28, 14)
        return [F.adaptive_avg_pool2d(x, size) for size in sizes] + [x.mean((2, 3))]


class Stage2AuthorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_identity_weights_and_sum_of_means(self):
        def maps(v):
            return [torch.full((1, 3, side, side), float(v)) for side in (8, 4, 2)]

        args = [maps(3), maps(1), maps(1), maps(2), maps(0), maps(4),
                torch.ones(1, 3, 8, 8), torch.zeros(1, 3, 8, 8)]
        self.assertEqual({k: float(x) for k, x in stage2_losses(*args, protocol='paper').items()},
                         {'sep': 3., 'clip': 6., 'idt1': 9., 'idt2': 1., 'total': 28.})
        self.assertEqual(float(stage2_losses(*args, protocol='identity-ablation')['total']), 20.)
        with self.assertRaises(ValueError):
            stage2_losses(*args, protocol='backup')

    def test_three_image_objectives_reach_content_and_freeze_frozen_modules(self):
        torch.manual_seed(537)
        model = Stage2(FeatureEncoder(), ImageDecoder(), FiveSlotVisual(),
                       FeatureExtractor(), FeatureExtractor(), protocol='paper').train()
        images = torch.randn(1, 3, 16, 16).tanh()
        outputs = model.features(images, diagnostics=True)
        self.assertEqual([x.shape[-1] for x in outputs['clip_c']], [56, 28, 14])
        self.assertEqual(len(outputs['clip_c_full']), 5)
        losses = model.losses(outputs)
        for name in ('clip', 'idt1', 'idt2'):
            grads = torch.autograd.grad(losses[name], outputs['fc'], retain_graph=True)
            self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads))
        self.assertTrue(model.C.training and model.D.training)
        self.assertTrue(all(not m.training for m in (model.E, model.G, model.clip)))
        self.assertFalse(any(p.requires_grad for p in model.G.parameters()))

    def test_bilinear_preprocessing_matches_tensor_resize_and_normalization(self):
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.functional import normalize, resize

        image = torch.zeros(1, 3, 256, 256)
        image[..., ::2, ::2] = 1
        image[..., 1::2, 1::2] = -1
        expected = normalize(resize(((image + 1) / 2)[0], [224, 224],
                                    interpolation=InterpolationMode.BILINEAR, antialias=False),
                             [0.48145466, 0.4578275, 0.40821073],
                             [0.26862954, 0.26130258, 0.27577711])
        torch.testing.assert_close(clip_preprocess(image)[0], expected)

    def test_factory_initializes_d_before_c(self):
        from models.networks import define_G

        torch.manual_seed(112)
        expected_d = define_G(3, 3, 64, 'FE', init_type='normal', init_gain=0.02)
        expected_c = define_G(3, 3, 64, 'FE', init_type='normal', init_gain=0.02)
        torch.manual_seed(112)
        d, c = build_extractors('cpu')
        for actual, expected in [(d, expected_d), (c, expected_c)]:
            self.assertEqual(set(actual.state_dict()), set(expected.state_dict()))
            for name, value in actual.state_dict().items():
                torch.testing.assert_close(value, expected.state_dict()[name], rtol=0, atol=0)

    def test_full_pack_and_prefixed_raw_weights_load_strictly(self):
        from models.DenseNet import SAD

        state = SAD().state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source.pth'
            pack = dict(G=state, optimizer={}, scheduler={}, rng={}, epoch=20,
                        global_step=53800, config={'vgg_sha256': 'matching'})
            torch.save(pack, path)
            model, origin = load_generator(path, 'matching', expected_sha256=sha256(path))
            self.assertEqual((origin['epoch'], origin['global_step']), (20, 53800))
            for key, value in model.state_dict().items():
                torch.testing.assert_close(state[key], value, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                load_generator(path, 'different')
            with self.assertRaises(ValueError):
                load_generator(path, 'matching', expected_sha256='0' * 64)
            torch.save({'module.' + key: value for key, value in state.items()}, path)
            model, origin = load_generator(path, 'matching')
            self.assertIsNone(origin['epoch'])
            self.assertEqual(set(model.state_dict()), set(state))
            bad_state = dict(state)
            key = next(iter(bad_state))
            bad_state[key] = bad_state[key][:0]
            torch.save(bad_state, path)
            with self.assertRaises(RuntimeError):
                load_generator(path, 'matching')
            del bad_state[key]
            torch.save(bad_state, path)
            with self.assertRaises(RuntimeError):
                load_generator(path, 'matching')


if __name__ == '__main__':
    unittest.main()
