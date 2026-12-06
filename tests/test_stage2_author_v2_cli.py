import random
import tempfile
import unittest
from pathlib import Path

import torch
import numpy as np
from torch import nn

from stage1 import make_scheduler
from train_stage2_author_v2 import parser, read_epoch, save_epoch, restore_epoch
from train_stage2 import equal_state


class AuthorV2DeliveryTests(unittest.TestCase):
    def test_requires_explicit_protocol_and_input_hash(self):
        args = parser().parse_args([
            '--mode', 'train', '--protocol', 'paper', '--underwater-root', 'data',
            '--underwater-manifest', 'train.txt', '--output-root', 'runs',
            '--run-id', 'test', '--vgg-weights', 'vgg', '--clip-weights', 'clip',
            '--stage1-checkpoint', 'g', '--g-sha256', 'a' * 64,
        ])
        self.assertEqual(args.protocol, 'paper')
        self.assertEqual((args.fixed_epochs, args.decay_epochs, args.batch_size), (100, 100, 2))

    def test_checkpoint_restores_model_adam_scheduler_rng_and_rejects_changed_config(self):
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        scheduler = make_scheduler(optimizer, 100, 100)
        model(torch.ones(1, 4)).sum().backward()
        optimizer.step()
        scheduler.step()
        config = {'steps_per_epoch': 2, 'protocol': 'paper'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'epoch_0001.pth'
            save_epoch(path, model, optimizer, scheduler, 1, 2, config)
            expected_torch = torch.rand(4)
            expected_python = random.random()
            expected_numpy = np.random.random()
            original = {k: v.clone() for k, v in model.state_dict().items()}
            adam = read_epoch(path)['optimizer']
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            optimizer.state.clear()
            scheduler.last_epoch = 999
            with self.assertRaises(ValueError):
                restore_epoch(path, model, optimizer, scheduler, dict(config, protocol='identity-ablation'))
            self.assertEqual(restore_epoch(path, model, optimizer, scheduler, config), (1, 2))
            self.assertEqual(scheduler.last_epoch, 1)
            self.assertTrue(equal_state(adam, optimizer.state_dict()))
            self.assertTrue(torch.equal(expected_torch, torch.rand(4)))
            self.assertEqual(expected_python, random.random())
            self.assertEqual(expected_numpy, np.random.random())
            self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in original.items()))
            with self.assertRaises(FileExistsError):
                save_epoch(path, model, optimizer, scheduler, 1, 2, config)
            with path.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                read_epoch(path)
