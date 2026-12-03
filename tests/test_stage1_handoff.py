import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from test_stage1 import tiny_model
from train_stage1 import parser, run
from stage1_delivery import domain_lists, load_sad, prepare_inventory


class DeliveryTests(unittest.TestCase):
    def test_lists_are_reusable_and_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(6):
                Image.new('RGB', (256, 256), (i, 0, 0)).save(root / ('%s.png' % i))
            first = domain_lists(root, 2, 12)
            self.assertEqual(first, domain_lists(root, 2, 12))
            self.assertFalse(set(first['diagnostic']) & set(first['probe']))
            self.assertEqual(set(first['all']), set(first['probe'] + first['diagnostic']))

    def test_load_raw_epoch_diagnostic_and_reject_bad_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = tiny_model()
            ck = Path(tmp)/'g.pt'
            for payload in (m.G.state_dict(), {'G':m.G.state_dict(), 'epoch':1},
                            {'G':m.G.state_dict(), 'kind':'diagnostic'}):
                torch.save(payload, ck)
                load_sad(m.G, ck)
            torch.save({'bad':torch.zeros(1)}, ck)
            with self.assertRaises(RuntimeError):
                load_sad(m.G, ck)

    def test_pause_diagnostic_rejection_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('air','water'):
                (root/name).mkdir()
                for i in range(2):
                    Image.new('RGB',(256,256),(40+i,70,10)).save(root/name/('%s.png'%i))
            manifest = root/'images.txt'
            manifest.write_text('0.png\n1.png\n')
            base = ['--mode','train','--underwater-root',str(root/'water'),
                    '--inair-root',str(root/'air'),'--underwater-manifest',str(manifest),
                    '--inair-manifest',str(manifest),'--vgg-weights',str(manifest),
                    '--g-init','constructor','--ranking-protocol','author-backup',
                    '--fixed-epochs','1','--decay-epochs','1','--output-root',str(root),
                    '--save-early']
            with patch('train_stage1.build_model', side_effect=lambda *args: tiny_model()):
                run(parser().parse_args(base+['--run-id','one','--stop-after-epoch','1']))
                self.assertTrue((root/'one/epoch_0001.pth.sha256').is_file())
                self.assertFalse((root/'one/epoch_0002.pth').exists())
                self.assertTrue((root/'one/step_000000.pth').exists())
                with self.assertRaisesRegex(ValueError,'epoch'):
                    run(parser().parse_args(base+['--run-id','bad','--resume',str(root/'one/step_000001.pth')]))
                run(parser().parse_args(base+['--run-id','two','--resume',str(root/'one/epoch_0001.pth')]))
                self.assertTrue((root/'two/epoch_0002.pth').exists())

    def test_inventory_reuse_detects_changed_bytes_manifests_and_weights(self):
        from argparse import Namespace
        from train_stage1 import sha256
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('air','water'):
                (root/name).mkdir()
                for i in range(4):
                    Image.new('RGB',(256,256),(i+20,40,60)).save(root/name/('%d.png'%i))
            weight = root/'weight'
            weight.write_bytes(b'unit fixture')
            args = Namespace(inventory_dir=root/'inv', air_root=root/'air',water_root=root/'water',
                             old_g=weight,released_g=weight,vgg=weight,count_air=4,count_water=4,
                             probes=2,seed=20)
            with patch('stage1_delivery.WEIGHTS',{k:sha256(weight) for k in ('old_g','released_g','vgg')}):
                prepare_inventory(args)
                prepare_inventory(args)
                manifest = root/'inv/air-all.txt'
                original = manifest.read_bytes()
                manifest.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'manifest'):
                    prepare_inventory(args)
                manifest.write_bytes(original)
                (root/'water/0.png').write_bytes(b'same filename, changed data')
                with self.assertRaisesRegex(ValueError,'inputs changed'):
                    prepare_inventory(args)
                weight.write_bytes(b'wrong')
                with self.assertRaisesRegex(ValueError,'digest'):
                    prepare_inventory(args)
