"""Targeted author-v2 tests. Synthetic packages are not formal R5 sources."""
import random
import tempfile
import unittest
from unittest.mock import patch
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image

from test_stage3 import E, C, G, Low, Middle, equal_state
from stage3_author_v2 import (Hierarchy, read_r5, save_epoch, restore_epoch,
                              make_optimizer, train_step, make_scheduler, FORMAT,
                              G100_SHA256, VGG_SHA256, P50_SHA256, R5_OBJECTIVE)
from stage3_eval import confusion, scores, evaluate, export, probes
from train_stage3_author_v2 import make_splits, read_splits
import train_stage3_author_v2 as cli
from stage1 import seed_everything
from stage2_paired import save_package
from stage3_author_v2 import checked_package
from data.stage3_dataset import Stage3Dataset


def tiny(variant='D'):
    return Hierarchy(E(), C(), G(), nn.Conv2d(3, 8, 1), Low(), Middle(),
                     nn.Conv2d(3, 3, 1), variant=variant)


class V2(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        seed_everything(77)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = torch.rand(2, 3, 32, 32)*2-1
        self.y = torch.randint(8, (2, 32, 32))

    def test_all_paths(self):
        for variant, active in [('A', ()), ('B', (1, 2)), ('C', (0, 1)), ('D', (0, 1, 2))]:
            m = tiny(variant)
            out = m.images(self.x)
            for i in range(3):
                self.assertEqual(out['Fe'][i] is out['Fc'][i], i not in active)
            if variant == 'A':
                self.assertTrue(torch.equal(out['Xc'], out['Xenh']))
                with self.assertRaises(ValueError):
                    make_optimizer(m)
                continue
            mid = m.HIGH2
            f = out['Fc'][1]
            expected = {'B': mid.high(f), 'C': mid.low(self.x, f), 'D': mid(self.x, f)}
            self.assertTrue(torch.equal(expected[variant], out['Fe'][1]))
            optimizer = make_optimizer(m)
            before = {n:p.clone() for n,p in m.named_parameters()}
            r = train_step(m, optimizer, self.x, self.y, 255, audit=True)
            self.assertEqual(len(r['fe_gradient_l2']), len(active))
            for n,p in m.named_parameters():
                self.assertEqual(not torch.equal(p, before[n]), p.requires_grad, n)
            self.assertTrue(all(x > 0 for x in r['fe_gradient_l2']))

    def test_r5_extract_only_and_invalid_sources(self):
        m = tiny()
        cfg = dict(profile='R5-Ref', objective=R5_OBJECTIVE, steps_per_epoch=2690,
                   probe_sha256=P50_SHA256, parent_training=dict(weights={
                    'G':dict(sha256=G100_SHA256), 'VGG':dict(sha256=VGG_SHA256)}))
        p = dict(format=FORMAT, epoch=60, global_step=161400, config=cfg,
                 model=m.state_dict(), scheduler={'last_epoch':60}, optimizer={}, rng={})
        c = C()
        read_r5(p, m.E, m.G, c)
        self.assertTrue(equal_state(c.state_dict(), m.C.state_dict()))
        for key,value in [('format','legacy'), ('epoch',0), ('global_step',1),
                          ('config',dict(cfg,profile='R4-Ref')), ('model',tiny().state_dict())]:
            with self.assertRaises(ValueError):
                read_r5(dict(p, **{key:value}), m.E, m.G, c)

    def test_resume_next_step_and_reject_drift(self):
        m = tiny()
        opt = make_optimizer(m)
        sch = make_scheduler(opt)
        cfg = dict(steps=1, variant='D', role='enhance', seed=77)
        train_step(m,opt,self.x,self.y,255)
        sch.step()
        path = self.root/'epoch_0001.pth'
        save_epoch(path,m,opt,sch,cfg,1,1)
        def advance():
            x = torch.rand_like(self.x)*2-1
            return (random.random(), np.random.rand(), train_step(m,opt,x,self.y,255))
        ref = advance()
        weights = {k:v.clone() for k,v in m.state_dict().items()}
        with self.assertRaises(ValueError):
            restore_epoch(path,m,opt,sch,dict(cfg,seed=23))
        self.assertEqual(restore_epoch(path,m,opt,sch,cfg),(1,1))
        self.assertEqual(ref,advance())
        self.assertTrue(equal_state(weights,m.state_dict()))

    def test_real_paired_writer_and_optional_offline_fd(self):
        # Serialize through the P2.10 writer, with small substitute tensors and synthetic metadata.
        m = nn.ModuleDict(dict(E=E(),G=G(),C=C(),D=C()))
        opt = torch.optim.Adam(m['C'].parameters(),lr=1e-4)
        sch = make_scheduler(opt,100,100)
        cfg = dict(profile='R5-Ref', objective=R5_OBJECTIVE, steps_per_epoch=2690,
                   probe_sha256=P50_SHA256, parent_training=dict(weights={
                       'G':dict(sha256=G100_SHA256),'VGG':dict(sha256=VGG_SHA256)}))
        c,d = C(),C()
        for epoch in (1,80,200):
            while sch.last_epoch < epoch:
                opt.step()
                sch.step()
            path = self.root/f'epoch_{epoch:04d}.pth'
            save_package(path,(m,opt,sch),cfg,epoch,epoch*2690)
            pkg,_ = checked_package(path)
            read_r5(pkg,m['E'],m['G'],c,d)
            self.assertTrue(equal_state(c.state_dict(),m['C'].state_dict()))
            self.assertTrue(equal_state(d.state_dict(),m['D'].state_dict()))
            self.assertFalse(d.training or any(p.requires_grad for p in d.parameters()))
        path.with_suffix('.pth.sha256').write_text('invalid')
        with self.assertRaises(ValueError):
            checked_package(path)

    def test_confusion_ignore_absent_and_false_positive(self):
        hist = confusion(torch.tensor([[0,0,1,1,255]]),torch.tensor([[0,1,1,2,7]]))
        self.assertEqual(hist.sum(),4)
        s = scores(hist)
        self.assertAlmostEqual(s['mIoU'],(1/2+1/3)/3)
        self.assertEqual(s['mPA'],.5)
        self.assertIsNone(s['IoU'][7])

    def test_split_guard(self):
        split = self.root/'split'
        split.mkdir()
        make_splits([str(i) for i in range(100)], ['4','5'], split, 77)
        data = read_splits(split)
        self.assertTrue({'4','5'} <= set(data['train']))
        (split/'val.txt').write_text('4\n')
        with self.assertRaises(ValueError):
            read_splits(split)

    def test_native_size_validation_export_and_probes(self):
        raw, mask = self.root/'Raw',self.root/'mask'
        raw.mkdir()
        mask.mkdir()
        for stem in ['1','2']:
            a = np.random.randint(0, 2, (257, 273, 3), dtype=np.uint8)*255
            for folder in (raw,mask):
                Image.fromarray(a).save(folder/(stem+'.bmp'))
        sample = Stage3Dataset(raw,mask,['1'],255)[0]
        bits = ((sample['Xu']+1)/2).long()
        self.assertTrue(torch.equal(bits[0]*4+bits[1]*2+bits[2],sample['target']))
        m = tiny().eval()
        files = [raw/'1.bmp',raw/'2.bmp']
        result = evaluate(m, m.T, files, mask, self.root, 'cpu', 1)
        for k in ('Raw','Xc','Xenh'):
            self.assertEqual(result[k]['valid_pixels'], 257*273*2)
        export(m, files, self.root, 'cpu')
        with Image.open(self.root/'Xenh/1.png') as img:
            self.assertEqual(img.size,(273,257))
        summary = probes(m,files,self.root,'cpu',1)
        self.assertIn('gradient_cosine',summary['Xenh'])
        self.assertTrue((self.root/'features/1.png').exists())

    def test_cli_resume_independent_evaluator_and_cross_role_guards(self):
        # Exercise the actual entry point, with tiny networks in place of server weights.
        raw, mask, split = [self.root/k for k in ('Raw','mask','split')]
        for folder in (raw,mask,split):
            folder.mkdir()
        for i in range(4):
            rgb = np.random.randint(0,2,(260,272,3),dtype=np.uint8)*255
            for folder in (raw,mask):
                Image.fromarray(rgb).save(folder/f'{i}.bmp')
        for key,rows in dict(train='0\n1',val='2',test='3').items():
            (split/(key+'.txt')).write_text(rows)
        out = self.root/'results'
        def invoke(name,run_id,*args):
            argv = [name,'--device','cpu','--raw-root',raw,'--mask-root',mask,'--splits',split,
                    '--output-root',out,'--run-id',run_id,*args]
            if name!='train-evaluator':
                for key in ('stage1-checkpoint','stage2-checkpoint','vgg-weights'):
                    argv += ['--'+key,split/'train.txt']
            cli.run(cli.parser().parse_args(list(map(str,argv))))
        with patch.object(cli,'upstream',return_value=((),None,dict(mock=True))), \
             patch.object(cli,'build',side_effect=lambda parts,variant,*a,**kw:tiny(variant)), \
             patch.object(cli,'new_task',side_effect=lambda *a:nn.Conv2d(3,8,1)):
            invoke('train','start','--end-epoch',1)
            p = out/'start/epoch_0001.pth'
            invoke('train','next','--resume',p,'--end-epoch',2)
            invoke('train','continuous','--end-epoch',2)
            def epoch2(name):
                return torch.load(out/name/'epoch_0002.pth',map_location='cpu',weights_only=False)
            a,b = epoch2('next'),epoch2('continuous')
            for key in ('modules','optimizer','scheduler','global_step'):
                self.assertTrue(equal_state(a[key],b[key]),key)
            invoke('train-evaluator','raw','--end-epoch',1)
            t = out/'raw/epoch_0001.pth'
            invoke('evaluate','compare','--checkpoint',p,'--evaluator',t)
            report = json.loads((out/'compare/segmentation.json').read_text())
            self.assertEqual(report['samples'],1)
            self.assertEqual(report['metrics']['Raw']['valid_pixels'],260*272)
            with self.assertRaises(ValueError):
                invoke('evaluate','wrong','--checkpoint',p,'--evaluator',p)
            with self.assertRaises(FileExistsError):
                invoke('train','start','--end-epoch',1)
