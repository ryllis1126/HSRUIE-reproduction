"""Independent CLI gates and recovery; synthetic smoke fixture is never a formal source."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

import train_stage3 as cli
from data.stage3_dataset import PALETTE, Stage3Dataset
from stage3 import Stage3, make_optimizer, make_scheduler


class ContractE(nn.Module):
    def __init__(self):
        super().__init__(); self.scale=nn.Parameter(torch.tensor(.7))

    def forward(self,x):
        x=x.mean(1,keepdim=True)*self.scale
        return [F.avg_pool2d(x,2**i).expand(-1,c,-1,-1) for i,c in enumerate((64,128,256))]


class ContractC(nn.Module):
    def __init__(self):
        super().__init__(); self.scale=nn.ParameterList([nn.Parameter(torch.tensor(.4)) for _ in range(3)])

    def forward(self,fs): return [f*s for f,s in zip(fs,self.scale)]


class ContractG(nn.Module):
    def __init__(self):
        super().__init__(); self.scale=nn.Parameter(torch.tensor(.4))

    def forward(self,fs):
        x=sum(F.interpolate(f.mean(1,keepdim=True),size=fs[0].shape[-2:],mode='nearest') for f in fs)
        return (x*self.scale).tanh().expand(-1,3,-1,-1)


class ContractLow(nn.Module):
    def __init__(self): super().__init__(); self.scale=nn.Parameter(torch.tensor(.3))
    def forward(self,x,f): return f*self.scale+x.mean(1,keepdim=True)[:,:,::(x.shape[-1]//f.shape[-1]),::(x.shape[-1]//f.shape[-1])]*.1


class Scale(nn.Module):
    def __init__(self): super().__init__(); self.scale=nn.Parameter(torch.tensor(.6))
    def forward(self,f): return f*self.scale


class ContractMiddle(nn.Module):
    def __init__(self): super().__init__(); self.low=ContractLow(); self.high=Scale()
    def forward(self,x,f): return .5*self.low(x,f)+.5*self.high(f)


def contract_model():
    return Stage3(ContractE(),ContractC(),ContractG(),nn.Conv2d(3,8,1),ContractLow(),ContractMiddle(),Scale())


class CliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.raw=self.root/'Raw'; self.mask=self.root/'semantic_labels'
        self.raw.mkdir(); self.mask.mkdir()
        for stem,size in [('1',(352,224)),('2',(224,352)),('3',(280,270))]:
            ids=(np.indices((size[1],size[0])).sum(0)%8).astype(np.uint8)
            rgb=np.array(list(PALETTE),dtype=np.uint8)[ids]
            Image.fromarray(rgb).save(self.raw/(stem+'.bmp')); Image.fromarray(rgb).save(self.mask/(stem+'.bmp'))
        (self.mask/'2261.bmp').write_bytes(b'bad excluded photograph')
        self.manifest=self.root/'smoke.txt'; self.manifest.write_text('1\n2\n',encoding='utf-8')

    def args(self,mode,run_id='new'):
        return cli.parser().parse_args(['--mode',mode,'--raw-root',str(self.raw),'--mask-root',str(self.mask),
            '--manifest',str(self.manifest),'--expected-label-count','3','--output-root',str(self.root/'out'),'--run-id',run_id])

    def model_paths(self,args):
        for key in ('vgg_weights','stage1_checkpoint','stage2_checkpoint','stage2_config'):
            path=self.root/key; path.write_bytes(b'placeholder'); setattr(args,key,path)

    def report(self,run='new',name='data_check.json'):
        return json.loads((self.root/'out'/run/name).read_text(encoding='utf-8'))

    def test_data_check_full_remaining_labels_no_raw_pair_audit_or_model(self):
        (self.raw/'1.bmp').unlink()  # gate is color-only; actual selected data must check Raw later
        with patch.object(cli,'build_model',side_effect=AssertionError('no model')):
            cli.run(self.args('data-check'))
        r=self.report(); self.assertTrue(r['data_ready']); self.assertEqual(r['count'],3)
        self.assertEqual(len(r['excluded']),1)

    def test_data_check_and_train_bad_unlisted_label_cannot_be_hidden(self):
        (self.mask/'3.bmp').write_bytes(b'corrupt')
        for mode in ('data-check','train'):
            args=self.args(mode,mode); self.model_paths(args)
            args.train_manifest=self.manifest; args.val_manifest=self.root/'val.txt'
            args.val_manifest.write_text('3\n',encoding='utf-8'); args.split_protocol='synthetic user split'
            args.expected_label_count=5379
            with patch.object(cli,'build_model',side_effect=AssertionError('gate first')):
                with self.assertRaisesRegex(ValueError,'data-check'): cli.run(args)

    def test_smoke_legal_manifest_can_ignore_unselected_corrupt_label_but_not_members(self):
        args=self.args('smoke'); self.model_paths(args); (self.mask/'3.bmp').write_bytes(b'bad')
        with patch.object(cli,'build_model',side_effect=RuntimeError('reached real loader')):
            with self.assertRaisesRegex(RuntimeError,'reached real loader'): cli.run(args)
        self.assertTrue(self.report()['data_ready']); self.assertEqual(self.report()['count'],2)
        args=self.args('smoke','bad-member'); self.model_paths(args); (self.mask/'2.bmp').write_bytes(b'bad')
        with patch.object(cli,'build_model',side_effect=AssertionError('gate first')):
            with self.assertRaisesRegex(ValueError,'data-check'): cli.run(args)

    def test_smoke_requires_two_explicit_unique_members_and_real_sources(self):
        for text in ('1\n','1\n1\n','2261\n1\n'):
            self.manifest.write_text(text,encoding='utf-8'); args=self.args('smoke',str(len(text)))
            self.model_paths(args)
            with self.assertRaises(ValueError): cli.run(args)
        args=self.args('smoke','no-manifest'); args.manifest=None; self.model_paths(args)
        with self.assertRaises(ValueError): cli.run(args)
        with self.assertRaises(ValueError): cli.run(self.args('smoke','no-sources'))

    def test_selected_missing_raw_or_native_dimension_mismatch_fails_before_loader(self):
        for name in ('missing','mismatch'):
            if name=='missing': (self.raw/'2.bmp').unlink()
            else: Image.new('RGB',(256,256)).save(self.raw/'2.bmp')
            args=self.args('smoke',name); self.model_paths(args)
            with patch.object(cli,'build_model',side_effect=AssertionError('no model')):
                with self.assertRaisesRegex(ValueError,'selected'): cli.run(args)

    def test_existing_output_not_overwritten_and_train_split_required(self):
        args=self.args('data-check'); cli.run(args)
        before=(self.root/'out'/'new'/'data_check.json').read_bytes()
        with self.assertRaises(FileExistsError): cli.run(args)
        self.assertEqual(before,(self.root/'out'/'new'/'data_check.json').read_bytes())
        args=self.args('train','train'); self.model_paths(args)
        with self.assertRaisesRegex(ValueError,'split'): cli.run(args)

    def test_synthetic_smoke_checks_all_branches_frozen_and_full_recovery(self):
        model=contract_model(); optimizer=make_optimizer(model); scheduler=make_scheduler(optimizer)
        dataset=Stage3Dataset(self.raw,self.mask,['1','2'],ignore_index=255)
        loader=torch.utils.data.DataLoader(dataset,batch_size=2)
        out=self.root/'smoke-results'; out.mkdir()
        result=cli.smoke(model,optimizer,scheduler,loader,torch.device('cpu'),out,{'mode':'smoke','fixture':'synthetic','ignore_index':255})
        self.assertTrue(result['checkpoint_recovery'])
        self.assertTrue(result['rng_recovery'])
        self.assertEqual(set(result['gradients']),{'LOW','HIGH2.low','HIGH2.high','HIGH3','T'})
        self.assertTrue(all(v>0 for v in result['changed_parameters'].values()))
        self.assertEqual(result['shapes']['logits'],[2,8,256,256])


if __name__=='__main__': unittest.main()
