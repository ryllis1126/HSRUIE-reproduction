"""CPU contracts; synthetic modules are explicitly distinct from formal-weight smoke."""
import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from data.stage3_dataset import (PALETTE, Stage3Dataset, check_labels, decode_mask,
                                 label_inventory, prepare_pair, resize_pair)
from stage3 import (Stage3, config_differences, load_checkpoint, make_optimizer,
                    make_scheduler, read_sources, save_checkpoint, task_loss, train_step)
from stage1 import seed_everything, seed_worker


def equal_state(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_state(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b))
    return a == b


class E(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)
        self.register_buffer('sentinel', torch.tensor(7.0))

    def forward(self, x):
        x = self.conv(x)
        return [x, F.avg_pool2d(x, 2), F.avg_pool2d(x, 4)]


class C(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.ModuleList([nn.Conv2d(3, 3, 1) for _ in range(3)])

    def forward(self, fs):
        return [m(f) for m, f in zip(self.conv, fs)]


class G(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1)

    def forward(self, fs):
        x = sum(F.interpolate(f, size=fs[0].shape[-2:], mode='bilinear', align_corners=False) for f in fs)
        return self.conv(x).tanh()


class Low(nn.Module):
    def __init__(self, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1, stride=stride)

    def forward(self, x, f):
        return self.conv(x) + f


class Middle(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = Low(2)
        self.high = nn.Conv2d(3, 3, 1)

    def forward(self, x, f):
        return .5 * self.low(x, f) + .5 * self.high(f)


def tiny_model():
    return Stage3(E(), C(), G(), nn.Conv2d(3, 8, 1), Low(), Middle(), nn.Conv2d(3, 3, 1))


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw, self.mask = self.root/'Raw', self.root/'semantic_labels'
        self.raw.mkdir(); self.mask.mkdir()

    def pair(self, stem='1', size=(280, 270)):
        ids = (np.indices((size[1], size[0])).sum(0) % 8).astype(np.uint8)
        rgb = np.array(list(PALETTE), dtype=np.uint8)[ids]
        Image.fromarray(rgb).save(self.raw/(stem+'.bmp'))
        Image.fromarray(rgb).save(self.mask/(stem+'.bmp'))
        return rgb

    def test_eight_colors_exact_long_ids_white_is_seven(self):
        image = Image.fromarray(np.array(list(PALETTE), dtype=np.uint8)[None])
        target = decode_mask(image, 'eight.bmp')
        self.assertEqual(target.dtype, torch.long)
        self.assertEqual(target.shape, (1, 8))
        self.assertTrue(torch.equal(target, torch.arange(8)[None]))

    def test_unknown_color_reports_path_rgb_and_count_before_crop(self):
        self.pair()
        with Image.open(self.mask/'1.bmp') as im: arr = np.array(im)
        arr[0, 0] = (3, 4, 5)
        Image.fromarray(arr).save(self.mask/'1.bmp')
        with self.assertRaisesRegex(ValueError, r'1.bmp.*3, 4, 5.*1'):
            Stage3Dataset(self.raw, self.mask, ['1'], ignore_index=255)[0]

    def test_non_rgb_not_silently_converted(self):
        for mode in ('L', 'P'):
            with self.assertRaisesRegex(ValueError, 'RGB'):
                decode_mask(Image.new(mode, (10, 10)), 'wrong.bmp')

    def test_only_2261_excluded_even_when_undecodable(self):
        self.pair()
        (self.mask/'2261.bmp').write_bytes(b'not a label')
        inv = label_inventory(self.mask)
        self.assertEqual([p.stem for p in inv['paths']], ['1'])
        self.assertEqual(inv['excluded'][0]['stem'], '2261')
        self.assertTrue(check_labels(inv['paths'])['data_ready'])
        with self.assertRaisesRegex(ValueError, 'excluded'):
            Stage3Dataset(self.raw, self.mask, ['2261'], ignore_index=255)
        self.assertEqual((self.mask/'2261.bmp').read_bytes(), b'not a label')

    def test_shared_crop_tensor_range_and_source_unchanged(self):
        self.pair()
        before = (self.raw/'1.bmp').read_bytes()
        with patch('data.stage3_dataset.random.randint', side_effect=[7, 9]):
            s = Stage3Dataset(self.raw, self.mask, ['1'], ignore_index=255)[0]
        self.assertEqual(s['Xu'].shape, (3, 256, 256))
        self.assertEqual(s['Xu'].dtype, torch.float32)
        self.assertEqual(s['target'].dtype, torch.long)
        self.assertTrue(s['valid'].all())
        palette = torch.tensor(list(PALETTE), dtype=torch.float32).div(255).sub(.5).div(.5)
        self.assertTrue(torch.equal(s['Xu'].permute(1, 2, 0), palette[s['target']]))
        self.assertTrue(-1 <= s['Xu'].min() <= s['Xu'].max() <= 1)
        self.assertEqual(json.loads(s['metadata'])['crop_xy'], [7, 9])
        self.assertEqual(before, (self.raw/'1.bmp').read_bytes())

    def test_both_exact_reflections_and_padding_only_ignore(self):
        for size in ((352, 224), (224, 352)):
            arr = self.pair(size=size)
            image = Image.fromarray(arr)
            label = decode_mask(image)
            raw, target, valid, meta = prepare_pair(image, label, 255)
            self.assertEqual(raw.shape[:2], (256, 352) if size[1] == 224 else (352, 256))
            if size[1] == 224:
                self.assertTrue(np.array_equal(raw[:16], arr[16:0:-1]))
                self.assertTrue(np.array_equal(raw[-16:], arr[-2:-18:-1]))
                self.assertTrue((target[:16] == 255).all())
                self.assertTrue(np.array_equal(target[16:-16], label.numpy()))
            else:
                self.assertTrue(np.array_equal(raw[:, :16], arr[:, 16:0:-1]))
                self.assertTrue(np.array_equal(raw[:, -16:], arr[:, -2:-18:-1]))
                self.assertTrue((target[:, :16] == 255).all())
                self.assertTrue(np.array_equal(target[:, 16:-16], label.numpy()))
            self.assertTrue(np.array_equal(valid, target != 255))
            sample = Stage3Dataset(self.raw, self.mask, ['1'], ignore_index=255)[0]
            self.assertEqual(sample['target'].shape, (256, 256))
            self.assertEqual(int((~sample['valid']).sum()), 32*256)
            self.assertEqual(meta['original_size'], list(size))

    def test_valid_image_no_padding_short_unknown_and_unconfirmed_rejected(self):
        self.pair(size=(280, 270))
        with Image.open(self.raw/'1.bmp') as im:
            raw, target, valid, meta = prepare_pair(im, decode_mask(im), None)
            self.assertEqual(meta['padding'], [0, 0, 0, 0])
            self.assertTrue(valid.all())
        for size, ignore in (((352, 224), None), ((352, 223), 255), ((352, 224), 7)):
            image = Image.new('RGB', size)
            with self.assertRaises(ValueError): prepare_pair(image, decode_mask(image), ignore)

    def test_resize_helper_preserves_palette_nearest_and_alignment(self):
        image = Image.fromarray(np.array(list(PALETTE), dtype=np.uint8)[None])
        raw, mask = resize_pair(image, image, (32, 16))
        self.assertEqual(raw.size, (32, 16))
        self.assertTrue(set(mask.getdata()).issubset(PALETTE))
        self.assertTrue(torch.equal(decode_mask(mask)[0], torch.arange(8).repeat_interleave(4)))

    def test_full_labels_keep_short_and_fail_corrupt_unknown_without_filtering(self):
        self.pair(size=(352, 224))
        inv = label_inventory(self.mask)
        report = check_labels(inv['paths'])
        self.assertTrue(report['data_ready'])
        (self.mask/'bad.bmp').write_bytes(b'bad')
        Image.new('RGB', (10, 10), (1, 2, 3)).save(self.mask/'unknown.bmp')
        report = check_labels(label_inventory(self.mask)['paths'])
        self.assertFalse(report['data_ready'])
        self.assertEqual(report['count'], 3)
        self.assertEqual(len(report['errors']), 2)

    def test_duplicate_outside_or_missing_manifest_rejected(self):
        self.pair()
        for entries in ('1\n1\n', '../escape\n', 'missing\n'):
            m = self.root/'list.txt'; m.write_text(entries, encoding='utf-8')
            with self.assertRaises((OSError, ValueError)): label_inventory(self.mask, m)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def setUp(self): seed_everything(42)

    def test_ce_numeric_direction_valid_only_and_zero_direct_padding_derivative(self):
        logits = torch.zeros(1, 8, 2, 2, requires_grad=True)
        target = torch.tensor([[[7, 255], [0, 255]]])
        loss = task_loss(logits, target, 255)
        self.assertAlmostEqual(loss.item(), np.log(8), places=6)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[:, :, :, 1], torch.zeros(1, 8, 2)))
        self.assertLess(logits.grad[0, 7, 0, 0].item(), 0)
        self.assertGreater(logits.grad[0, 0, 0, 0].item(), 0)
        changed = logits.detach().clone(); changed[0, 7, 0, 0] += 1
        self.assertLess(task_loss(changed, target, 255).item(), loss.item())
        self.assertAlmostEqual(loss.item(), F.cross_entropy(logits.permute(0,2,3,1)[target!=255], target[target!=255]).item())

    def test_ce_rejects_bad_shape_dtype_ids_nonfinite_empty_valid(self):
        x = torch.zeros(1, 8, 2, 2)
        for target in (torch.zeros(1,2,2).float(), torch.zeros(1,1,2,dtype=torch.long),
                       torch.full((1,2,2),8), torch.full((1,2,2),255)):
            with self.assertRaises(ValueError): task_loss(x, target, 255)
        x[0,0,0,0] = float('nan')
        with self.assertRaises(ValueError): task_loss(x, torch.zeros(1,2,2,dtype=torch.long),255)

    def test_ce_rejects_overflow_loss_from_finite_logits(self):
        logits=torch.zeros(1,8,1,1)
        logits[0,0,0,0]=-torch.finfo(torch.float32).max
        logits[0,1,0,0]=torch.finfo(torch.float32).max
        with self.assertRaisesRegex(ValueError,'loss'):
            task_loss(logits,torch.zeros(1,1,1,dtype=torch.long),255)

    def test_full_tiny_graph_four_branches_gradients_frozen_buffers_and_update(self):
        model = tiny_model(); optimizer = make_optimizer(model)
        before = copy.deepcopy(model.state_dict())
        out = model(torch.rand(2,3,16,16)*2-1)
        self.assertEqual(out['logits'].shape, (2,8,16,16))
        out['Xenh'].retain_grad()
        for f in out['Fe']: f.retain_grad()
        loss = task_loss(out['logits'], torch.randint(0,8,(2,16,16)),255)
        loss.backward()
        for tensor in [out['Xenh']]+out['Fe']:
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all() and tensor.grad.ne(0).any())
        optimizer.step()
        for name in ('LOW','HIGH2.low','HIGH2.high','HIGH3','T'):
            module = model.get_submodule(name)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
            self.assertTrue(any(p.grad.ne(0).any() for p in module.parameters()))
            self.assertTrue(any(not torch.equal(p,before[name+'.'+key]) for key,p in module.state_dict().items()))
        for name in ('E','C','G'):
            m = getattr(model,name)
            self.assertFalse(m.training)
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in m.parameters()))
            self.assertTrue(all(torch.equal(v,before[name+'.'+k]) for k,v in m.state_dict().items()))
        model.train(); self.assertTrue(all(not getattr(model,n).training for n in ('E','C','G')))

    def test_optimizer_owns_exact_trainables_and_rejects_omission(self):
        m = tiny_model(); op = make_optimizer(m)
        expected={id(p) for n in ('LOW','HIGH2','HIGH3','T') for p in getattr(m,n).parameters()}
        actual=[id(p) for g in op.param_groups for p in g['params']]
        self.assertEqual(set(actual),expected); self.assertEqual(len(actual),len(expected))
        with self.assertRaises(ValueError):
            train_step(m, torch.optim.Adam(m.T.parameters()), torch.zeros(2,3,16,16), torch.zeros(2,16,16,dtype=torch.long),255)

    def test_detached_generator_rejected_by_missing_enhancement_gradients(self):
        m = tiny_model(); original=m.G.forward
        with patch.object(m.G,'forward',side_effect=lambda fs:original(fs).detach()):
            with self.assertRaisesRegex(RuntimeError,'gradient'):
                train_step(m,make_optimizer(m),torch.zeros(2,3,16,16),torch.zeros(2,16,16,dtype=torch.long),255)

    def test_missing_middle_low_or_high_branch_is_independently_rejected(self):
        for keep in ('low','high'):
            m=tiny_model()
            def incomplete(x,f):
                return m.HIGH2.low(x,f) if keep=='low' else m.HIGH2.high(f)
            with patch.object(m.HIGH2,'forward',side_effect=incomplete):
                with self.assertRaisesRegex(RuntimeError,'HIGH2.*gradient'):
                    train_step(m,make_optimizer(m),torch.zeros(2,3,16,16),torch.zeros(2,16,16,dtype=torch.long),255)

    def test_checkpoint_restores_actual_next_step_optimizer_scheduler_rng_and_output(self):
        m=tiny_model(); clone=copy.deepcopy(m); op=make_optimizer(m); sch=make_scheduler(op)
        x=torch.rand(2,3,16,16)*2-1; y=torch.randint(0,8,(2,16,16))
        train_step(m,op,x,y,255); sch.step()
        config={'mode':'train','ignore_index':255,'source':'synthetic'}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'epoch.pth'; save_checkpoint(p,m,op,sch,1,1,config)
            with torch.no_grad(): reference=m(x)['logits'].clone()
            expected_rand=(random.random(),np.random.rand(),torch.rand(3))
            expected=train_step(m,op,x,y,255); sch.step()
            op2=make_optimizer(clone); sc2=make_scheduler(op2)
            self.assertEqual(load_checkpoint(p,clone,op2,sc2,config),(1,1))
            with torch.no_grad(): self.assertTrue(torch.equal(reference,clone(x)['logits']))
            actual_rand=(random.random(),np.random.rand(),torch.rand(3))
            self.assertTrue(equal_state(expected_rand,actual_rand))
            actual=train_step(clone,op2,x,y,255); sc2.step()
            self.assertEqual(actual,expected)
            self.assertTrue(equal_state(m.state_dict(),clone.state_dict()))
            self.assertTrue(equal_state(op.state_dict(),op2.state_dict()))
            self.assertTrue(equal_state(sch.state_dict(),sc2.state_dict()))
            with self.assertRaises(FileExistsError): save_checkpoint(p,m,op,sch,1,1,config)
            with self.assertRaises(ValueError): load_checkpoint(p,clone,op2,sc2,dict(config,ignore_index=8))

    def test_smoke_checkpoint_not_train_resume_and_missing_key_rejected(self):
        m=tiny_model(); op=make_optimizer(m); sch=make_scheduler(op)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'smoke.pth'; save_checkpoint(p,m,op,sch,0,1,{'mode':'smoke'})
            with self.assertRaises(ValueError): load_checkpoint(p,m,op,sch,{'mode':'smoke'})
            payload=torch.load(p,weights_only=False); payload['LOW'].pop(next(iter(payload['LOW'])))
            q=Path(tmp)/'bad.pth'; torch.save(payload,q)
            with self.assertRaises(RuntimeError): load_checkpoint(q,m,op,sch,{'mode':'smoke'},mode='smoke')

    def test_next_epoch_shuffle_crop_update_equivalent_with_zero_and_one_worker(self):
        for workers in (0,1):
            with self.subTest(workers=workers), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); raw=root/'Raw'; mask=root/'semantic_labels'; raw.mkdir(); mask.mkdir()
                ids=(np.indices((270,280)).sum(0)%8).astype(np.uint8)
                rgb=np.array(list(PALETTE),dtype=np.uint8)[ids]
                for i in range(3):
                    Image.fromarray(np.roll(rgb,i*3,axis=1)).save(raw/('{}.bmp'.format(i)))
                    Image.fromarray(np.roll(rgb,i*3,axis=1)).save(mask/('{}.bmp'.format(i)))
                def loader():
                    return torch.utils.data.DataLoader(Stage3Dataset(raw,mask,['0','1','2'],255),
                        batch_size=2,shuffle=True,num_workers=workers,worker_init_fn=seed_worker,drop_last=False)
                m=tiny_model(); clone=copy.deepcopy(m); op=make_optimizer(m); sch=make_scheduler(op)
                ld=loader()
                for b in ld: train_step(m,op,b['Xu'],b['target'],255)
                sch.step(); cfg={'mode':'train','workers':workers}; p=root/'epoch.pth'
                save_checkpoint(p,m,op,sch,1,2,cfg)
                expected=[]
                for b in ld:
                    expected.append((b['Xu_path'],b['metadata'],b['Xu'].clone(),b['target'].clone(),
                                     train_step(m,op,b['Xu'],b['target'],255)))
                sch.step(); ld2=loader(); op2=make_optimizer(clone); sc2=make_scheduler(op2)
                load_checkpoint(p,clone,op2,sc2,cfg)
                actual=[]
                for b in ld2:
                    actual.append((b['Xu_path'],b['metadata'],b['Xu'].clone(),b['target'].clone(),
                                   train_step(clone,op2,b['Xu'],b['target'],255)))
                sc2.step()
                self.assertEqual(len(expected),2)
                self.assertTrue(equal_state(expected,actual))
                self.assertTrue(equal_state(m.state_dict(),clone.state_dict()))
                self.assertTrue(equal_state(op.state_dict(),op2.state_dict()))
                self.assertTrue(equal_state(sch.state_dict(),sc2.state_dict()))

    def test_lr_last_epoch_has_update_and_completed_100_zero(self):
        p=nn.Parameter(torch.ones(())); op=torch.optim.Adam([p],lr=1e-4); sch=make_scheduler(op)
        used=[]
        for epoch in range(100):
            used.append(op.param_groups[0]['lr']); op.zero_grad(); p.sum().backward()
            previous=p.item(); op.step(); self.assertNotEqual(p.item(),previous); sch.step()
        self.assertEqual(used[:51],[1e-4]*51)
        self.assertAlmostEqual(used[51],9.8e-5); self.assertAlmostEqual(used[-1],2e-6)
        self.assertEqual(op.param_groups[0]['lr'],0)

    def test_config_normalization_only_representation_changes(self):
        self.assertEqual(config_differences({'p':Path('a'),'v':(1,2)},{'v':[1,2],'p':'a'}),[])
        for changed in ({'p':'b','v':[1,2]}, {'p':'a','v':[1,3]}, {'p':'a','v':['1',2]}, {'p':'a','v':[True,2]}):
            self.assertTrue(config_differences({'p':'a','v':[1,2]},changed))

    def test_torch_version_string_subclass_json_roundtrip_is_representation_only(self):
        value={'software':{'torch':torch.__version__}}
        self.assertEqual(config_differences(value,json.loads(json.dumps(value))),[])

    def test_formal_source_rejects_fake_package_hash_and_config_drift(self):
        from stage2 import sha256
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); v=root/'vgg'; v.write_bytes(b'vgg')
            g=root/'g.pth'; c=root/'c.pth'; cfg=root/'effective.json'
            torch.save({'G':{'x':torch.tensor(1.)},'config':{'mode':'train','fixed_epochs':50,'decay_epochs':50,'vgg_sha256':sha256(v)},'epoch':100,'global_step':269000,'optimizer':{},'scheduler':{},'rng':{}},g)
            conf={'mode':'train','fixed_epochs':100,'decay_epochs':100,'diagnostic_stage1':False,'weights':{'G':{'sha256':sha256(g)},'VGG':{'sha256':sha256(v)}}}
            torch.save({'stage':'stage2','code_version':'stage2-fe18-rn50-spatial234-bicubic-aa-fp32-v1','mode':'train','C':{'x':torch.tensor(1.)},'completed_epoch':200,'global_step':538000,'effective_config':conf},c)
            cfg.write_text(json.dumps({'training':conf}),encoding='utf-8')
            result=read_sources(v,g,c,cfg,sha256(c))
            self.assertTrue(result['metadata']['effective_config_match'])
            conf['fixed_epochs']=99; cfg.write_text(json.dumps({'training':conf}),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'effective_config'): read_sources(v,g,c,cfg,sha256(c))
            with self.assertRaisesRegex(ValueError,'SHA'): read_sources(v,g,c,cfg,'0'*64)

    def test_builder_strict_g_c_and_vgg16_loaded_last_never_vgg19(self):
        from stage3 import build_model
        class Task(nn.Module):
            def __init__(self):
                super().__init__()
                self.vgg=nn.Module(); self.vgg.features=nn.Sequential(nn.Conv2d(3,5,3),nn.ReLU())
                self.final=nn.Conv2d(5,8,1)
        content,generator=C(),G()
        source={'C':copy.deepcopy(content.state_dict()),'G':copy.deepcopy(generator.state_dict()),'metadata':{'synthetic':True}}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'vgg16.pth'
            state={'features.0.weight':torch.full((5,3,3,3),.37),'features.0.bias':torch.full((5,),.42)}
            torch.save(state,p)
            with patch('stage3.read_sources',return_value=source), patch('models.DenseNet.FE',side_effect=C), \
                    patch('models.DenseNet.SAD',side_effect=G), patch('models.vggloss.Vgg19_out',return_value=E()) as e, \
                    patch('unet_test.nets.unet.Unet',side_effect=lambda **kw:Task()):
                model,meta=build_model('explicit-vgg19','g','c','config',torch.device('cpu'),vgg16_weights=p)
                self.assertTrue(equal_state(content.state_dict(),model.C.state_dict()))
                self.assertTrue(equal_state(generator.state_dict(),model.G.state_dict()))
                self.assertTrue(torch.equal(model.T.vgg.features[0].weight,state['features.0.weight']))
                self.assertTrue(torch.equal(model.T.vgg.features[0].bias,state['features.0.bias']))
                e.assert_called_once_with(weight_path='explicit-vgg19',device='cpu')
            state['features.2.weight']=torch.zeros(5,5,3,3)  # extra VGG19-style feature layer
            torch.save(state,p)
            with patch('stage3.read_sources',return_value=source), patch('models.DenseNet.FE',side_effect=C), \
                    patch('models.DenseNet.SAD',side_effect=G), patch('unet_test.nets.unet.Unet',side_effect=lambda **kw:Task()):
                with self.assertRaises(RuntimeError):
                    build_model('vgg19','g','c','config',torch.device('cpu'),vgg16_weights=p)


if __name__ == '__main__': unittest.main()
