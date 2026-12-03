"""Prepare byte-verified Stage 1 manifests or evaluate one trusted local SAD checkpoint."""
import argparse
import json
import random
import shutil
import tempfile
from pathlib import Path

import torch

from compare_stage1 import diagnose, tile
from data.stage1_dataset import image_paths
from stage1 import build_model, seed_everything
from train_stage1 import now, provenance, sha256, write_json

WEIGHTS = {
    'vgg': 'dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44',
    'old_g': '5fc14710bd841e9055973af9b6219a6027beb0a6c7a218399e9991b0d8a8e215',
    'released_g': '0d66726fbf23257dead2328bd41afa90fcc145cdc5a41b9d4585a80315c1b63b',
}


def domain_lists(root, count, seed):
    names = [p.name for p in image_paths(root)]
    if not 2 <= count < len(names):
        raise ValueError('Need at least two probes and a nonempty training pool at {}'.format(root))
    probe = random.Random(seed).sample(names, count)
    excluded = set(probe)
    return dict(all=names, diagnostic=[n for n in names if n not in excluded], probe=probe)


def prepare_inventory(args):
    dest = args.inventory_dir.resolve()
    roots = {'air': args.air_root.resolve(), 'water': args.water_root.resolve()}
    if roots['air'] == roots['water']:
        raise ValueError('Air and underwater roots must be distinct')
    for root in roots.values():
        if dest == root or root in dest.parents:
            raise ValueError('Inventory output must be outside source data')
    weights = {}
    for name, expected in WEIGHTS.items():
        path = getattr(args, name).resolve(strict=True)
        if sha256(path) != expected:
            raise ValueError('Wrong {} digest at {}'.format(name, path))
        weights[name] = dict(path=str(path), sha256=expected)
    lists, files = {}, {}
    for index, (domain, root) in enumerate(roots.items()):
        selected = domain_lists(root, args.probes, args.seed + index)
        expected = getattr(args, 'count_' + domain)
        if len(selected['all']) != expected:
            raise ValueError('{} expects {} source files at HR/Raw leaf {}, got {}'.format(
                domain, expected, root, len(selected['all'])))
        for kind, values in selected.items():
            lists[domain + '-' + kind + '.txt'] = ''.join(n + '\n' for n in values)
        files[domain] = {n: sha256(root/n) for n in selected['all']}
    inventory = dict(roots={k:str(v) for k,v in roots.items()}, seed=args.seed, probes=args.probes,
                     weights=weights, files=files)
    if dest.exists():
        if json.loads((dest/'inventory.json').read_text(encoding='utf8')) != inventory:
            raise ValueError('Inventory inputs changed; inspect the dataset and use a fresh inventory ID')
        for name, content in lists.items():
            if (dest/name).read_bytes() != content.encode('utf8'):
                raise ValueError('Changed manifest: ' + name)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(dest.parent)) as tmp:
            stage = Path(tmp)/'inventory'
            stage.mkdir()
            for name, content in lists.items():
                (stage/name).write_bytes(content.encode('utf8'))
            write_json(stage/'inventory.json', inventory)
            stage.rename(dest)
    print('Verified {} water and {} air files; {} probes/domain; free bytes {}'.format(
          len(files['water']),len(files['air']),args.probes,shutil.disk_usage(dest).free))


def load_sad(generator, path):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    state = payload.get('G', payload)
    generator.load_state_dict(state, strict=True)
    return {k:payload[k] for k in ('epoch','global_step','kind','config') if k in payload}


def evaluate(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    try:
        if sha256(args.vgg) != WEIGHTS['vgg']:
            raise ValueError('Unexpected VGG digest')
        device = torch.device(args.device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        seed_everything(args.seed)
        model = build_model(args.vgg, device, 'constructor')
        source = load_sad(model.G, args.checkpoint)
        config = source.pop('config', {})
        air = image_paths(args.air_root, args.probe_air)
        water = image_paths(args.water_root, args.probe_water)
        if len(air) != len(water):
            raise ValueError('Probe lists must have equal lengths')
        probes = [(tile(a,False),tile(u,True)) for a,u in zip(air,water)]
        meta = provenance(args)
        meta.update(purpose='fixed Stage 1 decoder probes, inference only', checkpoint=source,
                    tf32=False, checkpoint_sha256=sha256(args.checkpoint), vgg_sha256=WEIGHTS['vgg'],
                    device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    evaluator_sha256=sha256(Path(__file__)),
                    diagnostic_sha256=sha256(Path(__file__).with_name('compare_stage1.py')),
                    probe_files={str(p):sha256(p) for p in air+water}, probes=probes)
        # Basename comparison allows the same dataset to move across operating systems.
        overlap = {}
        for name, paths in [('inair',air),('underwater',water)]:
            records = config.get('data',{}).get(name,{}).get('records')
            if records is None:
                overlap[name] = 'unknown: no training manifest in checkpoint'
            else:
                trained = {r['path'].replace(chr(92),'/').rsplit('/',1)[-1] for r in records}
                overlap[name] = [p.name for p in paths if p.name in trained]
        meta['training_filename_overlap'] = overlap
        write_json(out/'run.json',meta)
        diagnose(model,probes,device,out/'probes')
        write_json(out/'end.json',dict(end_utc=now(),status='completed',processed_pairs=len(probes),
                                      failed=0,skipped=0))
    except Exception as exc:
        write_json(out/'failure.json',dict(end_utc=now(),error=repr(exc)))
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='action',required=True)
    prep = commands.add_parser('prepare')
    ev = commands.add_parser('evaluate')
    for cmd in (prep,ev):
        for key in ('air-root','water-root','vgg'):
            cmd.add_argument('--'+key,type=Path,required=True)
        cmd.add_argument('--seed',type=int,default=20261203)
    for key in ('old-g','released-g','inventory-dir'):
        prep.add_argument('--'+key,type=Path,required=True)
    prep.add_argument('--probes',type=int,default=12)
    prep.add_argument('--count-air',type=int,default=2650)
    prep.add_argument('--count-water',type=int,default=5380)
    for key in ('checkpoint','output','probe-air','probe-water'):
        ev.add_argument('--'+key,type=Path,required=True)
    ev.add_argument('--device',default='cpu')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    if args.action == 'prepare':
        prepare_inventory(args)
    else:
        evaluate(args)
