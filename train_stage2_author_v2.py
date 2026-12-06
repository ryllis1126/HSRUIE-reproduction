"""Explicit author-v2 Stage 2 CLI; train_stage2.py remains the legacy entry point."""
import argparse
import json
import math
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.stage1_dataset import UVTD_REFLECT_POLICY, check_images, image_paths
from data.stage2_dataset import Stage2Dataset
from stage1 import make_scheduler, restore_rng, rng_state, seed_everything, seed_worker
from stage2 import CLIP_RN50_SHA256, make_optimizer, train_step
from train_stage1 import checkpoint_digest, now, provenance, sha256, write_json
from train_stage2 import state_fingerprint


PROFILES = ('paper', 'identity-ablation')
VGG_SHA256 = 'dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44'
FORMAT = 'stage2-author-v2/full-epoch-v1'
SOURCE_FILES = (
    'train_stage2_author_v2.py', 'stage2_author_v2.py', 'stage2_author_v2_diagnostics.py',
    'stage2.py', 'stage1.py', 'train_stage1.py', 'train_stage2.py', 'compare_stage1.py',
    'data/stage1_dataset.py', 'data/stage2_dataset.py', 'models/networks.py',
    'models/DenseNet.py', 'models/vggloss.py', 'models/NEDB_IN.py', 'models/FEM.py',
    'CLIP/clip/model.py',
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True, choices=('preflight', 'smoke', 'short', 'train', 'evaluate'))
    p.add_argument('--protocol', required=True, choices=PROFILES)
    for key in ('underwater-root', 'underwater-manifest', 'output-root', 'vgg-weights',
                'clip-weights', 'stage1-checkpoint'):
        p.add_argument('--' + key, required=True, type=Path)
    for key in ('probe-manifest', 'inventory', 'resume', 'checkpoint'):
        p.add_argument('--' + key, type=Path)
    p.add_argument('--run-id', required=True)
    p.add_argument('--g-sha256', required=True)
    p.add_argument('--expected-full-count', type=int, default=5380)
    p.add_argument('--device', default='cpu')
    p.add_argument('--cpu-threads', type=int, default=4)
    p.add_argument('--batch-size', type=int, choices=(2,), default=2)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--fixed-epochs', type=int, default=100)
    p.add_argument('--decay-epochs', type=int, default=100)
    p.add_argument('--seed', type=int, default=20261206)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--stop-after-epoch', type=int)
    return p


def save_epoch(path, model, optimizer, scheduler, epoch, step, config):
    if epoch < 1 or step != epoch * config['steps_per_epoch'] or scheduler.last_epoch != epoch:
        raise ValueError('Checkpoint must represent a completed epoch after scheduler.step()')
    with path.open('xb') as stream:
        torch.save(dict(format=FORMAT, epoch=epoch, global_step=step,
                        config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), rng=rng_state()), stream)
    return checkpoint_digest(path)


def read_epoch(path):
    sidecar = path.with_suffix('.pth.sha256').read_text(encoding='ascii').split()
    if sidecar != [sha256(path), path.name]:
        raise ValueError('Stage 2 checkpoint SHA-256 sidecar mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('format') != FORMAT:
        raise ValueError('Expected a completed author-v2 Stage 2 epoch package')
    epoch, step = payload['epoch'], payload['global_step']
    if (type(epoch) is not int or not 1 <= epoch <= 200 or not payload['config']['steps_per_epoch'] or
            step != epoch * payload['config']['steps_per_epoch'] or payload['scheduler']['last_epoch'] != epoch):
        raise ValueError('Stage 2 epoch/step/scheduler contract failed')
    return payload


def restore_epoch(path, model, optimizer, scheduler, config):
    payload = read_epoch(path)
    if payload['config'] != config:
        raise ValueError('Stage 2 resume config/data/code/weights mismatch')
    model.load_state_dict(payload['model'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    scheduler.load_state_dict(payload['scheduler'])
    restore_rng(payload['rng'])
    return payload['epoch'], payload['global_step']


def validate_args(args):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', args.run_id):
        raise ValueError('run-id must be one new directory name')
    if not re.fullmatch(r'[a-fA-F0-9]{64}', args.g_sha256):
        raise ValueError('Expected an explicit G SHA-256')
    if min(args.cpu_threads, args.expected_full_count, args.steps) < 1 or min(args.num_workers, args.seed) < 0:
        raise ValueError('Invalid threads, workers, seed, count or steps')
    if (args.lr, args.fixed_epochs, args.decay_epochs) != (1e-4, 100, 100):
        raise ValueError('author-v2 uses lr=1e-4 and 100+100 from the start')
    if args.mode != 'train' and (args.resume or args.stop_after_epoch is not None):
        raise ValueError('Resume and epoch pause apply only to formal train')
    if (args.mode == 'evaluate') != bool(args.checkpoint):
        raise ValueError('--checkpoint is required only for independent evaluation')
    if args.mode in ('smoke', 'short', 'evaluate') and args.probe_manifest is None:
        raise ValueError('Fixed probe manifest required')
    if args.mode != 'preflight' and args.inventory is None:
        raise ValueError('Use the verified preflight inventory')
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= 200:
        raise ValueError('stop-after-epoch must be an absolute epoch in [1,200]')


def file_stat(path):
    info = path.stat()
    return {'size': info.st_size, 'mtime_ns': info.st_mtime_ns}


def inventory_for(args, directory, selected):
    root = args.underwater_root.resolve()
    if args.mode == 'preflight':
        report = check_images(selected, allow_uvtd_reflect=True)
        write_json(directory / 'data_check.json', report)
        if report['errors'] or report['too_small']:
            raise ValueError('Data check failed; see data_check.json')
        paths = {str(p.relative_to(root)): dict(file_stat(p), sha256=sha256(p)) for p in selected}
        path = directory / 'inventory.json'
        write_json(path, dict(root=str(root), policy=UVTD_REFLECT_POLICY, files=paths))
        return path
    return args.inventory.resolve(strict=True)


def data_entries(root, paths, inventory):
    rows = []
    for p in paths:
        name = str(p.relative_to(root))
        record = inventory['files'].get(name)
        if record is None or any(record[k] != v for k, v in file_stat(p).items()):
            raise ValueError('Unverified or changed image: ' + str(p))
        rows.append(dict(path=name, sha256=record['sha256']))
    return rows


def probe_overlap(probes, train):
    digests = {row['sha256'] for row in train}
    return [row for row in probes if row['sha256'] in digests]


def run(args):
    from stage2_author_v2 import build_model, load_generator, CLIP_LAYERS, CLIP_PREPROCESS
    from stage2_author_v2_diagnostics import (
        evaluate_probes, frozen_fingerprints, verify_frozen, gradient_audit, training_snapshot, update_report,
    )

    validate_args(args)
    root = args.underwater_root.resolve(strict=True)
    directory = args.output_root.resolve() / args.run_id
    if directory == root or root in directory.parents:
        raise ValueError('Output directory must be outside the dataset')
    directory.mkdir(parents=True, exist_ok=False)
    step = processed = 0
    try:
        repo = Path(__file__).resolve().parent
        hashes = {name: sha256(repo / name) for name in SOURCE_FILES}
        record = provenance(args)
        record.update(purpose='Stage 2 author-v2 III.C; ' + args.mode, source_sha256=hashes,
                      source_snapshot={name: (repo / name).read_text(encoding='utf-8') for name in SOURCE_FILES},
                      forward='E(Xu)->C,D; G(Fc)->E(Xc)->G(Fidt); RN50 layer1/2/3',
                      resume_sha256=sha256(args.resume) if args.resume else None)
        write_json(directory / 'run.json', record)
        selected = image_paths(root, args.underwater_manifest)
        probes = image_paths(root, args.probe_manifest) if args.probe_manifest else []
        if args.mode in ('short', 'smoke') and set(selected) & set(probes):
            raise ValueError('Short/smoke training and probe manifests must be disjoint')
        weights = {}
        for name, source, expected in (
            ('VGG', args.vgg_weights, VGG_SHA256), ('CLIP', args.clip_weights, CLIP_RN50_SHA256),
            ('G', args.stage1_checkpoint, args.g_sha256.lower()),
        ):
            path = source.resolve(strict=True)
            digest = sha256(path)
            if digest != expected:
                raise ValueError(name + ' input weight SHA-256 mismatch')
            weights[name] = dict(path=str(path), sha256=digest)
        inventory_path = inventory_for(args, directory, selected)
        inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
        if inventory['root'] != str(root) or inventory['policy'] != UVTD_REFLECT_POLICY:
            raise ValueError('Inventory root or crop policy mismatch')
        data = data_entries(root, selected, inventory)
        fixed_probes = data_entries(root, probes, inventory)
        if args.mode in ('short', 'smoke') and probe_overlap(fixed_probes, data):
            raise ValueError('Short/smoke data and probes share identical source bytes')
        if args.mode == 'train' and (len(data) != args.expected_full_count or
                                     set(selected) != set(image_paths(root))):
            raise ValueError('Formal train manifest must include the whole Raw domain')
        if args.mode == 'preflight':
            _, source = load_generator(weights['G']['path'], VGG_SHA256, expected_sha256=weights['G']['sha256'])
            write_json(directory / 'effective_config.json', dict(weights=weights, g_source=source,
                       inventory_sha256=sha256(inventory_path), protocol=args.protocol))
            return finish(directory, 'preflight passed', 0, len(data))
        device = torch.device(args.device)
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('Select CPU or one CUDA device')
        torch.set_num_threads(args.cpu_threads)
        seed_everything(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        stage2_model = build_model(weights['VGG']['path'], weights['CLIP']['path'], weights['G']['path'],
                                  device, args.protocol, expected_g_sha256=weights['G']['sha256'])
        frozen = frozen_fingerprints(stage2_model)
        optimizer = make_optimizer(stage2_model, args.lr)
        scheduler = make_scheduler(optimizer, args.fixed_epochs, args.decay_epochs)
        config = dict(protocol=args.protocol,
                      loss_weights=[1, 1, 2, 1] if args.protocol == PROFILES[0] else [1, 1, 1, 2],
                      weights=weights,
                      g_source=stage2_model.g_source, inventory_sha256=sha256(inventory_path),
                      root=str(root), data=data, steps_per_epoch=math.ceil(len(data) / args.batch_size),
                      initial_cd={k: state_fingerprint(getattr(stage2_model, k)) for k in ('D', 'C')},
                      seed=args.seed, batch_size=args.batch_size, num_workers=args.num_workers,
                      fixed_epochs=args.fixed_epochs, decay_epochs=args.decay_epochs, lr=args.lr,
                      adam=optimizer.defaults, code_sha256=hashes, git=record['git_head']['output'].strip(),
                      device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
                      versions=record['versions'], cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                      cpu_threads=args.cpu_threads, precision='FP32, TF32 disabled', cudnn_deterministic=True,
                      deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                      sampling='shuffled without replacement per epoch; keep tail; workers nonpersistent',
                      preprocess=UVTD_REFLECT_POLICY + '; RGB random crop256 [-1,1]',
                      clip_layers=CLIP_LAYERS, clip_preprocess=CLIP_PREPROCESS)
        # Checkpoint comparison uses the same JSON representation persisted in run records.
        config = json.loads(json.dumps(config, default=str, allow_nan=False))
        write_json(directory / 'effective_config.json', dict(
            training=config, mode=args.mode, probes=fixed_probes, probe_overlap=probe_overlap(fixed_probes, data),
            frozen_sha256=frozen, inventory_path=str(inventory_path),
            manifest_path=str(args.underwater_manifest.resolve()),
            manifest_sha256=sha256(args.underwater_manifest),
            probe_manifest_path=str(args.probe_manifest.resolve()) if args.probe_manifest else None,
            probe_manifest_sha256=sha256(args.probe_manifest) if args.probe_manifest else None))
        if args.mode == 'evaluate':
            saved = read_epoch(args.checkpoint)
            if any(saved['config'][k] != config[k] for k in ('protocol', 'weights', 'code_sha256')):
                raise ValueError('Evaluation checkpoint protocol, frozen weights or code mismatch')
            stage2_model.load_state_dict(saved['model'], strict=True)
            verify_frozen(stage2_model, frozen)
            write_json(directory / 'checkpoint_source.json',
                       dict(path=str(args.checkpoint.resolve()), sha256=sha256(args.checkpoint),
                            epoch=saved['epoch'], global_step=saved['global_step'],
                            probe_overlap=probe_overlap(fixed_probes, saved['config']['data'])))
            evaluate_probes(stage2_model, probes, device, directory / 'probes')
            return finish(directory, 'evaluation completed', saved['global_step'], len(probes))

        loader = DataLoader(Stage2Dataset(selected), batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, worker_init_fn=seed_worker, drop_last=False)
        if args.mode in ('smoke', 'short'):
            if len(selected) < 2 or len(probes) < 2:
                raise ValueError('Local diagnostics need at least two training and two probe images')
            from itertools import chain
            it = iter(loader)
            batch = next(it)
            before = training_snapshot(stage2_model)
            write_json(directory / 'gradients.json', gradient_audit(stage2_model, batch['Xu'][:1].to(device)))
            evaluate_probes(stage2_model, probes, device, directory / 'step_0000')
            limit = 1 if args.mode == 'smoke' else args.steps
            markers = {1, 10, 50, limit}
            with (directory / 'metrics.jsonl').open('x', encoding='utf-8') as log:
                while step < limit:
                    for item in chain((batch,), it):
                        loss = train_step(stage2_model, optimizer, item['Xu'].to(device))
                        step += 1
                        processed += len(item['Xu'])
                        log_step(log, loss, step, optimizer, item)
                        if step in markers:
                            evaluate_probes(stage2_model, probes, device, directory / f'step_{step:04d}')
                        if step >= limit:
                            break
                    if step < limit:
                        it = iter(loader)
                        batch = next(it)
            verify_frozen(stage2_model, frozen)
            write_json(directory / 'parameter_updates.json', update_report(stage2_model, before))
            write_json(directory / 'frozen_after.json', frozen_fingerprints(stage2_model))
            return finish(directory, args.mode + ' passed', step, processed)

        epoch = 0
        if args.resume:
            epoch, step = restore_epoch(args.resume, stage2_model, optimizer, scheduler, config)
            verify_frozen(stage2_model, frozen)
        if epoch >= 200 or (args.stop_after_epoch is not None and args.stop_after_epoch <= epoch):
            raise ValueError('No epochs left before requested end')
        with (directory / 'metrics.jsonl').open('x', encoding='utf-8') as log:
            for current in range(epoch + 1, 201):
                for item in loader:
                    loss = train_step(stage2_model, optimizer, item['Xu'].to(device))
                    step += 1
                    processed += len(item['Xu'])
                    log_step(log, loss, step, optimizer, item, current)
                verify_frozen(stage2_model, frozen)
                scheduler.step()
                path = directory / f'epoch_{current:04d}.pth'
                digest = save_epoch(path, stage2_model, optimizer, scheduler, current, step, config)
                print(json.dumps(dict(epoch=current, global_step=step, checkpoint_sha256=digest)), flush=True)
                if current == 200 or current == args.stop_after_epoch or (directory / 'STOP_AFTER_EPOCH').exists():
                    status = 'completed' if current == 200 else 'paused at epoch boundary'
                    return finish(directory, status, step, processed, epoch=current, checkpoint_sha256=digest)
    except Exception as exc:
        write_json(directory / 'failure.json', dict(status='failed', end_utc=now(), error=repr(exc),
                   global_step=step, processed_images=processed, failed=1, skipped=0))
        raise


def log_step(log, loss, step, optimizer, batch, epoch=None):
    log.write(json.dumps(dict(loss, global_step=step, epoch=epoch, paths=batch['Xu_path'],
                              lr=optimizer.param_groups[0]['lr']), allow_nan=False) + '\n')
    log.flush()


def finish(directory, status, step, processed, **extra):
    write_json(directory / 'end.json', dict(status=status, end_utc=now(), global_step=step,
               processed_images=processed, failed=0, skipped=0, **extra))


if __name__ == '__main__':
    run(parser().parse_args())
