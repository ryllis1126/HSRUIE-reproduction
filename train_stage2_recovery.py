"""Branch from the authenticated author-v2 E5, or evaluate a recovery epoch."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

import torch
from PIL import Image
from torch.utils.data import DataLoader

from data.stage1_dataset import UVTD_REFLECT_POLICY, image_paths
from data.stage2_recovery_dataset import RecoveryDataset, audit_pairs
from stage1 import lr_factor, make_scheduler, seed_everything, seed_worker
from stage2 import CLIP_RN50_SHA256, make_optimizer, train_step
from stage2_author_v2 import build_model
from stage2_author_v2_diagnostics import evaluate_probes, frozen_fingerprints, verify_frozen
from stage2_recovery import (P28_R0_E20_SHA256, P29_MIGRATION_MANIFEST, PROFILES, RecoveryModel,
                             diagnostic_step, is_detailed, load_parent, max_recovery_epoch,
                             read_branch, restore_branch, rng_fingerprints, save_branch)
from train_stage1 import now, provenance, sha256, write_json
from train_stage2 import state_fingerprint
from train_stage2_author_v2 import SOURCE_FILES, VGG_SHA256, data_entries, finish, probe_overlap

E5_SHA256 = "112bd38da1c4473ac2129d036834a4a6aea0c8694bb8576a26b8e6a449136c89"
PARENT_CONFIG_SHA256 = "ad1ef7a5d639f3ff1be1ab88c99fda47f7808597b86a53416f85efa9ebc3cecc"
G100_SHA256 = "8bcde3a973389f4839be3e24fcb5383a1fd96cde4d67cc4848663d7138668748"
P50_SHA256 = "fad678f2a727b270402bff6237607bfeac52589632079fcdd5d3a9f02d3bf463"
BRANCH_SOURCES = ("train_stage2_recovery.py", "stage2_recovery.py", "data/stage2_recovery_dataset.py")
N_PER_EPOCH = 2690
DENSE_STEPS = 1000
FIRST_E6 = ("2298.bmp", "2839.bmp")
FIRST_LOSSES = dict(sep=.19819554686546326, clip=.2569127678871155,
                    idt1=.3736967444419861, idt2=.015335269272327423, total=1.2178370952606201)


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    pair = commands.add_parser("audit-pairs")
    for name in ("underwater-root","reference-root","output-root"):
        pair.add_argument("--"+name,type=Path,required=True)
    pair.add_argument("--run-id",required=True)
    for mode in ("train","evaluate"):
        p = commands.add_parser(mode)
        for name in ("underwater-root","underwater-manifest","inventory","source-config","vgg-weights",
                     "clip-weights","stage1-checkpoint","output-root"):
            p.add_argument("--"+name,type=Path,required=True)
        p.add_argument("--run-id",required=True)
        p.add_argument("--profile",choices=("R0","R1","R2","R3"),required=True)
        p.add_argument("--device",default="cuda:0")
        if mode=="train":
            sources = p.add_mutually_exclusive_group(required=True)
            sources.add_argument("--parent-checkpoint",type=Path)
            sources.add_argument("--resume",type=Path)
            p.add_argument("--checkpoint-sha256")
            p.add_argument("--end-epoch",type=int,choices=range(6,201),default=20,metavar="EPOCH")
        else:
            p.add_argument("--checkpoint",type=Path,required=True)
            p.add_argument("--checkpoint-sha256",required=True)
            p.add_argument("--expected-epoch",type=int,choices=range(6,201),required=True,metavar="EPOCH")
            p.add_argument("--probe-manifest",type=Path,required=True)
    return root


def output_directory(args, protected):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*",args.run_id):
        raise ValueError("run-id must be one new simple directory name")
    path = args.output_root.resolve()/args.run_id
    for source in protected:
        source = source.resolve(strict=True)
        target = source if source.is_dir() else source.parent
        if path == target or target in path.parents or path in target.parents:
            raise ValueError(f"Output must be disjoint from input {source}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_fields(source, expected, context):
    differences = [key for key,value in expected.items() if source.get(key) != value]
    if differences:
        raise ValueError(f"{context} differs: {', '.join(differences)}")


def prepare(args, record):
    if sha256(args.source_config) != PARENT_CONFIG_SHA256:
        raise ValueError("Parent config SHA-256 mismatch")
    source = load_json(args.source_config)
    parent = source["training"]
    root = args.underwater_root.resolve(strict=True)
    entries = image_paths(root,args.underwater_manifest)
    if len(entries)!=5380 or set(entries)!=set(image_paths(root)):
        raise ValueError("Recovery requires the entire Raw domain")
    inventory = load_json(args.inventory)
    check_fields(inventory,{"root":str(root),"policy":UVTD_REFLECT_POLICY},"Inventory")
    data = data_entries(root,entries,inventory)
    weights = {}
    for name, path, expected in (("VGG",args.vgg_weights,VGG_SHA256),
                                  ("CLIP",args.clip_weights,CLIP_RN50_SHA256),
                                  ("G",args.stage1_checkpoint,G100_SHA256)):
        path = path.resolve(strict=True)
        digest = sha256(path)
        if digest != expected:
            raise ValueError(f"{name} weight SHA-256 mismatch")
        weights[name] = {"path":str(path),"sha256":digest}
    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("Use the exact explicit CUDA device of the formal checkpoint")
    torch.set_num_threads(parent["cpu_threads"])
    seed_everything(parent["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    check_fields(parent,dict(protocol="paper", loss_weights=[1,1,2,1], lr=1e-4,
                              weights=weights, root=str(root), data=data, inventory_sha256=sha256(args.inventory),
                              steps_per_epoch=N_PER_EPOCH, seed=20261206, fixed_epochs=100, decay_epochs=100,
                              batch_size=2,num_workers=0,device=str(device),device_name=torch.cuda.get_device_name(device),
                              versions=record["versions"], cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                              precision="FP32, TF32 disabled",cudnn_deterministic=True,
                              deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                              code_sha256={name:record["source_sha256"][name] for name in SOURCE_FILES}),
                 "Authenticated parent runtime")
    base = build_model(weights["VGG"]["path"],weights["CLIP"]["path"],weights["G"]["path"],
                       device,"paper",expected_g_sha256=G100_SHA256)
    check_fields(parent,dict(g_source=base.g_source,
                            initial_cd={k:state_fingerprint(getattr(base,k)) for k in ("D","C")}),
                 "Parent weight source/initialization")
    model = RecoveryModel(base,args.profile)
    frozen = frozen_fingerprints(model)
    if frozen != source["frozen_sha256"]:
        raise ValueError("Frozen components differ from the recorded parent")
    optimizer = make_optimizer(model,PROFILES[args.profile].lr)
    scheduler = make_scheduler(optimizer,100,100)
    config = dict(profile=args.profile, objective=asdict(PROFILES[args.profile]), steps_per_epoch=N_PER_EPOCH,
                  parent_sha256=E5_SHA256,parent_config_sha256=PARENT_CONFIG_SHA256,parent_training=parent,
                  manifest_sha256=sha256(args.underwater_manifest), source_sha256=record["source_sha256"],
                  device_count=torch.cuda.device_count(),frozen_sha256=frozen)
    return entries, inventory, device, model, optimizer, scheduler, json.loads(json.dumps(config,allow_nan=False))


def record_sources(args):
    repo = Path(__file__).resolve().parent
    record = provenance(args)
    names = (*SOURCE_FILES,*BRANCH_SOURCES)
    record.update(purpose="Independent Stage 2 E5 recovery",source_sha256={n:sha256(repo/n) for n in names},
                  source_snapshot={n:(repo/n).read_text(encoding="utf-8") for n in names},
                  forward="E(Xu)->C,D; G(Fc)->E(Xc)->G(Fidt); RN50 Layer1–3")
    return record


def paired_audit(args):
    directory = output_directory(args,(args.underwater_root,args.reference_root))
    raw = image_paths(args.underwater_root)
    pairs = audit_pairs(raw,args.reference_root)
    write_json(directory/"pair_audit.json",dict(run_id=args.run_id,time_utc=now(), pairs=len(pairs),
        reflected=sum(any(row["padding"]) for row in pairs.values()),
        rows=[dict(raw=str(path),**row) for path,row in pairs.items()]))
    print(f"{len(pairs)} Raw/Reference headers and sizes verified")


def require_source_args(args):
    if args.command == "train" and args.end_epoch > 20 and (args.profile != "R0" or not args.resume):
        raise ValueError("Training beyond E20 requires an R0 recovery checkpoint via --resume")
    if args.command == "evaluate" and args.expected_epoch > max_recovery_epoch(args.profile):
        raise ValueError("Evaluation beyond E20 is supported only for R0")
    actual_sha = args.checkpoint_sha256
    if args.command == "train" and args.parent_checkpoint:
        if actual_sha is not None:
            raise ValueError("New branches use the pinned E5 SHA, no override")
    elif not actual_sha or not re.fullmatch(r"[0-9a-f]{64}",actual_sha):
        raise ValueError("Supply the expected lowercase SHA-256 of the recovery checkpoint")


def train(args, directory, runtime, state):
    entries, inventory, device, model, optimizer, scheduler, config = runtime
    frozen = config["frozen_sha256"]
    source = args.parent_checkpoint or args.resume
    if args.parent_checkpoint:
        epoch,step = load_parent(source,E5_SHA256,config["parent_training"],model,optimizer,scheduler,args.profile)
    else:
        epoch,step = restore_branch(source,model,optimizer,scheduler,config,args.checkpoint_sha256)
    state["step"] = step
    if epoch >= args.end_epoch:
        raise ValueError("end-epoch must follow the source epoch")
    verify_frozen(model,frozen)
    applied_migration = {}
    if not args.parent_checkpoint and args.checkpoint_sha256 == P28_R0_E20_SHA256:
        applied_migration = dict(source_config_migration="p28-r0-e20-to-p29",
                                 migration_manifest_sha256=sha256(P29_MIGRATION_MANIFEST))
    write_json(directory/"checkpoint_source.json",dict(path=str(source.resolve()),sha256=sha256(source),
        epoch=epoch,global_step=step,rng_sha256=rng_fingerprints(),
        start_cd_sha256={k:state_fingerprint(getattr(model,k)) for k in ("C","D")},
        optimizer_groups=[{k:v for k,v in group.items() if k!="params"} for group in optimizer.param_groups],
        scheduler=scheduler.state_dict(),frozen_sha256=frozen,**applied_migration))
    loader = DataLoader(RecoveryDataset(entries),batch_size=2,shuffle=True,num_workers=0,
                        worker_init_fn=seed_worker,drop_last=False)
    panels = directory/"step_probes"
    panels.mkdir()
    data_root = Path(config["parent_training"]["root"])

    def save_step_panels(pixels):
        for index,rgb in enumerate(pixels):
            with (panels/f"step_{step:06}_item_{index}.png").open("xb") as handle:
                Image.fromarray(rgb).save(handle,format="PNG")

    with (directory/"metrics.jsonl").open("x",encoding="utf-8") as stream:
        for current in range(epoch+1,args.end_epoch+1):
            expected_lr = PROFILES[args.profile].lr * lr_factor(current-1,100,100)
            for item in loader:
                step += 1
                t = step-5*N_PER_EPOCH
                paths = list(item["Xu_path"])
                if t==1 and tuple(Path(p).name for p in paths)!=FIRST_E6:
                    raise ValueError("E6 first batch differs from historical E5 continuation")
                lr = optimizer.param_groups[0]["lr"]
                if lr!=expected_lr or scheduler.get_last_lr()!=[lr] or scheduler.last_epoch!=current-1:
                    raise ValueError("Unexpected effective recovery LR")
                xu = item["Xu"].to(device)
                flags = {}
                if t<=DENSE_STEPS:
                    flags["rng_before_update"] = rng_fingerprints()
                    flags["crop_xy"] = torch.stack(item["crop_xy"],dim=1).tolist()
                    flags["padding"] = torch.stack(item["padding"],dim=1).tolist()
                    flags["crop_fp32_sha256"] = [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in item["Xu"]]
                    flags["source_sha256"] = [inventory["files"][str(Path(p).relative_to(data_root))]["sha256"]
                                               for p in paths]
                    loss, details = diagnostic_step(model,optimizer,xu,detailed=is_detailed(t),
                                                    panel_writer=save_step_panels)
                    flags.update(details,rng_after_update=rng_fingerprints())
                    if t in (1,100,240,260,500,1000):
                        flags["frozen_sha256"] = verify_frozen(model,frozen)
                else:
                    loss = train_step(model,optimizer,xu)
                state.update(step=step,processed=state["processed"]+len(paths))
                weights = dict(zip(("sep","clip","idt1","idt2"),PROFILES[args.profile].weights))
                record = dict(loss,global_step=step,epoch=current,t_from_e5=t,paths=paths,lr=lr,
                              weighted_loss={k:loss[k]*w for k,w in weights.items()},**flags)
                stream.write(json.dumps(record,allow_nan=False)+"\n")
                stream.flush()
                if t==1 and args.profile=="R0" and any(abs(loss[k]-v)>2e-5 for k,v in FIRST_LOSSES.items()):
                    raise ValueError("R0 first loss differs from the historical anchor (abs tolerance 2e-5)")
            verify_frozen(model,frozen)
            scheduler.step()
            digest = save_branch(directory/f"epoch_{current:04}.pth",model,optimizer,scheduler,current,step,config)
            print(json.dumps(dict(epoch=current,global_step=step,sha256=digest)),flush=True)
    finish(directory,"completed",step,state["processed"],epoch=current,checkpoint_sha256=digest)


def evaluate(args,directory,runtime,state):
    _,inventory,device,model,_,_,config = runtime
    if sha256(args.probe_manifest)!=P50_SHA256:
        raise ValueError("Expected the original P50 probe manifest")
    payload = read_branch(args.checkpoint,config,args.checkpoint_sha256)
    if payload["epoch"]!=args.expected_epoch:
        raise ValueError("Unexpected evaluation epoch")
    state["step"] = payload["global_step"]
    model.load_state_dict(payload["model"],strict=True)
    verify_frozen(model,config["frozen_sha256"])
    root = args.underwater_root.resolve()
    probes = image_paths(root,args.probe_manifest)
    probe_records = data_entries(root,probes,inventory)
    if len(probes)!=50:
        raise ValueError("Expected exactly 50 probes")
    write_json(directory/"checkpoint_source.json",dict(path=str(args.checkpoint.resolve()),
        sha256=args.checkpoint_sha256,epoch=payload["epoch"],global_step=state["step"],
        profile=args.profile,probe_overlap=probe_overlap(probe_records,config["parent_training"]["data"])))
    evaluate_probes(model,probes,device,directory/"probes")
    verify_frozen(model,config["frozen_sha256"])
    finish(directory,"evaluation completed",state["step"],len(probes),epoch=payload["epoch"])


def run(args):
    if args.command=="audit-pairs":
        return paired_audit(args)
    require_source_args(args)
    protected = [args.underwater_root,args.inventory,args.source_config,args.vgg_weights,
                 args.clip_weights,args.stage1_checkpoint]
    protected.extend(getattr(args,k) for k in ("parent_checkpoint","resume","checkpoint") if getattr(args,k,None))
    directory = output_directory(args,protected)
    state = dict(step=0,processed=0)
    try:
        record = record_sources(args)
        record["run_id"] = args.run_id
        write_json(directory/"run.json",record)
        runtime = prepare(args,record)
        write_json(directory/"effective_config.json",dict(training=runtime[-1],mode=args.command))
        return (train if args.command=="train" else evaluate)(args,directory,runtime,state)
    except Exception as error:
        write_json(directory/"failure.json",dict(status="failed",end_utc=now(),error=repr(error),
            global_step=state["step"],processed_images=state["processed"],failed=1,skipped=0))
        raise


if __name__=="__main__":
    run(parser().parse_args())
