"""Verify D2 from the original tar and append it to saved P50 and cross outputs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import runpy
import sys
import tarfile

import numpy as np

E200 = "1111fe07f4cdd5c74baf544130a75849752d8d5f7d080f0363687ceed53ab016"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_archive(tar_path, d2):
    seen = set()
    with tarfile.open(tar_path, "r:gz") as archive:
        for member in archive:
            if member.isdir():
                continue
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or not parts or parts[0] != d2.name or ".." in parts:
                raise ValueError(f"Unexpected D2 archive member: {member.name}")
            rel = Path(*parts[1:])
            with archive.extractfile(member) as stream:
                if rel in seen or stream.read() != (d2 / rel).read_bytes():
                    raise ValueError(f"Archive content differs: {rel}")
            seen.add(rel)
    if seen != {p.relative_to(d2) for p in d2.rglob("*") if p.is_file()}:
        raise ValueError("Extracted D2 membership differs from the original archive")
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "raw", "d2", "tar", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    old = args.history / "stage2-p50-analysis-20261208"
    prior = args.history / "stage2-final-analysis-20261209"
    final, = args.history.glob("stage2-final-review-*")
    resume, = final.glob("resume-*")
    old_proof = load(old / "support/stage2_p50_validation.json")
    helper = runpy.run_path(str(old / "support/analyze_stage2_p50.py"))
    write = helper["write_csv"]
    members = check_archive(args.tar, args.d2)
    source = load(args.d2 / "checkpoint_source.json")
    run = load(args.d2 / "run.json")
    command = run["argv"]
    if not (source["sha256"] == load(resume/"end.json")["checkpoint_sha256"] == E200
            and (resume/"epoch_0200.pth.sha256").read_text().split() == [E200,"epoch_0200.pth"]
            and command[command.index("--checkpoint")+1] == source["path"]
            and Path(source["path"]).name == "epoch_0200.pth"):
        raise ValueError("D2 run, final checkpoint digest or argv mismatch")
    config = load(args.d2/"effective_config.json")
    if config["training"] != load(resume/"effective_config.json")["training"]:
        raise ValueError("D2 training configuration differs")
    manifest, = args.history.glob("stage2-p50-review-p50-*/probe50-*.txt")
    if helper["sha"](manifest) != config["probe_manifest_sha256"]:
        raise ValueError("D2 P50 manifest digest mismatch")
    sources = list(helper["source_crops"](args.raw, manifest.read_text().split()))
    new, matrix, div, hashes, _, proof = helper["assess_epoch"](args.d2, 200, sources, old_proof["common"])
    from PIL import Image
    e5, = manifest.parent.glob("eval-e0005-*")
    for i in range(50):
        with Image.open(e5/"probes"/f"probe_{i:03}.png") as img:
            for j, name in enumerate(("Xu","G(Fu)")):
                if hashlib.sha256(img.crop((256*j,0,256*(j+1),256)).tobytes()).hexdigest() != hashes[name][i]:
                    raise ValueError(f"D2 changed fixed panel {name} at {i}")
    args.out.mkdir(parents=True, exist_ok=False)
    support = args.out / "support"
    support.mkdir()
    proof.update(archive_sha256=helper["sha"](args.tar), matching_archive_members=members,
                 same_Xu_and_GFu_as_E5=True, final_run_sha256_bound=True)
    (support/"d2_verification.json").write_text(json.dumps(proof,indent=2)+"\n", encoding="utf-8")

    historic = csv_rows(old/"stage2_p50_metrics.csv")
    write(args.out/"stage2_p50_metrics.csv", historic+new)
    by_epoch = {}
    for row in historic:
        parsed = {k:(int(v) if k in {"epoch","global_step","probe_index","crop_x","crop_y"} else v)
                  if k in helper["BASE_FIELDS"] else float(v) if v else None for k,v in row.items()}
        by_epoch.setdefault(parsed["epoch"], []).append(parsed)
    by_epoch[200] = new
    summary = list(helper["summarize"](by_epoch))
    diversity = csv_rows(old/"support/stage2_p50_diversity.csv")
    for entry in diversity:
        entry.update(epoch=int(entry["epoch"]), mean=float(entry["mean"]))
    diversity.extend(div)
    matrices = {e:{k:np.zeros((50,50)) for k in helper["STREAMS"]} for e in by_epoch if e!=200}
    for row in csv_rows(old/"support/stage2_p50_pairs.csv"):
        e,i,j = (int(row[k]) for k in ("epoch","probe_i","probe_j"))
        for name, prefix in helper["PREFIX"].items():
            matrices[e][name][i,j] = matrices[e][name][j,i] = float(row[prefix])
    matrices[200] = matrix
    old_paired = csv_rows(old/"support/stage2_p50_paired.csv")
    paired = [r for r in helper["paired"](by_epoch,matrices) if r["epoch_after"]==200]
    write(support/"p50_summary.csv", summary)
    write(support/"p50_diversity.csv", diversity)
    write(support/"p50_paired.csv", old_paired+paired)
    helper["draw_curves"](args.out/"stage2_p50_metric_curves.png",by_epoch,summary,diversity)

    rec = runpy.run_path(str(prior/"support/rescore_rec.py"))
    rec["read_targets"].__globals__["UVTD"] = args.raw.parent
    targets = rec["read_targets"](csv_rows(old/"support/stage2_p50_sources.csv"))
    new_scores = rec["collect_scores"]("E200", args.d2/"probes", new, targets, args.d2.name, True)
    old_scores = csv_rows(prior/"support/stage2_rec_probe_scores.csv")
    write(support/"stage2_rec_probe_scores.csv", old_scores+new_scores)
    new_rec_summary = []
    for k, v in new_scores[0].items():
        if isinstance(v,(float,int)) and k != "probe_index":
            new_rec_summary.append(dict(group="E200",metric=k,
                                   **helper["statistics"]([row[k] for row in new_scores])))
    write(support/"stage2_rec_summary.csv",csv_rows(prior/"support/stage2_rec_summary.csv")+new_rec_summary)

    cross = runpy.run_path(str(prior/"support/analyze_stage2_cross.py"))
    locate = cross["one"]
    cross["main"].__globals__["one"] = lambda root, pattern: args.d2 if root==final and pattern=="eval-e0200-*" else locate(root,pattern)
    sys.argv = [sys.argv[0],"--repo",str(args.history),"--raw",str(args.raw),"--out",str(args.out)]
    cross["main"]()
    if "D2" not in load(support/"stage2_cross_validation.json")["included"]:
        raise ValueError("Cross script did not accept the verified D2")
    print("Verified D2 and appended 50 P50 / 50 reconstruction rows without inference.")


if __name__ == "__main__":
    main()
