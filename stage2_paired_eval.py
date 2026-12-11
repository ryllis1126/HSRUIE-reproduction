"""Original P50 panels plus independent Reference targets and paired metrics."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from compare_stage1 import batch, pixels
from stage1 import rng_state, restore_rng
from stage2_author_v2 import Stage2
from stage2_author_v2_diagnostics import evaluate_probes
from stage2_paired import reference_metrics, weighted_losses
from train_stage1 import write_json, sha256


def image_scores(panel):
    xu, _, xc, xidt = np.split(panel.astype(np.float64),4,axis=1)
    grad = []
    for img in (xu,xc):
        y = img @ np.array([.2126,.7152,.0722])
        grad.append(np.concatenate([np.diff(y,axis=d).ravel() for d in (0,1)]))
    span = float(np.ptp(np.percentile(y,[5,95])))
    a,b = grad
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    return dict(span=span,near_constant=int(span<5),gradient=float(np.abs(b).mean()),
                gradient_cosine=float(a@b/norm) if norm else None,mean_y=float(y.mean()),
                dark_frac=float((y<16).mean()), xc_xidt_mae=float(np.abs(xc-xidt).mean()))


@torch.no_grad()
def evaluate(model, paths, pairs, device, directory):
    state, training = rng_state(),model.training
    try:
        # Share the modules with the original paper evaluator to retain its four-loss JSON schema.
        paper = Stage2(model.E,model.G,model.clip,model.C,model.D,protocol='paper')
        paper.eval()
        summary = evaluate_probes(paper,paths,device,directory/'probes')
        from train_stage2_recovery import load_json
        records = load_json(directory/'probes/probes.json')['probes']
        targets = directory/'reference'
        targets.mkdir()
        rows = []
        for start in range(0,len(records),2):
            group = records[start:start+2]
            xu,_ = batch(group,device)
            xc = paper.features(xu)['xc'].cpu()
            refs = [dict(r,path=str(pairs[Path(r['path'])]['reference'])) for r in group]
            target,_ = batch(refs,'cpu')
            for i,(record,spec) in enumerate(zip(group,refs)):
                with Image.open(directory/'probes'/record['panel']) as original:
                    panel = np.array(original)
                field = reference_metrics(xc[i:i+1],target[i:i+1])
                tile = xc[i].permute(1,2,0).add(1).mul(127.5).round().clamp(0,255).byte().numpy()
                if not np.array_equal(tile,panel[:,512:768]):
                    raise ValueError('Float evaluation differs from the fixed panel')
                ref = pixels(spec)
                Image.fromarray(ref).save(targets/f"ref_{record['index']:03}.png")
                Image.fromarray(np.concatenate([panel[:,:256],ref,tile],1)).save(targets/record['panel'])
                raw = dict(record['losses'],rec=field['rec'])
                raw.pop('total')
                rows.append(dict(index=record['index'],filename=Path(record['path']).name, xy=record['xy'],
                    ref_sha256=sha256(spec['path']), raw=raw, **field, **image_scores(panel),
                    scores={p:sum(weighted_losses(raw,p).values()) for p in ('R4-Ref','R5-Ref')}))
        aggregate = {}
        for k in ('rec','ssim','psnr_db','span','gradient','gradient_cosine','xc_xidt_mae'):
            values = [r[k] for r in rows if r[k] is not None]
            aggregate[k] = float(np.mean(values)) if values else None
        aggregate['perfect_matches'] = sum(r['perfect_match'] for r in rows)
        aggregate['mean_scores'] = {p:float(np.mean([r['scores'][p] for r in rows]))
                                    for p in ('R4-Ref','R5-Ref')}
        aggregate.update(near_constant=sum(r['near_constant'] for r in rows),
                         cross_image_rgb_mae=summary['images']['Xc']['cross_image_rgb_mae'])
        write_json(directory/'paired_metrics.json',dict(profile=model.profile,summary=aggregate,probes=rows))
    finally:
        model.train(training)
        restore_rng(state)
