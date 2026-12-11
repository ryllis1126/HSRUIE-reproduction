"""Compare historical and future P50 runs in the common archived RGB8 domain."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from compare_stage1 import pixels,tile
from stage2_paired import reference_metrics,weighted_losses
from stage2_paired_eval import image_scores
from train_stage1 import sha256
from train_stage2_recovery import P50_SHA256,load_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--raw',type=Path,default=ROOT.parent/'UVTD/Raw')
    p.add_argument('--reference',type=Path,default=ROOT.parent/'UVTD/Reference')
    p.add_argument('--evaluation',type=Path,action='append',default=[])
    a = p.parse_args()
    archive, = (ROOT/'stage2doc').glob('stage2-p50-review-*')
    manifest, = archive.glob('probe50-*.txt')
    assert sha256(manifest)==P50_SHA256
    names = manifest.read_text(encoding='utf-8-sig').split()
    folders = [(f'formal-E{e}',next(archive.glob(f'eval-e{e:04}-*'))) for e in (1,5,20)]
    recovery, = (ROOT/'stage2doc').glob('p28-recovery-eval-*')
    for arm in ('R0','R2'):
        folders.append((arm+'-E20',next((recovery/arm).glob(arm+'-E20-*'))))
    audit = load_json(ROOT/'stage2doc/p29-r0-e100-audit/r0_p50_audit.json')
    folders.append(('R0-E40', ROOT/next(r['eval'] for r in audit['evaluations'] if r['epoch']==40)))
    folders.extend((d.name,d) for d in a.evaluation)
    rows = []
    for label,d in folders:
        pack = load_json(d/'probes/probes.json')
        assert len(pack['probes'])==50
        for i,(name,r) in enumerate(zip(names,pack['probes'])):
            raw = a.raw/name
            ref = a.reference/name
            spec = tile(raw,True)
            assert r['index']==i and Path(r['path']).name==name and sha256(raw)==r['sha256'] and spec['xy']==r['xy']
            with Image.open(d/'probes'/r['panel']) as img:
                panel = np.array(img)
            assert np.array_equal(panel[:,:256],pixels(spec))
            target = pixels(dict(spec,path=str(ref)))
            def normalized(rgb):
                return torch.from_numpy(rgb.copy()).permute(2,0,1).unsqueeze(0).float().div(255).sub(.5).div(.5)
            m = reference_metrics(normalized(panel[:,512:768]),normalized(target))
            losses = dict(r['losses'],rec=m['rec'])
            rows.append(dict(run=label,filename=name,cohort='old12' if i<12 else 'new38',source=str(d),ref_sha=sha256(ref),
                cross_image_mae_all50=pack['summary']['images']['Xc']['cross_image_rgb_mae']['mean_codes'],
                **m,**image_scores(panel),**{'score_'+k:sum(weighted_losses(losses,k).values()) for k in ('R4-Ref','R5-Ref')}))
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open('x',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
