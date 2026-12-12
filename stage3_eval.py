"""Table VII evaluation at native size, fixed Stage 2 probes and lossless export."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from compare_stage1 import tile, pixels
from data.stage3_dataset import PALETTE, decode_mask
from stage1 import validate_image
from stage2_author_v2_diagnostics import _cross_image_mae
from stage2_paired_eval import image_scores
from train_stage3 import write_json

DOMAINS = ('Raw','Xc','Xenh')
COLORS = np.array(sorted(PALETTE,key=PALETTE.get),dtype=np.uint8)


def normalized(arr,device):
    x = torch.from_numpy(arr).permute(0,3,1,2).contiguous().to(device).float()
    return x.div_(255).sub_(.5).div_(.5)


def rgb(tensor):
    validate_image(tensor)
    return tensor.permute(0,2,3,1).add(1).mul(127.5).clamp(0,255).round().byte().cpu().numpy()


def native(path,device):
    with Image.open(path) as im:
        a = np.array(im.convert('RGB'))
    h,w = a.shape[:2]
    if h % 16 or w % 16:
        a = np.pad(a,((0,(-h)%16),(0,(-w)%16),(0,0)),mode='reflect')
    return normalized(a[None],device),h,w


def confusion(target,pred):
    if pred.shape != target.shape:
        raise ValueError('Native label and prediction sizes differ')
    valid = target != 255
    gt, guess = target[valid].long(), pred[valid].long()
    if not ((gt>=0)&(gt<8)&(guess>=0)&(guess<8)).all():
        raise ValueError('Unexpected segmentation IDs')
    return torch.bincount(8*gt+guess,minlength=64).reshape(8,8).cpu()


def scores(hist):
    tp = hist.diag().double()
    count = hist.sum(1)
    union = count + hist.sum(0) - tp
    if not count.sum():
        raise ValueError('No supervised pixels')
    def per_class(den):
        return [float(x/y) if y else None for x,y in zip(tp,den)]
    return dict(mIoU=float((tp[union>0]/union[union>0]).mean()),
                mPA=float((tp[count>0]/count[count>0]).mean()),
                IoU=per_class(union), PA=per_class(count), valid_pixels=int(hist.sum()),
                confusion_gt_by_pred=hist.tolist())


@torch.no_grad()
def evaluate(model, task, paths, mask_root, out, device, examples):
    """Never fit T here. Same network and continuous RGB bridge for all three domains."""
    model.eval()
    task.eval()
    folder = out/'predictions'
    folder.mkdir()
    hist = {k:torch.zeros(8,8,dtype=torch.long) for k in DOMAINS}
    for j,path in enumerate(paths):
        xu,h,w = native(path,device)
        label = Path(mask_root)/(path.stem+'.bmp')
        with Image.open(label) as im:
            target = decode_mask(im,label)
        if tuple(target.shape) != (h,w):
            raise ValueError('Native size mismatch '+str(label))
        data = model.images(xu)
        panels = []
        for key in DOMAINS:
            x = data[key]
            validate_image(x)
            logits = task((x+1)*.5)
            if logits.shape != (1,8,*xu.shape[2:]) or not torch.isfinite(logits).all():
                raise ValueError('Expected finite 8-class logits')
            pred = logits[0,:,:h,:w].argmax(0).cpu()
            hist[key] += confusion(target,pred)
            if j < examples:
                panels.append(COLORS[pred.numpy()])
        if j < examples:
            row1 = [rgb(data[k])[0,:h,:w] for k in DOMAINS] + [COLORS[target.numpy()]]
            Image.fromarray(np.vstack([np.hstack(row1),np.hstack(panels+[row1[-1]])])).save(
                folder/(path.stem+'.png'))
        del data
    result = {k:scores(v) for k,v in hist.items()}
    write_json(out/'segmentation.json',dict(samples=len(paths),metrics=result,
        order='Raw | Xc | Xenh | GT, second row shows predictions and GT',
        delta={k:{n:result['Xenh'][n]-result[k][n] for n in ('mIoU','mPA')} for k in ('Raw','Xc')}))
    return result


def feature_panel(data, index, path):
    # Shared absolute scale across rows within each level. Save the scale beside the PNG.
    keys = [k for k in ('Fu','Fd','Fc','Fe') if k in data]
    canvas = Image.new('RGB',(56+3*256,24+len(keys)*256),'black')
    draw = ImageDraw.Draw(canvas)
    scales = []
    for level in range(3):
        maps = [data[k][level][index].abs().mean(0).cpu().numpy() for k in keys]
        upper = max(float(m.max()) for m in maps)
        scales.append(upper)
        draw.text((160+256*level,5),f'L{level+1}',fill='white')
        for r,m in enumerate(maps):
            y = 24+256*r
            if level == 0:
                draw.text((10,y+118),keys[r],fill='white')
            v = np.clip(m/max(upper,1e-12),0,1)
            color = np.stack([v, np.sqrt(v), 4*v*(1-v)],axis=-1)
            im = Image.fromarray(np.rint(color*255).astype('uint8'))
            canvas.paste(im.resize((256,256),Image.Resampling.BILINEAR),(56+256*level,y))
    canvas.save(path)
    return scales


def diagnostics(raw,image):
    # Adapt the four-tile P50 reader. There is no identity loss or Xidt in Stage 3.
    row = image_scores(np.hstack([raw,raw,image,image]))
    row.pop('xc_xidt_mae')
    row['rgb_mean'] = image.mean(axis=(0,1)).tolist()
    row['over_250'] = float(((image @ np.array([.2126,.7152,.0722]))>250).mean())
    return row


@torch.no_grad()
def probes(model, paths, out, device, examples, distortion=None):
    model.eval()
    (out/'panels').mkdir()
    (out/'features').mkdir()
    images = {k:[] for k in DOMAINS}
    rows = []
    for start in range(0,len(paths),2):
        specs = [tile(path,water=True) for path in paths[start:start+2]]
        xu = normalized(np.stack([pixels(s) for s in specs]), device)
        graph = model.images(xu)
        if distortion is not None and start < examples:
            graph['Fd'] = distortion(graph['Fu'])
        batch = {k:rgb(graph[k]) for k in DOMAINS}
        for i,spec in enumerate(specs):
            name = Path(spec['path']).stem
            row = dict(stem=name,xy=spec['xy'])
            for k in DOMAINS:
                image = batch[k][i]
                images[k].append(image)
                row[k] = diagnostics(batch['Raw'][i],image)
            row['xc_xenh_mae'] = float(np.abs(batch['Xc'][i].astype(float)-batch['Xenh'][i]).mean())
            Image.fromarray(np.hstack([batch[k][i] for k in DOMAINS])).save(out/'panels'/(name+'.png'))
            if start+i < examples:
                row['feature_max_by_level'] = feature_panel(graph,i,out/'features'/(name+'.png'))
            rows.append(row)
        del graph
    result = {}
    for k in DOMAINS:
        metrics = {}
        for name in rows[0][k]:
            values = [r[k][name] for r in rows if r[k][name] is not None]
            metrics[name] = np.mean(values,axis=0).tolist() if values else None
            if name=='gradient_cosine':
                metrics['cosine_defined'] = len(values)
        metrics['near_constant'] = sum(r[k]['near_constant'] for r in rows)
        metrics['cross_image_rgb_mae'] = _cross_image_mae(images[k])
        result[k] = metrics
    write_json(out/'probes.json',dict(summary=result,probes=rows,order=DOMAINS))
    return result


@torch.no_grad()
def export(model,paths,out,device):
    model.eval()
    folder = out/'Xenh'
    folder.mkdir()
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError('Ambiguous output names')
    entries = []
    for path in paths:
        xu,h,w = native(path,device)
        _,_,fe = model.features(xu)
        y = model.G(fe)
        if y.shape != xu.shape:
            raise ValueError('Unexpected output size')
        dst = folder/(path.stem+'.png')
        Image.fromarray(rgb(y)[0,:h,:w]).save(dst)
        entries.append(dict(source=str(path),png=dst.name,width=w,height=h,
                            pad_right=(-w)%16,pad_bottom=(-h)%16))
        del fe,y
    write_json(out/'export.json',entries)
    return len(entries)
