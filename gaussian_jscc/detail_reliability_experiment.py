"""Matched three-description receiver tests on fresh layouts, with the same encoder and noise."""
import argparse
import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from .center_detail import normalize, transmit_details, unpack_details
from .center_link import pilot
from .center_screen_experiment import load
from .detail_reliability import (DetailContext, messages, offset_classes, peer_features,
                                 provisional, resolve_details)
from .geometry_reliability import ScaleContext, range_data, resolve_ranges
from .geometry_rounds import detail_rounds, range_round, receive_scales
from .lower_checks import errors
from .lower_jscc import supplement
from .pair_frame import source_order
from .range_experiment import TRAIN, scene_data, tier_vector, write
from .scale_reliability_experiment import LOWER, PARENT, models
from .sibling_position_channel import analyze


def windows(root, name, seed, blocks, number):
    raw, _, geom, grid, order = scene_data(root,name)
    del raw
    q = tier_vector(root,grid,geom,order,3,seed)
    ids,_,lengths = source_order(q)
    points = grid[ids]/65535.
    for j in range(number):
        i = (2*j+1)*len(lengths)//(2*number)
        counts = lengths[i:i+blocks]
        start = lengths[:i].sum()
        truth = analyze(points[start:start+counts.sum()],counts)[:8]
        yield truth,counts,geom.span,i


def transmit(models_, truth, counts, db, seed, *, clean=False):
    (ranges,scale,third,_),net,heads = models_
    condition = db
    if clean:
        db = None
    wire = transmit_details(net,ranges,truth,counts,db,seed+16,sender_snr=condition)
    fine = supplement(scale,truth,counts,3,db,seed+40)
    msg = range_round(third,truth,counts,db,seed+48)
    parts = detail_rounds(net,heads,truth,counts,db,seed+100000000,(1,)*8)
    return wire,fine,msg,parts


def scale_decode(fixed, wire, counts, fine, msg, power, context, *, median=False):
    ranges,scale,third,prior = fixed
    fields = list(unpack_details(wire,counts))
    r = torch.cat([r for _,_,r,_ in fields])
    lengths = [len(s) for _,s,_,_ in fields]
    levels = torch.cat([torch.full_like(s,j) for j,s,_,_ in fields])
    sizes = torch.cat([s for _,s,_,_ in fields])
    data = range_data(ranges,scale,third,power,r,fine,msg)
    estimates = resolve_ranges(data,power,levels,sizes,prior,context,median=median)
    return list(estimates['context_median' if median else 'context'].split(lengths))


@torch.no_grad()
def examples(root,models_,split):
    fixed,net,heads = models_
    rows = []
    for i,name in enumerate(TRAIN):
        seed = 45+100*i+split
        for step, (truth,counts,span,_) in enumerate(windows(root,name,seed,48,5 if not split else 2)):
            db = (5.,8.37,10.,6.5,15.)[step]
            draw = 96000000+64*(i*100+split*10+step)
            power = pilot(span,draw,db)
            wire,fine,msg,parts = transmit(models_,truth,counts,db,draw)
            logs = receive_scales(fixed[0],fixed[1],wire,counts,power,fine,msg,fixed[2],prior=fixed[3])
            for j,sizes,obs,refs,values,prior in messages(net,heads,wire,counts,parts):
                preview = provisional(obs,refs,values,prior,power)
                x = peer_features(preview,sizes,logs[j],j,power)
                source = normalize(truth[j],sizes)[0].flatten()
                t = net[j].to_uniform(source,net[j].knots())
                y = offset_classes(values)[(t*(len(values)-1)).round().long()]
                rows.append((x,y,torch.full_like(y,j)))
        print(name,split,'examples',sum(len(x[1]) for x in rows),flush=True)
    return tuple(torch.cat(fields) for fields in zip(*rows))


def train(root,models_,out,steps=2000):
    torch.manual_seed(460)
    model = DetailContext()
    x,y,level = examples(root,models_,0)
    vx,vy,vlevel = examples(root,models_,1)
    pools = []
    for j in range(8):
        ids = torch.where(level==j)[0]
        pools.append(ids)
        freq = torch.bincount(y[ids],minlength=model.classes)+1.
        model.marginal[j] = freq.log()
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    best, trace = float('inf'), []
    for step in range(1,steps+1):
        ids = torch.cat([pool[torch.randint(len(pool),(128,))] for pool in pools])
        # Learn the conditional-to-marginal density ratio on the nonuniform source grid.
        loss = F.cross_entropy(model(x[ids])+model.marginal[level[ids]],y[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%400 == 0:
            with torch.no_grad():
                pred = torch.cat([model(chunk) for chunk in vx.split(8192)])
                marginal = model.marginal[vlevel]
                change = (F.cross_entropy(pred+marginal,vy,reduction='none') -
                          F.cross_entropy(marginal,vy,reduction='none'))
                gains = [float(change[vlevel==j].mean()) for j in range(8)]
                trace.append(dict(step=step,change_nats=gains))
                score = sum(gains)
                print(step,score,flush=True)
                if score < best:
                    best,selected,state = score,step,copy.deepcopy(model.state_dict())
    torch.save(state,out/'best.pt')
    write(out/'selection.json',dict(seed=460,training=TRAIN,layouts=[45,145],
                                    validation=[46,146],selected=selected,trace=trace))
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def audit(root,models_,out,context,scales):
    fixed,net,heads = models_
    results = []
    for i,name in enumerate((*TRAIN,'drjohnson')):
        for truth,counts,span,start in windows(root,name,481722+i,32,4):
            for db in (5.,8.37,10.,15.):
                for _ in range(3):
                    draw = 97000000+64*len(results)
                    power = pilot(span,draw,db)
                    wire,fine,msg,parts = transmit(models_,truth,counts,db,draw)
                    old = receive_scales(fixed[0],fixed[1],wire,counts,power,fine,msg,fixed[2],prior=fixed[3])
                    logs = scale_decode(fixed,wire,counts,fine,msg,power,scales)
                    all_preds = resolve_details(net,heads,wire,counts,parts,old,power,context,audit=True)
                    new = resolve_details(net,heads,wire,counts,parts,logs,power,context,mode='context_median')
                    all_preds['both_median'] = new['context_median']
                    row = dict(scene=name,start=start,seed=draw,snr=db,
                               lower_uses=sum(map(len,(wire,fine,msg,*parts))),
                               results={k:errors(v,truth,counts,span.numpy()) for k,v in all_preds.items()})
                    results.append(row)
            print(name,start,len(results),flush=True)
    write(out/'audit.json',dict(scope='levels 0..7, shared three-round measurements, pilot excluded',
                                layouts=[481722,481723,481724],rows=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--lower',type=Path,default=LOWER)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    fixed = models(args.root,args.parent,args.lower)
    scale = ScaleContext()
    scale.load_state_dict(load(args.out/'scale/best.pt'))
    dest = args.out/'details'
    dest.mkdir(parents=True,exist_ok=False)
    ctx = train(args.root,fixed,dest)
    audit(args.root,fixed,dest,ctx,scale)
