"""Paired tests of world-space reconstruction and harm relative to the local receiver."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .center_detail import normalize
from .center_full_link import world_decode,world_signal
from .center_full_render import digest
from .center_link import Section,pilot
from .center_screen_experiment import load,original,read
from .detail_reliability_experiment import scale_decode,transmit
from .geometry_rounds_render import upper_pair
from .observation_reliability import ObservationTrust,candidate_rows
from .observation_trust_experiment import rank_targets
from .pair_frame import source_order
from .range_experiment import TRAIN,scene_data,tier_vector,write
from .receiver_world_risk import world_correction
from .scale_reliability_experiment import LOWER,PARENT,models
from .sibling_geometry import BLOCK
from .sibling_geometry_audit import source_symbols
from .sibling_position_channel import analyze,tree_sizes
from .tree_reliability_experiment import CONTEXT,context_models,restored

TREE = Path('output/receiver_tree_truck_playroom_20261212')
ARMS = ('matched','world','risk')


def windows(root,name,layout,number,*,attribute=None,starts=None):
    raw,_,geom,grid,order = scene_data(root,name)
    if attribute is None:
        del raw
    q = tier_vector(root,grid,geom,order,3,layout)
    ids,blocks,lengths = source_order(q)
    points = grid[ids]/65535.
    if starts is None:
        starts = [(2*j+1)*len(lengths)//(2*number) for j in range(number)]
    else:
        if not np.array_equal(blocks, np.arange(len(blocks))):
            raise ValueError('spatial folds require all original blocks')
        starts = starts(len(lengths), number)
    for i in starts:
        counts = lengths[i:i+32]
        start = lengths[:i].sum()
        window = points[start:start+counts.sum()],counts,geom,i
        if attribute is None:
            yield window
        else:
            idx = (blocks[i:i+len(counts),None]*BLOCK+np.arange(BLOCK)).ravel()
            idx = idx[idx<len(order)]
            _,gains = source_symbols(raw[order[idx]],attribute,geom,q[idx],16,retained_only=True)
            if len(gains)!=len(counts):
                raise ValueError('block gains do not cover window')
            yield (*window,gains)


def upper_batch(points,counts,geom):
    groups,pages = tree_sizes(counts)
    roots = np.add.reduceat(points,groups.cumsum()-groups,axis=0)/groups[:,None]
    quarter = np.arange(0,len(groups),32)
    sizes = np.minimum(32,len(groups)-quarter)
    centers = np.add.reduceat(roots,quarter,axis=0)/sizes[:,None]
    x = torch.tensor(np.pad(centers,((0,-len(sizes)%4),(0,0))),dtype=torch.float32).reshape(-1,4,3)
    mass = torch.tensor(np.add.reduceat(groups,quarter),dtype=torch.float32)
    return x,Section(torch.from_numpy(pages)),geom.span,geom.lower,mass,None


@torch.no_grad()
def upper_geometry(root,curve,points,counts,geom,db,draw,power,*,models=None):
    batch = upper_batch(points,counts,geom)
    frame = np.r_[geom.lower.numpy(),geom.span.numpy()]
    table = curve.dictionary()
    wave = world_signal(frame,curve,table,draw+36,db)
    bounds = world_decode(wave,curve,table,power)
    upper = root/'output/center_screen_stages_20261212'
    pairs,_ = upper_pair(root,upper,batch,torch.from_numpy(bounds[3:]),db,draw,rx_power=power,models=models)
    centers,fields = pairs['upper']
    return centers.numpy(),bounds,dict(frame=wave.numel()//2,**fields)


@torch.no_grad()
def prepare_window(root,receivers,points,counts,geom,db,draw,power,*,shared=False):
    truth = analyze(points,counts)[:8]
    signal = transmit(receivers[0],truth,counts,db,draw)
    return decode_window(root,receivers,points,counts,geom,db,draw,power,truth,signal,shared=shared)


@torch.no_grad()
def decode_window(root,receivers,points,counts,geom,db,draw,power,truth,signal,*,shared=False,upper=None):
    frozen,local,scale,tree,curve = receivers
    fixed,net,heads = frozen
    wire,fine,msg,extra = signal
    logs = scale_decode(fixed,wire,counts,fine,msg,power,scale)
    features,means,labels,units = [],[],[],[]
    for j,sizes,unit,x,c in candidate_rows(net,heads,wire,counts,extra,logs,power,local,tree,shared=shared):
        features.append(x)
        means.append(c)
        labels.append(normalize(truth[j],sizes)[0].flatten())
        units.append(unit)
    x,c,y = map(torch.cat,(features,means,labels))
    centers,bounds,fields = upper_geometry(root,curve,points,counts,geom,db,draw,power,models=upper)
    fields.update(lower=len(wire),range_refinement=len(fine),range_third=len(msg),
                  detail_round_2=len(extra[0]),detail_round_3=len(extra[1]))
    target = points*geom.span.numpy()+geom.lower.numpy()
    world = world_correction(counts,units,c,centers,bounds,target)
    length = (torch.cat(units)*geom.span).flatten()
    w = length/((c[:,0]-y).square()*length).mean().clamp_min(1.e-12)
    return x,c,y,w,world,fields


def prepare(root,receivers,split):
    data = []
    dbs = (5.,8.,5.5,6.,10.,5.,7.,12.,5.,6.,9.,15.) if not split else (5.,6.5,8.5,10.)
    for i,name in enumerate(TRAIN):
        layout = 974120+i*10+split
        for k,(points,counts,geom,_) in enumerate(windows(root,name,layout,len(dbs))):
            db,draw = dbs[(k+i)%len(dbs)],114000000+64*(i*1000+split*100+k)
            # Reproduce the ranking training packets. Full renders use the existing gain copies.
            power = pilot(geom.span,draw,db)
            x,c,y,w,world,_ = prepare_window(root,receivers,points,counts,geom,db,draw,power)
            groups,_ = tree_sizes(counts)
            n = np.add.reduceat(groups,np.arange(0,len(groups),64))
            data.append((x,c,y,w,world,n))
        print('prepared',name,split,len(data),flush=True)
    return data


def batches(data):
    x,c,y,w = [torch.cat(parts) for parts in list(zip(*data))[:4]]
    a,b,labels,importance = rank_targets(c,y,w)
    improved = ((c[:,0]-y).abs()<(c[:,3]-y).abs()).float()
    important = torch.log1p(128*(c[:,3]-c[:,0]).abs())
    important = important/important.mean()
    items = []
    offset = 0
    for rows,_,_,_,world,n in data:
        start = 0
        for width in n:
            end = start+int(width)
            if world.weights[start:end].any():
                ids,sub = world.subset(start,end)
                index = (ids[:,None]*3+torch.arange(3)+offset).flatten()
                items.append((index,sub))
            start = end
        offset += len(rows)
    return (x,c,y,w,improved,important,labels,importance),a,b,items


@torch.no_grad()
def validate(model,data):
    scores = []
    for x,c,_,_,world,_ in data:
        shift = model(x,c)[0]-c[:,0]
        relative,harm = world.losses(shift)
        scores.append((float(relative),float(harm)))
    mse,harm = np.mean(scores,axis=0)
    return dict(mse=float(mse),harm=float(harm),objective=float(mse+harm))


def fit(training,valid,out):
    data,a,b,items = batches(training)
    torch.manual_seed(942)
    init = ObservationTrust()
    nets = {name:copy.deepcopy(init) for name in ARMS}
    opts = {k:torch.optim.AdamW(m.parameters(),lr=.002) for k,m in nets.items()}
    best,trace = {},[]
    schedule = torch.randint(len(items),(1600,)).tolist()
    for step,idx in enumerate(schedule,1):
        ids,world = items[idx]
        x,c,y,w,improved,important,labels,importance = [v[ids] for v in data]
        for name,model in nets.items():
            pred,logits,weights = model(x,c)
            if name=='matched':
                recovery = (w*(pred-y).square()).mean()
            else:
                mse,harm = world.losses(pred-c[:,0])
                recovery = mse if name=='world' else mse+harm
            supervision = F.binary_cross_entropy_with_logits(logits,improved,weight=important)
            score = weights.clamp_min(1.e-12).log()
            ranking = F.binary_cross_entropy_with_logits(score[:,a]-score[:,b],labels,weight=importance)
            loss = recovery+.1*supervision+ranking
            opts[name].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opts[name].step()
            if step%200==0:
                row = dict(name=name,step=step,**validate(model,valid))
                trace.append(row)
                if name not in best or row['objective']<best[name]['objective']:
                    torch.save(model.state_dict(),out/(name+'.pt'))
                    best[name] = row
                print(row,flush=True)
    return best,trace


def frozen_models(root,parent,lower,context,tree):
    original_net = original(root)[0]
    return models(root,parent,lower),*context_models(context),restored(tree,context)['tree'],original_net.root


def fingerprints(tree,context):
    return dict(tree=digest(tree/'tree/tree.pt'),local=digest(context/'details/best.pt'),
                scale=digest(context/'scale/best.pt'))


def load_models(out,tree,context,names=ARMS):
    plan = read(out/'selection.json')
    if plan['frozen']!=fingerprints(tree,context):
        raise ValueError('changed receiver inputs')
    result = {}
    for name in names:
        if name not in ARMS or digest(out/(name+'.pt'))!=plan['sha256'][name]:
            raise ValueError('unmatched risk model')
        model = ObservationTrust()
        model.load_state_dict(load(out/(name+'.pt')))
        result[name] = model.eval()
    return result


def train(root,parent,lower,context,tree,out):
    out.mkdir(exist_ok=False,parents=True)
    receivers = frozen_models(root,parent,lower,context,tree)
    training,validation = [prepare(root,receivers,i) for i in (0,1)]
    best,trace = fit(training,validation,out)
    write(out/'selection.json',dict(frozen=fingerprints(tree,context),scenes=TRAIN,seed=942,
          steps=1600,training=[974120,974130],validation=[974121,974131],best=best,trace=trace,
          selection='Window mean of normalized leaf MSE plus positive squared error increase vs local',
          sha256={name:digest(out/(name+'.pt')) for name in ARMS}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--lower',type=Path,default=LOWER)
    parser.add_argument('--context-dir',type=Path,default=CONTEXT)
    parser.add_argument('--tree-dir',type=Path,default=TREE)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.root,args.parent,args.lower,args.context_dir,args.tree_dir,args.out)
