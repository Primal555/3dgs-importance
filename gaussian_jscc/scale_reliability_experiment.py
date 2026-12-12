"""Train only the receiver. The three neural range signals and their power are frozen."""
import argparse
import copy
from pathlib import Path

import torch

from .center_link import noise, pilot
from .center_screen_experiment import load, original
from .geometry_reliability import ScaleContext, preliminary, range_data, resolve_ranges
from .geometry_rounds_render import load_lower, receivers
from .lower_precision import scales
from .range_experiment import TRAIN, write

LOWER = Path('output/lower_jscc_truck_playroom_20261212')
PARENT = Path('output/geometry_rounds_truck_playroom_20261212')


def models(root, parent, lower):
    _, ranges, _, _ = original(root)
    net, scale = load_lower(lower)
    third, heads = receivers(net, parent, lower)
    prior = load(parent/'scale/prior.pt')
    return (ranges,scale,third,prior), net, heads


@torch.no_grad()
def observations(pool, fixed, db, seed, limit=None):
    ranges,scale,third,prior = fixed
    gen = torch.Generator().manual_seed(seed)
    levels, targets, lengths = [], [], []
    for j,(v,s) in enumerate(pool):
        if limit and len(v)>limit:
            start = int(torch.randint(len(v)-limit+1, (), generator=gen))
            v,s = v[start:start+limit],s[start:start+limit]
        targets.append(v)
        lengths.append(s)
        levels.append(torch.full_like(s,j))
    target,sizes,levels = map(torch.cat,(targets,lengths,levels))
    z = ranges.sender(target, levels, sizes.float(), db)
    a = z+noise(z,seed+1,db)
    b = scale.send(target,scale.curve.dictionary(),3,db,seed+2)
    z = third.encode(target,third.curve.dictionary())
    c = (z+noise(z,seed+3,db)).view(-1,2)
    power = pilot(a,seed,db)
    data = range_data(ranges,scale,third,power,a,b,c)
    return data,power,levels,sizes,prior,target


def training_examples(root, fixed, split):
    features, targets = [], []
    for i,name in enumerate(TRAIN):
        pool = scales(root, name, 45+100*i+split)
        with torch.no_grad():
            data,power,levels,sizes,prior,target = observations(
                pool,fixed,5.,95000000+128*i+64*split)
            x,mu,std = preliminary(*data,power,levels,sizes,prior)
            features.append(x)
            targets.append((target.flatten()-mu)/std)
    return torch.cat(features),torch.cat(targets)


def nll(net, x, target):
    shift, spread = net(x)
    return (.5*((target-shift)/spread).square()+spread.log()).mean()


def train(root, fixed, dest):
    torch.manual_seed(803)
    x,y = training_examples(root,fixed,0)
    valid = training_examples(root,fixed,1)
    net = ScaleContext()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    best, chosen, trace = float('inf'), None, []
    for step in range(1,801):
        ids = torch.randint(len(x),(512,))
        loss = nll(net,x[ids],y[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%100 == 0:
            with torch.no_grad():
                score = float(nll(net,*valid))
            trace.append(dict(step=step,nll=score))
            if score < best:
                best, selected, chosen = score, step, copy.deepcopy(net.state_dict())
    torch.save(chosen,dest/'best.pt')
    write(dest/'selection.json',dict(train=TRAIN,layouts=[45,145],validation=[46,146],seed=803,
                                    selected=selected,trace=trace))
    print('scale context',selected,best,flush=True)
    net.load_state_dict(chosen)
    return net.eval()


def metrics(pred, target):
    err = (pred-target).abs().flatten().double()
    return dict(n=len(err), log_mse_sum=float(err.square().sum()), relative_mse_sum=float(
                ((pred-target).double().exp2()-1.).square().sum()), over_ten=int((err.exp2()>1.1).sum()),
                over_two=int((err>1.).sum()), worst=float(err.max().exp2()))


def audit(root,fixed,net,dest):
    rows = []
    for i,scene in enumerate((*TRAIN,'drjohnson')):
        pool = scales(root,scene,85316+i)
        for db in (5.,8.37,10.,15.):
            for rep in range(16 if db==5. else 3):
                seed = 95100000+64*len(rows)
                *inputs,target = observations(pool,fixed,db,seed,limit=128)
                predictions = resolve_ranges(*inputs,net,audit=True)
                rows.append(dict(scene=scene,db=db,seed=seed,results={
                    key:metrics(pred,target) for key,pred in predictions.items()}))
            print(scene,db,len(rows),flush=True)
    write(dest/'audit.json',dict(rows=rows,layouts=[85316,85317,85318]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--lower',type=Path,default=LOWER)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    frozen,_,_ = models(args.root,args.parent,args.lower)
    path = args.out/'scale'
    path.mkdir(parents=True,exist_ok=False)
    model = train(args.root,frozen,path)
    audit(args.root,frozen,model,path)
