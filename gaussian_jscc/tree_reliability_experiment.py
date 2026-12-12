"""Fit only the receiver's conditional prior on two scenes. Score other layouts separately."""
import argparse
import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from .center_detail import normalize
from .center_full_render import digest
from .center_link import pilot
from .center_screen_experiment import load, read
from .detail_reliability import DetailContext, offset_classes
from .detail_reliability_experiment import scale_decode, transmit, windows
from .geometry_reliability import ScaleContext
from .range_experiment import TRAIN, write
from .scale_reliability_experiment import LOWER, PARENT, models
from .tree_reliability import TreePrior, observations

CONTEXT = Path('output/receiver_consistency_truck_playroom_20261212')
ARMS = ('local','tree')


def context_models(path):
    local,scale = DetailContext(),ScaleContext()
    local.load_state_dict(load(path/'details/best.pt'))
    scale.load_state_dict(load(path/'scale/best.pt'))
    return local.eval(),scale.eval()


def hashes(path):
    return {key:digest(path/key/'best.pt') for key in ('scale','details')}


def restored(out,path):
    plan = read(out/'tree/selection.json')
    if plan['context'] != hashes(path):
        raise ValueError('tree trained on a different context model')
    result = {}
    for name in ARMS:
        m = TreePrior(local_only=name=='local')
        m.load_state_dict(load(out/'tree'/(name+'.pt')))
        result[name] = m.eval()
    return result


@torch.no_grad()
def examples(root, frozen, local, scale, split):
    fixed,net,heads = frozen
    rows = []
    conditions = (5.,6.5,10.,5.5,8.,15.,5.,6.) if not split else (5.,7.,10.)
    for i,name in enumerate(TRAIN):
        layout = 65721+100*i+split
        for step,(truth,counts,span,_) in enumerate(windows(root,name,layout,48,len(conditions))):
            db,draw = conditions[step],103000000+64*(i*100+split*10+step)
            wire,fine,msg,extra = transmit(frozen,truth,counts,db,draw)
            power = pilot(span,draw,db)
            logs = scale_decode(fixed,wire,counts,fine,msg,power,scale)
            data = observations(net,heads,wire,counts,extra,logs,power)
            for j,sizes,_,_,values,_,x,_ in data:
                target = normalize(truth[j],sizes)[0].flatten()
                u = net[j].to_uniform(target,net[j].knots())
                y = offset_classes(values)[(u*(len(values)-1)).round().long()]
                bias = local(x[:,:31])+local.marginal[j]
                rows.append((x,bias,y,torch.full_like(y,j)))
        print('examples',name,split,sum(len(row[2]) for row in rows),flush=True)
    return tuple(torch.cat(parts) for parts in zip(*rows))


@torch.no_grad()
def validate(model, data):
    x,bias,y,levels = data
    change = torch.cat([model(part) for part in x.split(8192)])
    loss = F.cross_entropy(bias+change,y,reduction='none')-F.cross_entropy(bias,y,reduction='none')
    return [float(loss[levels==j].mean()) for j in range(8)]


def train(root, frozen, context, out):
    path = out/'tree'
    path.mkdir(parents=True,exist_ok=False)
    local,scale = context_models(context)
    x,bias,y,levels = examples(root,frozen,local,scale,0)
    valid = examples(root,frozen,local,scale,1)
    ids = [torch.where(levels==j)[0] for j in range(8)]
    torch.manual_seed(621)
    tree = TreePrior()
    control = copy.deepcopy(tree)
    control.local_only = True
    nets = dict(local=control,tree=tree)
    opts = {k:torch.optim.AdamW(m.parameters(),lr=.002) for k,m in nets.items()}
    scores = {k:float('inf') for k in nets}
    history,chosen = [],{}
    for step in range(1,2001):
        sample = torch.cat([v[torch.randint(len(v),(128,))] for v in ids])
        for name,m in nets.items():
            loss = F.cross_entropy(bias[sample]+m(x[sample]),y[sample])
            opts[name].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opts[name].step()
            if step%400==0:
                changes = validate(m,valid)
                score = sum(changes)/len(changes)
                history.append(dict(name=name,step=step,change_nats=changes,mean=score))
                if score<scores[name]:
                    torch.save(m.state_dict(),path/(name+'.pt'))
                    scores[name],chosen[name] = score,step
                print(name,step,score,flush=True)
    write(path/'selection.json',dict(context=hashes(context),scenes=TRAIN,layouts=[65721,65821],
          validation=[65722,65822],seed=621,steps=2000,selected=chosen,trace=history,
          selection='mean change in held-out cross entropy over the eight displacement levels'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--lower',type=Path,default=LOWER)
    parser.add_argument('--context-dir',type=Path,default=CONTEXT)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.root,models(args.root,args.parent,args.lower),args.context_dir,args.out)
