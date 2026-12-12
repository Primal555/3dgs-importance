"""Hold out layouts and select conflicts by received symbols, before examining the targets."""
import argparse
from pathlib import Path

import torch

from .center_detail import normalize
from .center_link import pilot
from .center_screen_experiment import load
from .detail_reliability import (DetailContext, messages, offset_classes, peer_features,
                                 provisional)
from .detail_reliability_experiment import scale_decode, transmit, windows
from .geometry_reliability import ScaleContext
from .geometry_rounds import receive_scales
from .lower_checks import errors
from .range_experiment import TRAIN, write
from .scale_reliability_experiment import LOWER, PARENT, models


def loss_breakdown(a,b,c,truth,active):
    before, original, context = [(pred[active]-truth[active]).abs().double() for pred in (a,b,c)]
    return dict(n=int(active.sum()), first_two=float(before.square().sum()),
                three=float(original.square().sum()), context=float(context.square().sum()),
                third_hurt=int((original>before).sum()), improved=int((context<original).sum()),
                rescued=int(((original>before)&(context<=before)).sum()),
                reversed=int(((original<=before)&(context>before)).sum()))


def disagreements(first,full):
    """Flag the largest 1% of absolute changes in normalized offset, separately per band."""
    mask = torch.zeros_like(first,dtype=torch.bool)
    count = max(1,len(first)//100)
    mask[(first-full).abs().topk(count).indices] = True
    return mask


@torch.no_grad()
def compare(frozen,ctx,scale,truth,counts,span,db,seed):
    fixed,net,heads = frozen
    wire,fine,msg,parts = transmit(frozen,truth,counts,db,seed)
    p = pilot(span,seed,db)
    logs = scale_decode(fixed,wire,counts,fine,msg,p,scale)
    previous = receive_scales(fixed[0],fixed[1],wire,counts,p,fine,msg,fixed[2],prior=fixed[3])
    isolated = {k:[] for k in ('original','scale_only','detail_only','both')}
    rows = []
    for j,sizes,obs,refs,values,prior in messages(net,heads,wire,counts,parts):
        preview = provisional(obs,refs,values,prior,p)
        first = ((obs[:,:-2] @ refs[:,:-2].T)*(2./p)+prior).softmax(1) @ values
        orig = ((obs @ refs.T)*(2./p)+prior).softmax(1) @ values
        mask = disagreements(first,orig)
        def posterior(group):
            features = peer_features(preview,sizes,group,j,p)
            bias = ctx(features)[:,offset_classes(values)]
            return ((obs @ refs.T)*(2./p)+prior+bias).softmax(1) @ values
        predicted = posterior(logs[j])
        old_context = posterior(previous[j])
        for name,candidate,group in (('original',orig,previous[j]),('scale_only',orig,logs[j]),
                                     ('detail_only',old_context,previous[j]),('both',predicted,logs[j])):
            factor = torch.repeat_interleave(group.exp2()/65535.,sizes,dim=0)
            isolated[name].append(((2*candidate.view(-1,3)-1)*factor).numpy())
        target = normalize(truth[j],sizes)[0].flatten()
        rows.append(dict(level=j,conflict=loss_breakdown(first,orig,predicted,target,mask),
                         rest=loss_breakdown(first,orig,predicted,target,~mask)))
    return dict(seed=seed,snr=db,bands=rows,lower_uses=sum(map(len,(wire,fine,msg,*parts))),
                results={k:errors(v,truth,counts,span.numpy()) for k,v in isolated.items()})


def audit(root,parent,lower,out):
    frozen = models(root,parent,lower)
    ctx,scale = DetailContext(),ScaleContext()
    ctx.load_state_dict(load(out/'details/best.pt'))
    scale.load_state_dict(load(out/'scale/best.pt'))
    rows = []
    for i,name in enumerate((*TRAIN,'drjohnson')):
        for truth,counts,span,start in windows(root,name,52486+i,24,3):
            for db in (5.,7.25,10.):
                for _ in range(2):
                    seed = 99000000+64*len(rows)
                    result = compare(frozen,ctx,scale,truth,counts,span,db,seed)
                    rows.append(dict(scene=name,start=start,**result))
        print(name,len(rows),flush=True)
    write(out/'conflicts.json',dict(layouts=[52486,52487,52488],
          scope='Largest 1% of posterior mean changes per band. Squared errors on normalized offsets.',
          rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--lower',type=Path,default=LOWER)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit(args.root,args.parent,args.lower,args.out)
