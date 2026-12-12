"""Fit the final receiver using disjoint noise, layouts and subsets of training scenes."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from .center_detail import normalize
from .center_full_render import digest
from .center_link import pilot
from .center_screen_experiment import load, read
from .detail_reliability_experiment import scale_decode, transmit, windows
from .observation_reliability import ObservationTrust, candidate_rows
from .range_experiment import TRAIN, write
from .scale_reliability_experiment import LOWER, PARENT, models
from .tree_reliability_experiment import CONTEXT, context_models, restored


def load_trust(out, name='trust'):
    if read(out/name/'selection.json')['tree']!=digest(out/'tree/tree.pt'):
        raise ValueError('unmatched tree checkpoint')
    model = ObservationTrust()
    model.load_state_dict(load(out/name/'best.pt'))
    return model.eval()


@torch.no_grad()
def examples(root,frozen,local,scale,tree,split):
    fixed,net,heads = frozen
    rows = []
    dbs = (5.,8.,5.5,6.,10.,5.,7.,12.,5.,6.,9.,15.) if not split else (5.,6.5,8.5,10.)
    for i,name in enumerate(TRAIN):
        layout = 974120+i*10+split
        for k,(truth,counts,span,_) in enumerate(windows(root,name,layout,32,len(dbs))):
            db = dbs[(k+i)%len(dbs)]
            draw = 114000000+64*(i*1000+split*100+k)
            wire,fine,msg,extra = transmit(frozen,truth,counts,db,draw)
            p = pilot(span,draw,db)
            logs = scale_decode(fixed,wire,counts,fine,msg,p,scale)
            parts = []
            for j,sizes,unit,x,means in candidate_rows(net,heads,wire,counts,extra,logs,p,local,tree):
                y = normalize(truth[j],sizes)[0].flatten()
                parts.append((x,means,y,(unit*span).flatten()))
            x,means,y,length = map(torch.cat,zip(*parts))
            # Give large displacements more weight. Normalize per window and SNR, so one
            # distant scene cannot dominate optimization. Validation uses squared world error.
            baseline = (means[:,0]-y).square()
            linear = length/(baseline*length).mean().clamp_min(1.e-12)
            squared = length.square()/(baseline*length.square()).mean().clamp_min(1.e-12)
            rows.append((x,means,y,linear,squared/len(y)))
        print(name,split,'rows',sum(len(z[2]) for z in rows),flush=True)
    return tuple(torch.cat(fields) for fields in zip(*rows))


def rank_targets(candidates,y,w):
    """For each pair, teach the router which candidate wins and how costly the mistake is."""
    a,b = torch.triu_indices(4,4,offset=1)
    error = (candidates-y[:,None]).square()
    difference = error[:,b]-error[:,a]
    importance = (w[:,None]*difference.abs()).sqrt()
    importance = importance/importance.mean(0).clamp_min(1.e-9)
    return a,b,(difference>0).float(),importance


def train(root,frozen,context,out,*,rank=False):
    dest = out/('ranking' if rank else 'trust')
    dest.mkdir(parents=True,exist_ok=False)
    local,scale = context_models(context)
    tree = restored(out,context)['tree']
    x,candidates,y,w,_ = examples(root,frozen,local,scale,tree,0)
    vx,vc,vy,_,vw = examples(root,frozen,local,scale,tree,1)
    torch.manual_seed(942)
    model = ObservationTrust()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    before = (candidates[:,3]-y).abs()
    after = (candidates[:,0]-y).abs()
    improved = (after<before).float()
    important = torch.log1p(128*(candidates[:,3]-candidates[:,0]).abs())
    important = important/important.mean()
    if rank:
        a,b,labels,importance = rank_targets(candidates,y,w)
    best,history = float('inf'),[]
    for step in range(1,1601):
        idx = torch.randint(len(x),(1536,))
        pred,logits,weights = model(x[idx],candidates[idx])
        recovery = (w[idx]*(pred-y[idx]).square()).mean()
        supervision = F.binary_cross_entropy_with_logits(logits,improved[idx],weight=important[idx])
        loss = recovery+.1*supervision
        if rank:
            score = weights.clamp_min(1.e-12).log()
            loss = loss+F.binary_cross_entropy_with_logits(score[:,a]-score[:,b],labels[idx],
                                                          weight=importance[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%200==0:
            with torch.no_grad():
                prediction = model(vx,vc)[0]
                score = float(((prediction-vy).square()*vw).sum()/(((vc[:,0]-vy).square()*vw).sum()))
            history.append(dict(step=step,ratio=score))
            print(step,score,flush=True)
            if score < best:
                best,chosen = score,step
                torch.save(model.state_dict(),dest/'best.pt')
    write(dest/'selection.json',dict(seed=942,scenes=TRAIN,ranking=rank,training=[974120,974130],
          validation=[974121,974131],selected=chosen,trace=history,tree=digest(out/'tree/tree.pt'),
          selection='mean window ratio of squared world displacement error vs local context'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--lower',type=Path,default=LOWER)
    parser.add_argument('--context-dir',type=Path,default=CONTEXT)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--rank',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    train(args.root,models(args.root,args.parent,args.lower),args.context_dir,args.out,rank=args.rank)
