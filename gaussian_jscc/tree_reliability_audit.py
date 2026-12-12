"""Paired lower-tree checks on new layouts and matched physical noise estimates."""
import argparse
from collections import defaultdict
from pathlib import Path

import torch

from .center_detail import normalize
from .center_full_render import digest
from .center_screen_experiment import read
from .detail_reliability_experiment import scale_decode, transmit, windows
from .lower_checks import errors
from .observation_reliability import decode_trust
from .observation_trust_experiment import load_trust
from .range_experiment import TRAIN, write
from .receiver_conflict_checks import disagreements, loss_breakdown
from .scale_reliability_experiment import LOWER, PARENT, models
from .tree_reliability import decode_tree
from .tree_reliability_experiment import CONTEXT, context_models, restored


@torch.no_grad()
def compare(frozen, context, priors, truth, counts, span, calibration, draw, trust=None):
    fixed,net,heads = frozen
    local,scale = context
    wire,fine,msg,extra = transmit(frozen,truth,counts,calibration['snr'],draw)
    results = {}
    conflicts = defaultdict(lambda:defaultdict(float))

    def record(j,sizes,first,flat,benefit=None,weights=None):
        # Only this scalar's last description is removed. Peers and fitted local prior stay fixed.
        mask = disagreements(first,flat['context'])
        target = normalize(truth[j],sizes)[0].flatten()
        for name in flat.keys()-{'context'}:
            stats = loss_breakdown(first,flat['context'],flat[name],target,mask)
            for key,value in stats.items():
                conflicts[name][key] += value
        if benefit is not None:
            better = (flat['context']-target).abs()<(first-target).abs()
            show = conflicts['trust']
            show['brier_sum'] += float((benefit[mask]-better[mask].float()).square().sum())
            show['predicted_hurt'] += int(((benefit<.5)&mask).sum())
            show['correct_hurt'] += int(((benefit<.5)&mask&~better).sum())
            for k,key in enumerate(('context_weight','tree_weight','iq_weight','two_weight')):
                show[key] += float(weights[mask,k].sum())

    for mode in (('pilot','copies') if trust is None else ('copies',)):
        power = calibration['powers'][mode]
        logs = scale_decode(fixed,wire,counts,fine,msg,power,scale)
        variants = {'context':None}
        if mode == 'copies':
            variants.update(priors)
        if trust is None:
            predictions = decode_tree(net,heads,wire,counts,extra,logs,power,local,variants,
                                      diagnostic=record if mode=='copies' else None)
        else:
            predictions = decode_trust(net,heads,wire,counts,extra,logs,power,local,priors['tree'],
                                       trust,diagnostic=record)
        for key,bands in predictions.items():
            results['pilot' if mode=='pilot' else key] = errors(bands,truth,counts,span.numpy())
    return dict(seed=draw,snr=calibration['snr'],calibration_seed=calibration['seed'],
                powers=calibration['powers'],lower_uses=sum(map(len,(wire,fine,msg,*extra))),
                results=results,conflicts=conflicts)


def audit(root, parent, lower, context_dir, out, *, router=None):
    frozen = models(root,parent,lower)
    context = context_models(context_dir)
    priors = restored(out,context_dir)
    # Replay receiver estimates from independent gain-copy/pilot draws at the same SNR.
    # Only the full renders pair the exact scene's gain payload with its own geometry.
    power_file = context_dir/'noise.json'
    powers = defaultdict(list)
    for row in read(power_file)['rows']:
        powers[row['scene'],row['snr']].append(row)
    trust = load_trust(out,router) if router else None
    path = out/(router or 'tree')/'audit.json'
    if path.exists():
        raise FileExistsError(path)
    rows = []
    layouts = [(732510,4,3,0)]
    if router:
        # Reserve four new calibration measurements per scene and SNR for a fresh check.
        layouts.append((824961,2,2,12))
    for base,n,repeats,first in layouts:
        for i,name in enumerate((*TRAIN,'drjohnson')):
            layout = base+i
            for k,(truth,counts,span,start) in enumerate(windows(root,name,layout,32,n)):
                for db in (5.,8.37,10.,15.):
                    for rep in range(repeats):
                        calibration = powers[name,db][first+k*repeats+rep]
                        result = compare(frozen,context,priors,truth,counts,span,calibration,
                                         107000000+64*len(rows),trust=trust)
                        rows.append(dict(scene=name,layout=layout,start=start,fresh=first>0,**result))
                print(name,start,len(rows),flush=True)
                write(path,dict(scope='Lower eight bands only. Replayed gain and pilot estimates.',router=router,
                                calibration=digest(power_file),rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--lower',type=Path,default=LOWER)
    parser.add_argument('--context-dir',type=Path,default=CONTEXT)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--router',choices=('trust','ranking'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit(args.root,args.parent,args.lower,args.context_dir,args.out,router=args.router)
