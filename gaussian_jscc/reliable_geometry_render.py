"""Matched fixed-budget Truck renders. Only the receiver changes."""
import argparse
from pathlib import Path

import torch

from .center_detail import transmit_details
from .center_full_render import digest
from .center_link import pilot
from .center_screen_experiment import load, read
from .center_screen_render import setup
from .detail_reliability import DetailContext, resolve_details
from .detail_reliability_experiment import scale_decode
from .gain_rounds import GainPrior
from .geometry_reliability import ScaleContext
from .geometry_rounds import detail_rounds, range_round
from .geometry_rounds_render import load_lower, receivers, upper_pair
from .lower_experiment import scene
from .lower_jscc import supplement
from .range_experiment import write
from .scale_reliability_experiment import LOWER, PARENT


@torch.no_grad()
def run(root, parent, lower, out, db, seed, modes):
    archive = root/'output/center_full_render_truck_20261212'
    upper = root/'output/center_screen_stages_20261212'
    name = f'render_{db:g}_{seed}_8_prior_gain3_prior_scale'
    path = out/name
    path.mkdir(parents=True,exist_ok=True)
    ref = read(parent/name/'upper_triple.json')
    inputs = {k:digest(parent/p) for k,p in [('gain_prior','gains/prior.pt'),
               ('scale_prior','scale/prior.pt'),('third_scale','scale/best.pt'),
               ('detail_model','details/best.pt')]}
    inputs.update(parent=digest(upper/'budget/best.pt'),model=digest(lower/'learned/final.pt'),
                  precision=digest(lower/'precision/best.pt'))
    if any(ref[k]!=v for k,v in inputs.items()) or ref['displacement_profile']!=[[1]*8,2,False]:
        raise ValueError('changed parent signals')
    gain_prior = GainPrior(**load(parent/'gains/prior.pt'))
    batch,span,fixed,render,info = setup(root,archive,seed,8,snr=db,gain_rounds=3,gain_prior=gain_prior)
    draw = seed*64
    power = pilot(batch[0],draw,db)
    pairs,ranges = upper_pair(root,upper,batch,span,db,draw)
    centers,fields = pairs['upper']
    values,counts,_ = scene(root,'truck','teacher',0)
    net,scale = load_lower(lower)
    third,heads = receivers(net,parent,lower)
    if read(parent/'scale/plan.json')['ranges'] != info['range_model']:
        raise ValueError('different range model')
    wire = transmit_details(net,ranges,values,counts,db,draw+16)
    fine = supplement(scale,values,counts,3,db,draw+40)
    msg = range_round(third,values,counts,db,draw+48)
    extra = detail_rounds(net,heads,values,counts,db,draw+100000000,(1,)*8)
    costs = dict(fixed,**fields,range_refinement=len(fine),range_third=len(msg),
                 detail_round_2=len(extra[0]),detail_round_3=len(extra[1]))
    if (costs['lower']!=len(wire) or costs!=ref['fields'] or ref['uses']!=sum(costs.values())
            or ref['pilot']!=power):
        raise ValueError('unpaired delivery')
    context,details = ScaleContext().eval(),DetailContext().eval()
    context.load_state_dict(load(out/'scale/best.pt'))
    details.load_state_dict(load(out/'details/best.pt'))
    frozen = ranges,scale,third,load(parent/'scale/prior.pt')
    logs = scale_decode(frozen,wire,counts,fine,msg,power,context)
    for mode in modes:
        dest = path/(mode+'.json')
        if dest.exists():
            raise FileExistsError(dest)
        print('decoding',db,seed,mode,flush=True)
        bands = resolve_details(net,heads,wire,counts,extra,logs,power,details,mode=mode)[mode]
        quality = render(centers,bands=bands)
        if [r['view'] for r in ref['views']] != [r['view'] for r in quality['views']]:
            raise ValueError('test views differ')
        write(dest,dict(**inputs,scale_context=digest(out/'scale/best.pt'),
                        detail_context=digest(out/'details/best.pt'),seed=seed,snr=db,
                        scope=ref['scope'],attribute_condition=10.,name=mode,pilot=power,
                        uses=sum(costs.values()),fields=costs,**quality))
        print(mode,quality['source_psnr'],quality['photo_psnr'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--lower',type=Path,default=LOWER)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--snr',type=float,required=True)
    parser.add_argument('--seed',type=int,default=2211)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('modes',nargs='+',choices=('context','context_median'))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.root,args.parent,args.lower,args.out,args.snr,args.seed,args.modes)
