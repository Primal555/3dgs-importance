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
from .observation_reliability import candidate_rows, decode_trust
from .observation_trust_experiment import load_trust
from .point_correction_value import motion_features, same_motion_fraction
from .point_value_experiment import load_receiver
from .range_experiment import write
from .receiver_risk_experiment import ARMS,load_models
from .receiver_world_risk import leaf_paths
from .scale_reliability_experiment import LOWER, PARENT
from .shared_displacement import decide, footprint, residual_fractions
from .shared_split_experiment import load_split
from .sibling_position_channel import band_rows
from .tree_reliability import decode_tree
from .tree_reliability_experiment import restored

POINT_MODES = ('value', 'uniform')
SPLIT_MODES = ('split', 'split_point')


@torch.no_grad()
def point_bands(observations, counts, span, ranker, model, split_model=None):
    local, ranked, stats, means, proposals, scales = [], [], [], [], [], []
    rows, weights = leaf_paths(counts)
    weights = weights.float()
    if split_model is not None:
        support = footprint(rows, weights, sum(band_rows(counts)[:8]))
        first = 0
    for _, _, unit, x, c in observations:
        scale = 2*unit*span
        if split_model is None:
            p = ranker(x, c)[0]
        else:
            # Avoid materializing the extended observations of the entire scene at once.
            parts = []
            for xb, cb, sb in zip(x.split(3*8192), c.split(3*8192), scale.split(8192)):
                part = support[first:first+len(sb)]
                parts.append(decide(xb, cb, part, sb, ranker, split_model)[1])
                first += len(sb)
            p = torch.cat(parts)
            x = x[:, :28].contiguous()
        local.append(((2*c[:, 0].reshape(-1, 3)-1)*unit).numpy())
        ranked.append(((2*p.reshape(-1, 3)-1)*unit).numpy())
        stats.append(x)
        means.append(c)
        proposals.append(p)
        scales.append(scale)
    if split_model is not None:
        if first != len(support):
            raise ValueError('incomplete shared displacement observations')
        t, _ = residual_fractions(model, torch.cat(stats), torch.cat(means), torch.cat(proposals),
                                  rows, weights, torch.cat(scales))
        return local, ranked, {'split': None, 'split_point': t.numpy()}
    features, move = motion_features(torch.cat(stats), torch.cat(means), torch.cat(proposals),
                                     rows, weights, torch.cat(scales))
    value = torch.cat([model(block)[0] for block in features.split(16384)])
    uniform = same_motion_fraction(move, value).expand_as(value)
    return local, ranked, {'value': value.numpy(), 'uniform': uniform.numpy()}


@torch.no_grad()
def risk_bands(net,heads,wire,counts,extra,logs,power,local,tree,routers):
    """Share the frozen receiver's four candidates across all matched interventions."""
    outputs = {k:[] for k in ('context',*routers)}
    for _,_,unit,x,c in candidate_rows(net,heads,wire,counts,extra,logs,power,local,tree):
        for key,parts in outputs.items():
            pred = c[:,0] if key=='context' else routers[key](x,c)[0]
            parts.append(((2*pred.view(-1,3)-1)*unit).numpy())
    return outputs


@torch.no_grad()
def run(root, parent, lower, out, db, seed, modes, *, noise_from_gains=False, context_dir=None,
        new_pair=False, risk_dir=None, value_dir=None, split_dir=None):
    archive = root/'output/center_full_render_truck_20261212'
    upper = root/'output/center_screen_stages_20261212'
    name = f'render_{db:g}_{seed}_8_prior_gain3_prior_scale'
    risk_modes = set(modes).intersection(ARMS)
    point_modes = set(modes).intersection(POINT_MODES)
    split_modes = set(modes).intersection(SPLIT_MODES)
    if split_modes and (value_dir is None or split_dir is None or not noise_from_gains
                        or split_modes != set(modes)):
        raise ValueError('use --split-dir, --value-dir and --noise-from-gains for shared splits')
    if point_modes and (value_dir is None or not noise_from_gains or point_modes!=set(modes)):
        raise ValueError('use --value-dir and --noise-from-gains for point decisions')
    if risk_modes and (risk_dir is None or not noise_from_gains or risk_modes!=set(modes)):
        raise ValueError('use --risk-dir and --noise-from-gains for the matched risk experiment')
    dest_dir = value_dir if point_modes else risk_dir if risk_modes else out
    path = (split_dir if split_modes else dest_dir)/name
    path.mkdir(parents=True,exist_ok=True)
    context_dir = out if context_dir is None else context_dir
    # A new draw reuses only the archived checkpoint and layout fingerprints.
    template = f'render_{db:g}_2211_8_prior_gain3_prior_scale' if new_pair else name
    ref = read(parent/template/'upper_triple.json')
    inputs = {k:digest(parent/p) for k,p in [('gain_prior','gains/prior.pt'),
               ('scale_prior','scale/prior.pt'),('third_scale','scale/best.pt'),
               ('detail_model','details/best.pt')]}
    inputs.update(parent=digest(upper/'budget/best.pt'),model=digest(lower/'learned/final.pt'),
                  precision=digest(lower/'precision/best.pt'))
    if any(ref[k]!=v for k,v in inputs.items()) or ref['displacement_profile']!=[[1]*8,2,False]:
        raise ValueError('changed parent signals')
    gain_prior = GainPrior(**load(parent/'gains/prior.pt'))
    inputs.update(scale_context=digest(context_dir/'scale/best.pt'),
                  detail_context=digest(context_dir/'details/best.pt'))
    if noise_from_gains:
        baseline = read(out/name/'pilot_context.json' if new_pair else context_dir/name/'context.json')
        if (any(baseline[k]!=v for k,v in inputs.items()) or baseline['fields']!=ref['fields']
                or baseline['seed']!=seed or baseline['snr']!=db or baseline.get('noise_from_gains',False)):
            raise ValueError('unmatched receiver reference')
    batch,span,fixed,render,info = setup(root,archive,seed,8,snr=db,gain_rounds=3,gain_prior=gain_prior,
                                        noise_from_gains=noise_from_gains)
    draw = seed*64
    pilot_power = pilot(batch[0],draw,db)
    power = info['gain_noise_power'] if noise_from_gains else pilot_power
    pairs,ranges = upper_pair(root,upper,batch,span,db,draw,rx_power=power)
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
            or (not new_pair and ref['pilot']!=pilot_power)
            or (noise_from_gains and baseline['pilot']!=pilot_power)):
        raise ValueError('unpaired delivery')
    context,details = ScaleContext().eval(),DetailContext().eval()
    context.load_state_dict(load(context_dir/'scale/best.pt'))
    details.load_state_dict(load(context_dir/'details/best.pt'))
    frozen = ranges,scale,third,load(parent/'scale/prior.pt')
    logs = scale_decode(frozen,wire,counts,fine,msg,power,context)
    variants = set(modes).intersection(('local','tree','trust','ranking'))
    if variants or risk_modes or point_modes or split_modes:
        priors = restored(out,context_dir)
    reference = None
    if risk_modes or point_modes or split_modes:
        previous = read(out/name/'context.json')
        if (any(previous[k]!=v for k,v in inputs.items()) or previous['fields']!=costs
                or previous['seed']!=seed or previous['snr']!=db
                or not previous['noise_from_gains'] or abs(previous['rx_power']-power)>1.e-12):
            raise ValueError('changed baseline for spatial loss')
    if point_modes or split_modes:
        observations = candidate_rows(net,heads,wire,counts,extra,logs,power,details,priors['tree'],
                                      shared=bool(split_modes))
        trained = (load_split(split_dir,out,context_dir,value_dir) if split_modes
                   else load_receiver(value_dir,out,context_dir))
        reference, ranked, fractions = point_bands(observations,counts,span,*trained)
    if risk_modes:
        routers = load_models(risk_dir,out,context_dir,modes)
        trials = risk_bands(net,heads,wire,counts,extra,logs,power,details,priors['tree'],routers)
        reference = trials['context']
    for mode in modes:
        prefix = 'pilot_' if not noise_from_gains and (new_pair or variants) else ''
        dest = path/(prefix+mode+'.json')
        if dest.exists():
            raise FileExistsError(dest)
        print('decoding',db,seed,mode,flush=True)
        checkpoint = {}
        fraction = None
        if mode in point_modes or mode in split_modes:
            bands, fraction = ranked, fractions[mode]
            checkpoint.update(tree_model=digest(out/'tree/tree.pt'),trust_model=digest(out/'ranking/best.pt'))
            if split_modes:
                checkpoint['split_model'] = digest(split_dir/'split.pt')
            if fraction is not None:
                checkpoint.update(point_model=digest(value_dir/'value.pt'),mean_fraction=float(fraction.mean()),
                                  fraction_zero=float((fraction==0).mean()),fraction_full=float((fraction==1).mean()))
        elif mode in risk_modes:
            bands = trials[mode]
            checkpoint.update(tree_model=digest(out/'tree/tree.pt'),trust_model=digest(risk_dir/(mode+'.pt')))
        elif mode in ('trust','ranking'):
            model = load_trust(out,mode)
            bands = decode_trust(net,heads,wire,counts,extra,logs,power,details,priors['tree'],model)['trust']
            checkpoint.update(tree_model=digest(out/'tree/tree.pt'),trust_model=digest(out/mode/'best.pt'))
        elif mode in variants:
            bands = decode_tree(net,heads,wire,counts,extra,logs,power,details,{mode:priors[mode]})[mode]
            checkpoint['tree_model'] = digest(out/'tree'/(mode+'.pt'))
        else:
            bands = resolve_details(net,heads,wire,counts,extra,logs,power,details,mode=mode)[mode]
        quality = render(centers,bands=bands,reference_bands=reference,fraction=fraction)
        if reference is not None and abs(quality['correction']['baseline_rmse']-previous['world_rmse'])>1.e-5:
            raise ValueError('local receiver does not match archived coordinates')
        if [r['view'] for r in ref['views']] != [r['view'] for r in quality['views']]:
            raise ValueError('test views differ')
        write(dest,dict(**inputs,**checkpoint,seed=seed,snr=db,noise_from_gains=noise_from_gains,rx_power=power,
                        scope=ref['scope'],attribute_condition=10.,name=mode,pilot=pilot_power,
                        uses=sum(costs.values()),fields=costs,**quality))
        print(mode,quality['source_psnr'],quality['photo_psnr'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--lower',type=Path,default=LOWER)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--context-dir',type=Path)
    parser.add_argument('--risk-dir',type=Path)
    parser.add_argument('--value-dir',type=Path)
    parser.add_argument('--split-dir',type=Path)
    parser.add_argument('--noise-from-gains',action='store_true')
    parser.add_argument('--new-pair',action='store_true',help='Use a new draw with the same public layout')
    parser.add_argument('--snr',type=float,required=True)
    parser.add_argument('--seed',type=int,default=2211)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('modes',nargs='+',choices=('context','context_median','tree','local','trust','ranking',
                                                   *ARMS,*POINT_MODES,*SPLIT_MODES))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.new_pair and not args.noise_from_gains and 'context' not in args.modes:
        parser.error('generate the pilot context for each new noise draw first')
    run(args.root,args.parent,args.lower,args.out,args.snr,args.seed,args.modes,
        noise_from_gains=args.noise_from_gains,context_dir=args.context_dir,new_pair=args.new_pair,
        risk_dir=args.risk_dir,value_dir=args.value_dir,split_dir=args.split_dir)
