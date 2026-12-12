"""Test the same physical receiver inputs across objectives and recheck independent scenes."""
import argparse
from pathlib import Path

import torch

from .center_detail import detail_network
from .center_full_link import gain_signal
from .center_screen_experiment import load,read
from .geometry_reliability import variance_from_copies
from .observation_trust_experiment import load_trust
from .range_experiment import ENDPOINT,TEACHER,TRAIN,write
from .receiver_conflict_checks import disagreements,loss_breakdown
from .receiver_risk_experiment import (CONTEXT,LOWER,PARENT,TREE,frozen_models,load_models,
                                       prepare_window,windows)
from .receiver_world_risk import correction_metrics
from .sibling_geometry_audit import endpoint
from .sibling_position_channel import band_rows


@torch.no_grad()
def compare(root,receivers,routers,window,db,draw,power):
    points,counts,geom,start = window
    x,c,y,_,world,fields = prepare_window(root,receivers,points,counts,geom,db,draw,power)
    widths = [n*3 for n in band_rows(counts)[:8]]
    conflict = torch.cat([disagreements(z[:,3],z[:,0]) if len(z) else torch.zeros(0,dtype=torch.bool)
                          for z in c.split(widths)])
    estimates = dict(context=c[:,0],tree=c[:,1])
    results = {}
    for name,m in routers.items():
        estimates[name] = m(x,c)[0]
    reference = world.reference.numpy()
    for name,p in estimates.items():
        errors = world.errors(p-c[:,0]).numpy()
        results[name] = correction_metrics(reference,errors)
        results[name]['conflict'] = loss_breakdown(c[:,3],c[:,0],p,y,conflict)
    record = dict(start=start,snr=db,seed=draw,power=power,geometry_fields=fields,results=results)
    # Trace the previously reported large displacement in the second band, x axis.
    if draw==107000064:
        i = widths[0]+521*3
        record['previous_outlier'] = dict(target=float(y[i]),first_two=float(c[i,3]),
                                           **{k:float(pred[i]) for k,pred in estimates.items()})
    return record


def audit(root,parent,lower,context,tree,out):
    receivers = frozen_models(root,parent,lower,context,tree)
    routers = dict(ranking=load_trust(tree,'ranking'),**load_models(out,tree,context))
    path = out/'audit.json'
    if path.exists():
        raise FileExistsError(path)
    rows = []
    def save():
        write(path,dict(scope='Geometry through received frame and centers. Public layout and lengths.',
              calibration='Replays use archived gain-copy estimates. Fresh windows use their own repeated gains.',
              rows=rows))
    replay = read(tree/'ranking/audit.json')['rows']
    for base,number in [(732510,4),(824961,2)]:
        for i,name in enumerate((*TRAIN,'drjohnson')):
            layout = base+i
            for window in windows(root,name,layout,number):
                previous = [r for r in replay if r['layout']==layout and r['start']==window[3]]
                if not previous:
                    raise ValueError('missing archived window')
                for old in previous:
                    result = compare(root,receivers,routers,window,old['snr'],old['seed'],old['powers']['copies'])
                    fields = result['geometry_fields']
                    if sum(fields[k] for k in ('lower','range_refinement','range_third',
                           'detail_round_2','detail_round_3'))!=old['lower_uses']:
                        raise ValueError('changed lower payload')
                    rows.append(dict(scene=name,layout=layout,split='replay',**result))
                print('replay',name,len(rows),flush=True)
                save()
    if [r['seed'] for r in rows]!=[r['seed'] for r in replay]:
        raise ValueError('incomplete receiver replay')
    attribute = endpoint(root/'output'/ENDPOINT,root/'output'/TEACHER)[0]
    mapped = detail_network()
    mapped.load_state_dict(load(root/'output/center_full_render_truck_20261212/details/final.pt'))
    curve = mapped[0]
    table = curve.dictionary().detach()
    for i,name in enumerate((*TRAIN,'drjohnson')):
        layout = 962291+i
        for *window,gains in windows(root,name,layout,8,attribute=attribute):
            for db in (5.,7.25,10.,15.):
                draw = 125000000+64*len(rows)
                copies = torch.stack([gain_signal(gains,curve,table,draw+j,db) for j in (37,33,34)])
                power = variance_from_copies(copies)
                result = compare(root,receivers,routers,window,db,draw,power)
                rows.append(dict(scene=name,layout=layout,split='fresh',gain_uses=copies.numel()//2,**result))
            print('fresh',name,len(rows),flush=True)
            save()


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
    audit(args.root,args.parent,args.lower,args.context_dir,args.tree_dir,args.out)
