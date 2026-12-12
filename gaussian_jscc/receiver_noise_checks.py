"""Use existing repeated gain observations to check pilot noise calibration, with no feedback."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .center_detail import detail_network
from .center_full_link import gain_signal
from .center_link import pilot
from .center_screen_experiment import load
from .gain_rounds import GainPrior, gain_metrics
from .geometry_reliability import variance_from_copies
from .range_experiment import write
from .scale_reliability_experiment import PARENT


@torch.no_grad()
def check(parent, archive, dest):
    prior = GainPrior(**load(parent/'gains/prior.pt'))
    mapped = detail_network()
    mapped.load_state_dict(load(archive/'details/final.pt'))
    curve = mapped[0]
    table = curve.dictionary()
    sources = load(parent/'gains/samples.pt')
    with np.load(archive/'attribute_cache.npz') as cache:
        sources['truck'] = torch.from_numpy(cache['gains'])
    rows = []
    for scene,src in sources.items():
        if scene=='playroom':
            src = src[512:]  # Held-out blocks only.
        clean = gain_signal(src,curve,table,0,None)
        for db in (5., 8.37, 10., 15.):
            for _ in range(16):
                draw = 98000000+64*len(rows)
                signals = torch.stack([gain_signal(src,curve,table,draw+j,db) for j in (37,33,34)])
                powers = dict(pilot=pilot(clean,draw,db),copies=variance_from_copies(signals))
                estimates = {}
                for name,p in powers.items():
                    pred = prior.receive(signals.mean(0),curve,table,p/3.)
                    estimates[name] = gain_metrics(torch.from_numpy(pred),src)
                rows.append(dict(scene=scene,snr=db,seed=draw,uses=signals.numel()//2+32,
                                 n=src.numel(),powers=powers,gains=estimates))
        print(scene, len(rows), flush=True)
    write(dest,dict(scope='Only the three existing gain messages and common pilot',rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,default=PARENT)
    parser.add_argument('--archive',type=Path,default=Path('output/center_full_render_truck_20261212'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=True)
    check(args.parent,args.archive,args.out/'noise.json')
