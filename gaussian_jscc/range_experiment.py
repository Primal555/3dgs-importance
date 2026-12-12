"""Train only the neural range channel. All quality checks reconstruct complete scenes."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import time

import numpy as np
import torch
from torch.nn import functional as F

from .attribute_context_layout import sample_layout
from .data import Geometry, morton_order, read_ply
from .pair_frame import arrange
from .range_geometry import Layout
from .range_curve import MODELS, RangeJSCC
from .sibling_render_experiment import profile_from

CONDITIONS = (5., 7.5, 10., 15., None)
TRAIN = ('truck', 'playroom')
TEACHER = 'private128_truck_teacher_cleanphoto_gpu0_20261203_004215'
ENDPOINT = 'alternating_clean_photo_gpu0_20261130_104900'
PROFILE = 'sibling_center_protection_truck_20261211/position_profile.npz'
TIER_HASH = 'cfbaf08f20c6aafa608374ea61103aeccca622f7caf35dced12d79398db49f8b'


def write(path, record):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def scene_data(root, name):
    spec = json.loads((Path(__file__).resolve().parents[1]/'configs/attribute_context_three_scenes.json')
                      .read_text(encoding='utf8'))
    item = next(sc for sc in spec['scenes'] if sc['name'] == name)
    raw, degree = read_ply(root/item['ply'])
    geom = Geometry.fit(raw[:, :3], 16)
    grid = geom.quantize(raw[:, :3]).numpy()
    order = morton_order(grid)
    return raw, degree, geom, grid[order], order


def tier_vector(root, grid, geom, order, tier, seed):
    if tier == 'teacher':
        original = np.load(root/'output'/TEACHER/'deployment/selected_tiers.npy', allow_pickle=False)
        if len(original) != len(order) or hashlib.sha256(original.astype(np.uint8).tobytes()).hexdigest() != TIER_HASH:
            raise ValueError('wrong Truck teacher')
        return original[order]
    if tier == 0:
        return np.ones(len(order), np.uint8)
    data = F.pad(torch.tensor(grid / 65535., dtype=torch.float32),
                 (0, 0, 0, -len(grid) % 256)).reshape(-1, 256, 3)
    active = torch.arange(data.shape[0]*256).reshape(-1, 256) < len(order)
    rng = torch.Generator().manual_seed(seed)
    return sample_layout(data, active, tier, geom.span, rng).flatten()[:len(order)].numpy().astype(np.uint8)


def build_layout(profile, grid, geom, q):
    ids, _, counts, _ = arrange(q)
    return Layout(grid[ids]/65535., counts, np.r_[geom.lower.numpy(), geom.span.numpy()], profile)


def make_schedule(layouts, seed, cycles):
    rng = random.Random(seed)
    windows = defaultdict(list)
    schedule = []
    for cycle in range(cycles):
        visits = [(name, tier, snr) for name, tier in layouts for snr in CONDITIONS]
        rng.shuffle(visits)
        for name, tier, snr in visits:
            # Shuffle complete 32-page windows without replacement for each condition.
            pool = windows[name, tier, snr]
            if not pool:
                pool.extend(range(layouts[name, tier].windows))
                rng.shuffle(pool)
            schedule.append((name, tier, snr, seed+100000+len(schedule), pool.pop()))
    return schedule


def combine(losses, weights):
    return sum(losses[k]*weights[k] for k in weights if k in losses)


def grad_norm(loss, params):
    terms = torch.autograd.grad(loss, params, retain_graph=True)
    return torch.linalg.vector_norm(torch.stack([g.norm() for g in terms]))


def calibrate(net, batches):
    samples = []
    for obs in batches:
        losses, pred, _, _ = obs.forward(net)
        norms = [float(grad_norm(losses[k], (pred,))) for k in ('point','tail','range')]
        if not all(math.isfinite(x) and x > 0 for x in norms):
            raise ValueError(f'degenerate geometry gradient {norms}')
        samples.append((losses, norms))
    weights = {'point': 1., 'tail': .25*median(n[0]/n[1] for _, n in samples),
               'range': .25*median(n[0]/n[2] for _, n in samples)}
    repair = tuple(net.receiver.repair.parameters())
    ratios = []
    for losses, _ in samples:
        main_norm = grad_norm(combine(losses,weights), repair)
        aux_norm = grad_norm(losses['wire'], repair)
        ratio = float(main_norm/aux_norm)
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError('degenerate wire gradient')
        ratios.append(ratio)
    weights['wire'] = .1*median(ratios)
    return weights


def update(net, opt, obs, weights):
    opt.zero_grad(set_to_none=True)
    losses, _, _, _ = obs.forward(net)
    if 'wire' in losses:
        params = tuple(net.receiver.repair.parameters())
        task = combine(losses, {k:v for k,v in weights.items() if k!='wire'})
        gradients = [torch.cat([g.flatten() for g in torch.autograd.grad(
            term, params, retain_graph=True)]) for term in (task, weights['wire']*losses['wire'])]
        cos = float(F.cosine_similarity(*gradients, dim=0, eps=1e-20))
        ratio = float(gradients[1].norm()/gradients[0].norm().clamp_min(1e-20))
    else:
        cos = ratio = None
    loss = combine(losses,weights)
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True))
    if obs.snr is None and any(p.grad is not None for p in net.receiver.repair.parameters()):
        raise RuntimeError('finite visit updated repair')
    opt.step()
    return dict(loss=float(loss.detach()), tasks={k:float(v.detach()) for k,v in losses.items()},
                grad=norm, cosine=cos, wire_gradient_ratio=ratio)


def run(root, out, device, seed=42, cycles=50, version=RangeJSCC.version):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    profile = profile_from(root/'output'/PROFILE)
    net = MODELS[version]().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=0.)
    layouts, valid, hashes = {}, {}, {}
    start = time.monotonic()
    for i, name in enumerate(TRAIN):
        _, _, geom, grid, order = scene_data(root, name)
        for t in range(5):
            q = tier_vector(root, grid, geom, order, min(t,3), seed + 100*i+t)
            key = f'{name}_{t}'
            digest = hashlib.sha256(q.tobytes()).hexdigest()
            if digest in hashes.values():
                raise ValueError('layout collision')
            hashes[key] = digest
            layout = build_layout(profile, grid, geom, q)
            if t<4:
                layouts[name,t] = layout
            else:
                valid[name] = layout
            print(f'{key} kept={len(layout.unit)} windows={layout.windows}', flush=True)
    schedule = make_schedule(layouts, seed, cycles)
    plan = dict(version=net.version, seed=seed, train_scenes=TRAIN, conditions_db=CONDITIONS,
                window_pages=32, layout_sha256=hashes, lr=.001, schedule=schedule,
                select='minimum validation mean xyz RMSE relative to the source box diagonal',
                validation_seeds=[seed+300000+i for i in range(10)],
                source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in Path(__file__).parent.glob('range_*.py')})
    write(out/'plan.json', plan)
    spec = [visit for visit in schedule[:40] if visit[2] is not None]
    print('Calibrating geometry and repair gradients', flush=True)
    def batch(visit, calibration=False):
        name, tier, snr, draw, window = visit
        return layouts[name,tier].observe(snr, draw+20000*int(calibration), device, window)
    weights = calibrate(net, (batch(v,True) for v in spec))
    write(out/'weights.json',weights)
    print('Weights',weights,flush=True)
    fixed, best = [], math.inf
    with ThreadPoolExecutor(max_workers=1) as executor, (out/'train.jsonl').open('w',encoding='utf8') as log:
        pending = executor.submit(batch,schedule[0])
        for step, visit in enumerate(schedule,1):
            obs = pending.result()
            if step<len(schedule):
                pending = executor.submit(batch, schedule[step])
            net.train()
            record = update(net, optimizer, obs, weights)
            elapsed = time.monotonic()-start
            log.write(json.dumps(dict(step=step,visit=visit,seconds=elapsed,**record),allow_nan=False)+'\n')
            log.flush()
            if step%50==0 or step==1:
                print(f'step {step}/{len(schedule)} loss={record["loss"]:.7g} elapsed={elapsed:.1f}s',flush=True)
            if step%200 and step!=len(schedule):
                continue
            net.eval()
            if not fixed:
                for name in TRAIN:
                    for snr in CONDITIONS:
                        draw = plan['validation_seeds'][len(fixed)]
                        fixed.append((name,valid[name].observe(snr,draw,device,baseline=True)))
            rows = [dict(scene=name,snr=sample.snr,seed=sample.seed,**sample.compare(net)) for name,sample in fixed]
            score = mean(r['N']['world_rmse']/sample.diagonal for r,(_,sample) in zip(rows,fixed))
            write(out/f'validation_{step:05d}.json',dict(score=score,rows=rows))
            for name in TRAIN:
                r = next(r for r in rows if r['scene']==name and r['snr']==10.)
                print(name,step,'10dB full RMSE P/N/raw',
                      [round(r[k]['world_rmse'],6) for k in ('P','N','raw')],flush=True)
            snapshot = dict(version=net.version, model=net.state_dict(), step=step, score=score, weights=weights)
            if score<best:
                torch.save(snapshot,out/'best.pt')
                best=score
            torch.save(snapshot,out/'latest.pt')
    write(out/'complete.json',dict(updates=len(schedule),repair_updates=len(schedule)*4//5,
          best_step=torch.load(out/'best.pt',map_location='cpu',weights_only=True)['step'],
          seconds=time.monotonic()-start))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--model', choices=tuple(MODELS), default=RangeJSCC.version)
    args = parser.parse_args()
    run(args.root,args.out,args.device,args.seed,version=args.model)
