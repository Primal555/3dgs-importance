"""冻结双分支 q1，固定每点转移量，检查方向排序收益和保护区幅度误差。"""
import argparse
from pathlib import Path
from statistics import fmean

import torch

from .direction_distill_replay import NAMES, frozen_deliveries, packet_digest, real_views, render_paths
from .direction_distillation import transfer_amount
from .directional_power import MAX_RATIO, energy, project
from .displacement_experiment import base_args
from .known_direction_replay import Delivery, invert
from .online_geometry_training import digest, read, write
from .paired_receiver import SNR, protect
from .paired_receiver_experiment import REFS, quality
from .stable_raster import stable_rasterization


PERCENT = 12


def divide(x, u):
    head = project(x, u[..., :2])
    tail = project(x, u[..., 2:])
    return head, tail, x-head-tail


def ranked_send(z, u):
    """前两方向每单位原能量的增量权重为后两方向的两倍。逐组功率上限同原方案。"""
    x, u = z.double(), u.double()
    head, tail, donor = divide(x, u)
    a, b = energy(head), energy(tail)
    moved = transfer_amount(x, u, PERCENT)
    first = torch.minimum((MAX_RATIO-1)*a, moved*2*a/(2*a+b).clamp_min(1.e-30))
    high = (1+first/a.clamp_min(1.e-30)).sqrt()
    mid = (1+(moved-first).clamp_min(0)/b.clamp_min(1.e-30)).clamp_max(MAX_RATIO).sqrt()
    low = (1-moved/energy(donor).clamp_min(1.e-30)).sqrt()
    sent = (high*head+mid*tail+low*donor).to(z.dtype)
    return sent, (1/high, 1/mid, 1/low), first, moved


def ranked_receive(obs, u):
    """先解四维合计，再解两组之间的比例。仅使用单份收包和约定的有序子空间。"""
    _, hi, lo = invert(obs, u, PERCENT)
    head, tail, donor = divide(obs.double(), u.double())
    y, v = energy(head), energy(tail)
    total = (y+v)*hi.square()
    moved = y+v-total
    # 设原前两维能量为 x，保护区总能量为 T，增量为 m。
    # y=min(MAX_RATIO*x, x+2mx/(T+x))。两条递增分支的逆取较大值。
    c = total+2*moved-y
    x = 2*y*total/(c+(c.square()+4*y*total).sqrt()).clamp_min(1.e-30)
    x = torch.maximum(x, y/MAX_RATIO)
    head_inv = (x/y.clamp_min(1.e-30)).clamp(1/MAX_RATIO, 1).sqrt()
    tail_inv = ((total-x)/v.clamp_min(1.e-30)).clamp(1/MAX_RATIO, 1).sqrt()
    return (head_inv*head+tail_inv*tail+lo*donor).to(obs.dtype)


@torch.no_grad()
def replay(z, u, noise, chunk=32768):
    base, actual = protect(z, u, PERCENT, chunk)
    keys = ('equal', 'equal_ideal', 'ranked', 'ranked_ideal', 'equal_radial_oracle')
    signals = {k: torch.empty_like(noise) for k in keys}
    signals['natural'] = z[None]+noise
    checks, totals = [], []
    for i in range(0, len(z), chunk):
        sl = slice(i, i+chunk)
        x, frame, eps = z[sl], u[sl], noise[:, sl]
        original = base.sent[sl]
        sent, gains, first, moved = ranked_send(x, frame)
        clean_hat = ranked_receive(sent, frame)
        total = energy(x.double()).clamp_min(1.e-30)
        def part(v):
            return energy(project(v.double(), frame.double()))
        checks.append(torch.stack([(energy(sent.double())/total-1).abs().max(),
                                   ((part(sent)-part(original))/total).abs().max(),
                                   (clean_hat-x).abs().max()]))
        initial = energy(project(x.double(), frame[..., :2].double()))
        old_first = energy(project(original.double(), frame[..., :2].double()))-initial
        totals.append(torch.stack([moved.sum(), old_first.sum(), first.sum()]))
        eq, _, _ = invert(original+eps, frame, PERCENT)
        ideal = x+base.select(sl).undo_noise(eps, frame)
        signals['equal'][:, sl], signals['equal_ideal'][:, sl] = eq, ideal
        signals['ranked'][:, sl] = ranked_receive(sent+eps, frame)
        # 真增益和干净投影只进入离线归因。保留信道噪声，只替换两种恢复的径向差。
        hi, mid, lo = gains
        a, b, d = divide(eps.double(), frame.double())
        signals['ranked_ideal'][:, sl] = x+(hi*a+mid*b+lo*d).to(x.dtype)
        axis = torch.nn.functional.normalize(project(x, frame), dim=-1)
        signals['equal_radial_oracle'][:, sl] = eq+((ideal-eq)*axis).sum(-1, keepdim=True)*axis
    peak = torch.stack(checks).amax(0)
    if not torch.isfinite(peak).all() or (peak > 2.e-6).any():
        raise ValueError(f'总能量、四维能量或无噪声反解检查失败 {peak.tolist()}')
    amount, old, new = torch.stack(totals).sum(0).tolist()
    return signals, dict(actual_percent=actual, old_top2_fraction=old/amount, new_top2_fraction=new/amount,
                         peak_energy_error=float(peak[0]), peak_protected_error=float(peak[1]),
                         finite_max_abs=float(peak[2]))


@torch.no_grad()
def run(args):
    old = read(args.known_run/'plan.json')
    if (old['version'] != 'q1_known_direction_v1' or old['snr_db'] != SNR
            or PERCENT not in old['target_percent'] or old['scenes'] != list(NAMES)
            or any(digest(args.teacher/key) != value for key, value in old['hashes'].items())):
        raise ValueError('双分支 q1、教师方向或归档设置不匹配')
    torch.manual_seed(old['seed'])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    plan = dict(old, version='q1_direction_rank_v1', target_percent=[PERCENT], ratio=[2, 1],
                known_run=str(args.known_run.resolve()),
                receiver='离线提供前两维和第 3、4 维子空间，按单份收包恢复。ideal 知真实增益，radial_oracle 只替换径向差')
    write(args.out/'plan.json', plan)
    rows = {}
    for _, attr, scene, tx, rx, spec, archive, directions, _ in frozen_deliveries(args, old['hashes']):
        name, z = scene.name, tx.clean.received
        prev = read(args.known_run/name/'known_direction.json')
        draws = spec['attribute_draws']
        noise = torch.stack([tx.draw(attr, seed).received-z for seed in draws])
        views = real_views(scene, spec['views'], args.device)
        if (prev['draws'] != draws or prev['views'] != [Path(c.photo_path).stem for c, _, _ in views]
                or prev['fields'] != archive['fields'] or tuple(prev['references']) != REFS):
            raise ValueError(f'{name} 视角、试次或交付口径与历史不一致')
        data = Delivery(scene, tx, rx, views, noise, packet_digest(z, noise, rx))
        signals, audit = replay(z, directions.to(z.device), noise)
        print(name, audit, flush=True)
        errors = render_paths(attr, data, signals, old['eval_chunk'])
        del signals
        scores = {k: quality(v) for k, v in errors.items()}
        key = str(PERCENT)
        for k, label in [('natural', 'natural'), ('equal', key), ('equal_ideal', 'ideal_'+key)]:
            now = torch.as_tensor(errors[k], dtype=torch.float64)
            saved = torch.as_tensor(prev['mse']['awgn'][label], dtype=torch.float64)
            audit[k+'_archive_max_db'] = float((10*(now/saved).log10()).abs().max())
        result = dict(scene=name, packet_hash=data.packet_hash, draws=draws, views=prev['views'],
                      references=REFS, uses=archive['uses'], fields=archive['fields'], audit=audit,
                      mse=errors, psnr=scores)
        write(args.out/name/'rank.json', result)
        rows[name] = scores
        print(name, 'source/photo dB', scores, flush=True)
    if set(rows) != set(NAMES):
        raise ValueError('三场景验证不完整')
    avg = {k: [fmean(r[k][i] for r in rows.values()) for i in range(len(REFS))] for k in scores}
    write(args.out/'complete.json', dict(references=REFS, scenes=rows, average=avg,
                                         peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20))
    print('三场景等权平均', avg, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for name in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'teacher', 'known-run'):
        parser.add_argument('--'+name, type=Path, required=True)
    with stable_rasterization(512*2**20):
        run(parser.parse_args())
