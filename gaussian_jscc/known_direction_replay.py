"""冻结双分支 q1。接收端已知保护子空间和约定比例，从单份收包反推缩放。"""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import fmean

import torch

from .direction_distill_replay import NAMES, frozen_deliveries, packet_digest, real_views, render_paths
from .directional_power import DONOR_FLOOR, MAX_RATIO, energy, project
from .displacement_experiment import base_args
from .online_geometry_training import digest, read, write
from .paired_receiver import SNR, protect
from .paired_receiver_experiment import REFS, measured
from .spatial_protection import SCAN_PERCENT
from .stable_raster import stable_rasterization


def invert(observation, basis, percent):
    """逐点反解。仅适用于 transfer_amount 的独立限幅，跨方案共用转移量时不成立。"""
    if not 0 <= percent <= 100:
        raise ValueError('功率转移比例超出范围')
    y = observation.double()
    part = project(y, basis.double())
    other = y-part
    a, b = energy(part), energy(other)
    # 发送前的保护能量占比为 p，发送后 q=min(p+r, MAX_RATIO*p, 1-DONOR_FLOOR*(1-p))。
    # 对三个分支分别反解再取最大，等价于以下按收包能量求最小转移量。
    moved = torch.minimum((a+b)*(percent/100), torch.minimum(
        (1-1/MAX_RATIO)*a, (1/DONOR_FLOOR-1)*b))
    moved = moved.masked_fill(moved < 1.e-12*(a+b), 0.)
    hi = (1-moved/a.clamp_min(1.e-30)).sqrt()
    lo = (1+moved/b.clamp_min(1.e-30)).sqrt()
    return (hi*part+lo*other).to(observation.dtype), hi, lo


@torch.no_grad()
def reconstruct(clean, basis, noise, percent, wave, chunk=32768):
    out = clean.new_empty((len(noise)+1, *clean.shape))
    metrics = []
    for start in range(0, len(clean), chunk):
        sl = slice(start, start+chunk)
        z, u, eps = clean[sl], basis[sl], noise[:, sl]
        sent = wave.sent[sl]
        # 试次独立。真增益仅在输出确定后用于统计误差。
        obs = torch.cat((sent[None], sent[None]+eps))
        recovered, hi, lo = invert(obs, u, percent)
        out[:, sl] = recovered
        err = recovered[1:]-z
        before, after = project(eps, u), project(err, u)
        # 区分沿干净投影方向的误差和正交误差，判断估幅影响。
        axis = torch.nn.functional.normalize(project(z, u), dim=-1)
        metrics.append(torch.stack([x.double().square().sum() for x in (
            eps, err, before, after, (before*axis).sum(-1), (after*axis).sum(-1),
            hi[1:]-wave.high_inv[sl], lo[1:]-wave.low_inv[sl])]))
    total, restored, a, b, radial, shifted, hi_err, lo_err = torch.stack(metrics).sum(0).tolist()
    count = len(noise)*len(clean)
    finite = out[0]-clean
    if not torch.isfinite(out).all() or not torch.allclose(out[0], clean, rtol=2.e-6, atol=2.e-6):
        raise ValueError('单份收包反推出现非有限值或有限无噪声还原不一致')
    return out, dict(finite_max_abs=float(finite.abs().max()),
                     finite_relative_error=float(finite.square().sum()/clean.square().sum()),
                     overall_error_ratio=restored/total, sensitive_error_ratio=b/a,
                     radial_error_ratio=shifted/radial, orthogonal_error_ratio=(b-shifted)/(a-radial),
                     high_inverse_rmse=(hi_err/count)**.5, low_inverse_rmse=(lo_err/count)**.5)


@dataclass
class Delivery:
    scene: object
    tx: object
    rx: object
    views: list
    noise: torch.Tensor
    packet_hash: str


@torch.no_grad()
def evaluate(args, attr, scene, tx, rx, spec, archive, directions):
    name = scene.name
    z = tx.clean.received
    draws = spec['attribute_draws']
    eps = torch.stack([tx.draw(attr, seed).received-z for seed in draws])
    views = real_views(scene, spec['views'], args.device)
    data = Delivery(scene, tx, rx, views, eps, packet_digest(z, eps, rx))
    ref = read(args.paired_run/name/'reference.json')
    same = ref['packet_hash'] == data.packet_hash
    print(name, '收包哈希与历史一致', same, '同时回放原始与已知增益参照', flush=True)
    if (ref['draws'] != draws or ref['views'] != [Path(c.photo_path).stem for c, _, _ in views]
            or ref['fields'] != archive['fields'] or ref['uses'] != archive['uses']
            or tuple(ref['references']) != REFS or not tx.clean.tiers.eq(1).all()):
        raise ValueError(f'{name} 验证条件与配对接收端归档不一致')
    u = directions.to(z.device)
    signal, finite, noisy = {}, {'natural': z[None]}, {'natural': z[None]+eps}
    for pct in SCAN_PERCENT:
        k = str(pct)
        wave, actual = protect(z, u, pct)
        out, signal[k] = reconstruct(z, u, eps, pct, wave)
        signal[k]['actual_percent'] = actual
        if abs(actual-ref['transfer'][k]) > 1.e-5:
            raise ValueError(f'{name} 实际转移比例与归档不一致')
        finite[k], noisy[k] = out[:1], out[1:]
        # 仅理想参照使用真实缩放，与 paired_receiver_experiment.replay 一致。
        noisy['ideal_'+k] = z[None]+wave.undo_noise(eps, u)
        print(name, k, signal[k], flush=True)
    fixed = replace(data, rx=replace(rx, power=0.), noise=eps[:1])
    clean_mse = render_paths(attr, fixed, finite, args.eval_chunk*2)
    awgn_mse = render_paths(attr, data, noisy, args.eval_chunk)
    baseline = dict(natural=awgn_mse['natural'], finite=clean_mse['natural'])
    # 只在本次同一批实际收包内作差。逐视角核对归档，记录跨次重放偏差。
    drift = {}
    for k, current in {**baseline, **{k: awgn_mse['ideal_'+k] for k in signal}}.items():
        old = torch.as_tensor(ref['mse'][k], dtype=torch.float64)
        now = torch.as_tensor(current, dtype=torch.float64)
        if old.shape != now.shape:
            raise ValueError(f'{name} 视角、试次或参考图不一致')
        drift[k] = float((10*(old/now).log10()).abs().max())
    print(name, '历史逐视角最大偏差 dB', drift, flush=True)
    scores = {}
    for k in signal:
        scores[k] = measured(awgn_mse[k], clean_mse[k], baseline)
        ideal = measured(awgn_mse['ideal_'+k], clean_mse['natural'], baseline)
        for key in REFS:
            scores[k][key]['ideal_delta_db'] = ideal[key]['delta_db']
        print(name, k, scores[k], flush=True)
    result = dict(scene=name, packet_hash=data.packet_hash, draws=draws, views=ref['views'],
                  same_packet_as_archive=same, archive_max_abs_db=drift,
                  references=REFS, uses=ref['uses'], fields=ref['fields'], signal=signal,
                  mse=dict(finite=clean_mse, awgn=awgn_mse), scores=scores)
    write(args.out/name/'known_direction.json', result)
    return scores


def run(args):
    old = read(args.paired_run/'plan.json')
    if (old['version'] != 'q1_paired_receiver_v1' or old['snr_db'] != SNR
            or old['target_percent'] != list(SCAN_PERCENT) or old['scenes'] != list(NAMES)
            or any(digest(args.teacher/key) != value for key, value in old['hashes'].items())):
        raise ValueError('双分支 q1、教师方向或归档设置不匹配')
    args.eval_chunk = read(args.paired_run/'complete.json')['eval_chunk']
    args.out.mkdir(parents=True, exist_ok=True)
    plan = dict(version='q1_known_direction_v1', paired_run=str(args.paired_run.resolve()),
                hashes=old['hashes'], snr_db=SNR, seed=old['seed'], eval_chunk=args.eval_chunk,
                scenes=list(NAMES), target_percent=list(SCAN_PERCENT),
                receiver='单份收包、真实保护子空间、目标比例，直接按收包能量反推',
                cost='沿用归档的每次交付复信道使用次数，真实方向由离线诊断提供，未传输')
    write(args.out/'plan.json', plan)
    torch.set_num_threads(4)
    torch.manual_seed(plan['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for _, attr, scene, tx, rx, spec, archive, directions, _ in frozen_deliveries(args, old['hashes']):
        rows.append(evaluate(args, attr, scene, tx, rx, spec, archive, directions))
    if len(rows) != len(NAMES):
        raise ValueError('未完成三个场景的配对验证')
    avg = {}
    for k in rows[0]:
        avg[k] = {}
        for key in REFS:
            row = {f: fmean(s[k][key][f] for s in rows) for f in rows[0][k][key]}
            ideal = row['ideal_delta_db']
            row['retained_fraction'] = row['delta_db']/ideal if ideal > 0 else None
            avg[k][key] = row
    write(args.out/'complete.json', dict(average=avg, peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20))
    print('三场景等权平均', avg, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for name in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'teacher', 'paired-run'):
        parser.add_argument('--'+name, type=Path, required=True)
    with stable_rasterization(512*2**20):
        run(parser.parse_args())
