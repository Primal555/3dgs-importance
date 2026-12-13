"""在已完成的三档编解码器上，仅训练跨档邻域修正的采纳比例。"""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn

from .attribute_center_probe import batches, layouts, measure, prepare
from .attribute_context_layout import masked_batch, sample_layout
from .attribute_prefix_gate import PrefixGate, apply_prefixes, gate_stats
from .cli import seed_all
from .data import to_raw
from .modular_experiment import json_write
from .perceptual_objective import PerceptualImageObjective, PerceptualMultiViewRenderTask
from .position_delivery import delivered_positions
from .progressive_attribute_experiment import batch_objective, sample_blocks
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .refinement_views import RefinementViewCycle
from .render_validation import append_json
from .semantic_attribute_codec import reuse_decoder_geometry
from .stable_raster import stable_rasterization
from .training import full_scene_step


def sample_mixed(f, active, level, span, seed, pattern):
    gen = torch.Generator().manual_seed(seed)
    if pattern % 2 == 0:
        return sample_layout(f, active, level, span, gen)
    # 随机变换高档点密度，保留全部有效点。测试时的五点布局不进入训练。
    density = .1 + .6 * torch.rand(len(active), 1, generator=gen)
    high = torch.rand(active.shape, generator=gen) < density
    high[:, 0] = True
    if high.shape[1] > 1:
        high[:, 1] = False
    low = 1 if level == 2 or pattern % 4 == 1 else 2
    return torch.where(high, level, low).long() * active


def phases(parent, count):
    for row in parent['schedule']:
        if row['stage'] == 1:
            continue
        noisy, clean = row['mixed_awgn_steps'], row['mixed_finite_steps']
        if noisy % count or clean % count:
            raise ValueError('各场景的混档预算不均衡')
        yield dict(level=row['stage'], phase=row['phase'], steps=noisy+clean,
                   noisy=noisy, clean=clean, lr=1e-3 if row['phase'] == 'bootstrap' else 2e-4)


def visit_at(phase, step, count):
    visit, scene = divmod(step, count)
    clean = (visit+1)*phase['clean']//phase['steps'] > visit*phase['clean']//phase['steps']
    completed = visit*phase['clean']//phase['steps']
    pattern = completed if clean else visit-completed
    return scene, visit+1, clean, pattern


@torch.no_grad()
def inputs(model, gates, data, q, snr, clean, level, generator):
    data = masked_batch(model, data, q, local_response=True)
    xyz = delivered_positions(data[..., :3], q, model.cfg)
    y = data[..., 59:59+model.cfg.latent_dim]
    signal, gains = model.encode(y, q, snr, xyz=xyz)
    received = model.transmit(signal, snr, noiseless=clean, generator=generator)
    trace = []
    model.receive(received, gains, q, xyz, snr, noise_variance=0. if clean else 10**(-snr/10)/2,
                  prefix_trace=trace)
    item = apply_prefixes(trace, gates, train_level=level)
    power = signal.square().sum() / (model.symbol_mask(q, signal.shape[-1]).sum() / 2)
    return data, xyz, item, power


def training_step(model, gates, scene, phase, visit, clean, pattern, cameras, scales, args, seed, block_seed):
    device = next(model.parameters()).device
    level = phase['level']
    centers = torch.stack([c.camera_center for c in scene.cameras]).to(device)
    channel = torch.Generator(device=device).manual_seed(seed+30000000)
    stats, errors = [], []
    cached = {}
    model.set_scene_geometry(scene.geometry)

    def forward(f, q, index):
        # 重放只复用本步的冻结计算，重建门控、语义解码器和损失的梯度图。
        if index in cached:
            data, xyz, item, power = cached.pop(index)
        else:
            data, xyz, item, power = inputs(model, gates, f, q, args.snr, clean, level, channel)
            if not torch.is_grad_enabled():
                cached[index] = data, xyz, item, power
        y, weights = gates[str(level)](item)
        if torch.is_grad_enabled():
            stats.append(gate_stats(weights, item.eligible))
            target = data[..., 59:59+model.cfg.latent_dim][item.eligible]
            errors.append(torch.stack([(result[item.eligible]-target).square().mean(-1).sum()
                                       for result in (item.previous, item.candidate, y.detach())]))
        pred = model.semantic.decode(y, q > 0, xyz)
        return batch_objective(model, scene, data, q, cameras, scales, args,
            response_centers=centers, response_seed=seed+1000000, noiseless=clean,
            reconstruction=(pred, y, {'transmitted_power': power}))

    if phase['phase'] == 'bootstrap':
        f, active = sample_blocks(scene.blocks, scene.record['blocks_per_batch'], visit, block_seed)
        q = sample_mixed(f, active, level, scene.geometry.span, seed, pattern)
        _, loss, terms = forward(f.to(device), q.to(device), 0)
        loss.backward()
        metrics = {k: float(v.detach()) for k, v in terms.items()}
    else:
        layout = [sample_mixed(f, ids >= 0, level, scene.geometry.span, seed+100003*i, pattern)
                  for i, (f, ids) in enumerate(zip(scene.groups, scene.group_ids))]
        work = []
        for i in range(0, len(layout), 3):
            groups, tiers = scene.groups[i:i+3], layout[i:i+3]
            if all(t.shape[1] == tiers[0].shape[1] for t in tiers):
                work.append((torch.cat(groups), torch.cat(tiers)))
            else:
                work.extend(zip(groups, tiers))
        objective = PerceptualImageObjective('mse_ssim', args.ssim_weight, device)
        task = PerceptualMultiViewRenderTask(cameras, scene.reference, scene.degree, scene.white_background, objective)
        loss, metrics = full_scene_step(model, work, scene.geometry, args.snr, 'none' if clean else 'awgn',
            task, attr_weight=1., mode='replay', batch_forward=forward, batch_contexts=range(len(work)))
        if cached:
            raise RuntimeError('冻结批次未完成重放')
    total = torch.stack(stats).sum(0)
    if total[0] == 0 or not torch.isfinite(loss):
        raise RuntimeError('混档更新缺少有效接收点或损失非有限值')
    mse = (torch.stack(errors).sum(0)/total[0]).tolist()
    return dict(loss=float(loss.detach()), eligible=int(total[0]), gates=(total[1:4]/total[0]).tolist(),
                recipient_mse=dict(zip(('previous', 'candidate', 'gate'), mse)), **metrics)


def save(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def train(run, out, model, gates, parent, settings, plan, resume):
    saved = out/'checkpoints/latest.pt'
    initial = torch.load(saved, map_location='cpu', weights_only=True) if resume else None
    if initial:
        if initial['plan'] != plan:
            raise ValueError('续训的底座、预算或门控设置不一致')
        gates.load_state_dict(initial['gates'])
    scenes = [endpoint_scene(s, parent, model, out, stream_images=True)
              for s in parent['selected_scenes'] if s['role'] == 'train']
    scales = json.loads((run/'attribute_statistics.json').read_text())
    settings.local_response_weight = parent['local_response']['weight']
    finished = initial['step'] if initial else 0
    offset = 0
    for phase in plan['schedule']:
        level, name, steps = phase['level'], phase['phase'], phase['steps']
        if offset + steps <= finished:
            offset += steps
            continue
        gates.eval().requires_grad_(False)
        head = gates[str(level)].train().requires_grad_(True)
        optimizer = torch.optim.Adam(head.parameters(), lr=phase['lr'])
        start = max(0, finished-offset)
        if start:
            optimizer.load_state_dict(initial['optimizer'])
        cycles = [RefinementViewCycle(s.record['train_view_names'], settings.seed+offset, s.name, level)
                  for s in scenes]
        print('start', level, name, start, steps, flush=True)
        for local in range(steps):
            index, visit, clean, pattern = visit_at(phase, local, len(scenes))
            indices = cycles[index].next(settings.views_per_step)
            if local < start:
                continue
            scene = scenes[index]
            step = offset+local+1
            optimizer.zero_grad(set_to_none=True)
            began = time.monotonic()
            metrics = training_step(model, gates, scene, phase, visit, clean, pattern,
                [scene.cameras[i] for i in indices], scales, settings, 1900000+settings.seed+step,
                settings.seed+index*1009+level*100003)
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(),
                parent['render_stability']['render_parameter_grad_limit'], error_if_nonfinite=True)
            optimizer.step()
            record = dict(step=step, level=level, phase=name, scene=scene.name, clean=clean,
                          phase_step=local+1, pattern=pattern%4, grad_norm=float(norm),
                          seconds=time.monotonic()-began, **metrics)
            append_json(out/'loss.jsonl', record)
            if local == 0 or (local+1) % (60 if name == 'bootstrap' else 3) == 0 or local+1 == steps:
                print(step, level, name, scene.name, 'loss', round(record['loss'], 7),
                      'gates', [round(g, 4) for g in record['gates']], 'seconds', round(record['seconds'], 2),
                      flush=True)
            if local == 0 or (local+1) % (300 if name == 'bootstrap' else 12) == 0 or local+1 == steps:
                state = dict(plan=plan, gates=gates.state_dict(), step=step, optimizer=optimizer.state_dict())
                if local+1 == steps:
                    save(out/f'checkpoints/q{level}_{name}.pt', state)
                save(saved, state)
        offset += steps
        if model.identity() != plan['codec_id']:
            raise RuntimeError('冻结底座参数发生变化')
    save(out/'checkpoints/final.pt', dict(plan=plan, gates=gates.state_dict(), step=offset))


@torch.no_grad()
def compare_batch(model, gates, scene, batch, layout, snr, clean, generator):
    dev = next(model.parameters()).device
    xyz, mix = [torch.cat([e[i] for e in batch]).to(dev) for i in (0, 1)]
    key = '32' if layout == '32' else '31'
    z, scales = [torch.cat([e[2][key][i] for e in batch]).to(dev) for i in (0, 1)]
    noise = torch.cat([model.transmit(torch.zeros_like(e[2][key][0], device=dev), snr, noiseless=clean,
                                      generator=generator) for e in batch])
    q = layouts(mix)[layout]
    level = int(q.max())
    trace, stats = [], {}
    old, _ = model.receive((z+noise)[..., :model.prefix_widths[level]], scales[:, :level], q, xyz, snr,
                            noise_variance=0. if clean else 10**(-snr/10)/2, prefix_trace=trace)
    if not torch.equal(trace[-1][0], old):
        raise ValueError('存在未纳入前缀试验的额外接收端处理')
    hold, learned = apply_prefixes(trace, gates, stats=stats)
    decoded = {}
    with reuse_decoder_geometry(model.semantic):
        for name, y in [('original', old), ('hold', hold), ('gate', learned)]:
            raw = model.semantic.decode(y, q > 0, xyz)
            decoded[name] = to_raw(raw[q > 0], scene.geometry, model).cpu()
    return decoded, stats


@torch.no_grad()
def evaluate(model, gates, scene, settings, out, reference):
    model.set_scene_geometry(scene.geometry)
    entries, accounts = prepare(model, scene, settings.snr)
    folder = out/'evaluation'/scene.name
    json_write(folder/'accounting.json', accounts)
    photos = [cam.original_image[:3].cpu() for cam in scene.test_cameras]
    if reference:
        ledger = json.loads((reference/'accounting.json').read_text())
        for key in accounts:
            if (accounts[key]['tier_sha256'] != ledger[key]['tier_sha256'] or
                    accounts[key]['accounting'] != ledger[key]['accounting']):
                raise ValueError('分档或费用与上轮出现偏差')
    for layout in ('31', '21', '32'):
        for index in range(settings.trials+1):
            clean = index == settings.trials
            tag = 'finite_noiseless_0' if clean else f'awgn_{index}'
            target = folder/layout/(tag+'.json')
            if target.exists():
                continue
            seed = settings.seed+1000+(0 if clean else index)
            rng = torch.Generator(device='cuda').manual_seed(seed)
            buffers, counts, first = {}, {}, 0
            for batch in batches(entries):
                part, stats = compare_batch(model, gates, scene, batch, layout, settings.snr, clean, rng)
                if not buffers:
                    buffers = {key: torch.empty_like(scene.raw) for key in part}
                end = first + len(part['original'])
                for key, v in part.items():
                    buffers[key][first:end].copy_(v)
                first = end
                for key, v in stats.items():
                    counts[key] = counts.get(key, 0) + v
            if first != len(scene.raw):
                raise ValueError('解码点数与源场景不符')
            metrics = {key: measure(raw, scene, photos) for key, raw in buffers.items()}
            del buffers
            error = None
            if reference:
                archive = json.loads((reference/(tag+'.json')).read_text())
                pairs = list(zip(archive['metrics'][layout]['views'], metrics['original']['views'], strict=True))
                error = max(abs(a[k]-b[k]) for a,b in pairs for k in ('source_psnr','photo_psnr'))
                if seed != archive['seed'] or any(a['view'] != b['view'] for a,b in pairs) or error > .005:
                    raise ValueError(f'历史测试不一致 {error} dB')
            summary = {k:dict(points=int(v[0]), mean=(v[1:4]/v[0]).tolist(),
                         reject=(v[4:7]/v[0]).tolist(), accept=(v[7:]/v[0]).tolist())
                       for k,v in counts.items() if v[0] > 0}
            json_write(target, dict(seed=seed, archive_max_db=error, gates=summary, metrics=metrics))
            print(scene.name, layout, tag, {k:round(v['source_psnr'],5) for k,v in metrics.items()}, flush=True)


def main(run, out, reference=None, resume=False):
    model, parent, settings, identity = load_endpoint(run)
    if (not model.layer_config.attribute_context or not model.layer_config.wire_repair or
            bool(model.neighbor_enabled) or model.q1_receiver is not None or model.layer_config.q2_proxy_samples):
        raise ValueError('需要三档属性邻域和码字修复底座')
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    model.cuda().eval().requires_grad_(False)
    gates = nn.ModuleDict({str(i): PrefixGate() for i in (2,3)}).cuda()
    names = [s['name'] for s in parent['selected_scenes'] if s['role'] == 'train']
    plan = dict(version=1, codec_id=identity, source=str(run.resolve()), scenes=names, seed=settings.seed,
        snr=settings.snr, trials=settings.trials, schedule=list(phases(parent, len(names))),
        groups=['geometry_opacity','dc','sh'], parameters=sum(p.numel() for p in gates.parameters()),
        reliable_xyz16=True, side_accounting='serialized reference, no retransmission',
        reference=str(reference.resolve()) if reference else None)
    out.mkdir(exist_ok=resume, parents=True)
    if resume and json.loads((out/'plan.json').read_text()) != plan:
        raise ValueError('计划不匹配')
    if not resume:
        json_write(out/'plan.json', plan)
    print('plan', plan, flush=True)
    with stable_rasterization(parent['render_stability']['bin_budget_bytes']):
        train(run, out, model, gates, parent, settings, plan, resume)
        gates.eval().requires_grad_(False)
        for spec in parent['selected_scenes']:
            scene = endpoint_scene(spec, parent, model, out, stream_images=True)
            folder = reference/scene.name if reference else None
            evaluate(model, gates, scene, settings, out, folder)
            del scene
    json_write(out/'complete.json', dict(status='complete', plan=plan))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reference', type=Path, help='上轮等预算测试中按场景名组织的原始结果')
    p.add_argument('--resume', action='store_true')
    main(**vars(p.parse_args()))
