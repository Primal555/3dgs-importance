"""用实际坐标、增益及属性收包，配对评估 q1 和保留点布局。"""
from contextlib import nullcontext
from dataclasses import replace

import torch

from .attribute_context_layout import scene_layout
from .codeword_sensitivity import estimate, leading
from .context_allocation_cost import AllocationUses
from .context_keep import original_order
from .context_wire_calibration import Transmission
from .context_wire_experiment import receive
from .direction_distillation import frame_statistics
from .directional_power import energy, project
from .online_geometry_scene import BLOCK, decoded_scene
from .online_geometry_training import read, write
from .position_delivery import delivered_positions
from .q1_direction_link import SNR, source_scene
from .q1_symbol_layout import ARMS, energy_stats, START
from .q1_sensitivity_replay import variants
from .spatial_protection import render_errors


def summarize(errors):
    """按视角、配对试次先取 PSNR 再平均。正 gap 表示属性噪声带来损失。"""
    values = torch.as_tensor(errors, dtype=torch.float64)
    if (values.ndim != 4 or values.shape[2:] != (2, 2) or not values.numel()
            or not torch.isfinite(values).all() or (values <= 0).any()):
        raise ValueError('需要每试次、每相机、两种属性信道和两个参照的有效 MSE')
    psnr = -10*values.log10()
    result = {}
    for i, key in enumerate(('source', 'photo')):
        trials = psnr[..., i].mean(1)
        finite, awgn = trials.mean(0).tolist()
        result[key] = dict(finite=finite, awgn=awgn, gap=finite-awgn,
                           trial_finite_awgn=trials.tolist())
    return result


@torch.no_grad()
def direction_audit(model, scene, source, tx, rx, cache, chunk, seed, reference=None):
    """在最终存档上用独立噪声测量方向覆盖率和能量转移。"""
    pilots = scene.cameras[:16]
    if not pilots or model.training:
        raise ValueError('离线方向诊断仅使用训练场景及冻结的最终模型')
    draws = [seed+8192*i for i in range(4)]
    gram = estimate(model, reference if reference is not None else tx, rx, source, pilots,
                    draws, 4, chunk, seed+1, 'q1 direction audit')
    ref = leading(gram)[..., :4].contiguous()
    valid = gram.diagonal(dim1=-2, dim2=-1).sum(-1) > 0
    device = model.attr_mean.device
    model.set_scene_geometry(scene.geometry)
    bases = []
    before = after = total = 0.
    peak = 0.
    offset = 0
    for start in range(0, len(cache), chunk):
        data = cache[start:start+chunk].to(device)
        count = min(len(data)*BLOCK, len(scene.raw)-offset)
        live = torch.arange(len(data)*BLOCK, device=device).view(len(data), BLOCK) < count
        q = live.long()
        xyz = delivered_positions(data[..., :3], q, model.cfg)
        details = {}
        z, _ = model.encode(data[..., 59:59+model.cfg.latent_dim], q, SNR, xyz=xyz,
                            encoding_details=details, source_attributes=data[..., 3:59])
        original = details['unprotected'][live].double()
        sent = z[live].double()
        sl = slice(offset, offset+count)
        peak = max(peak, float((sent-tx.clean.received[sl]).abs().max()))
        bases.append(details['direction_basis'][live])
        v = ref[sl].to(sent)
        mask = valid[sl].to(device)
        before += energy(project(original, v))[mask].sum()
        after += energy(project(sent, v))[mask].sum()
        total += energy(original)[mask].sum()
        offset += count
    if offset != len(scene.raw) or not torch.isfinite(total) or total <= 0:
        raise ValueError('最终敏感度审计点数或能量无效')
    stats = frame_statistics(torch.cat(bases), ref.to(device), valid.to(device), gram)
    return dict(reference='off' if reference is not None else 'learned',
                measured_overlap=stats['teacher_overlap'], pair_overlap=stats['pair_overlap'],
                measured_coverage=stats['validation_coverage'], responsive=stats['supervised'],
                sensitive_energy_change_percent=float(100*(after-before)/total),
                replay_max_abs=peak, views=[str(cam.image_name) for cam in pilots], draws=draws)


@torch.no_grad()
def evaluate(model, geometry, scene, args, folder, *, test, mixed, index, cache=None):
    """同一份坐标和增益上仅切换属性噪声。每个试次重新交付整场坐标。"""
    folder.mkdir(parents=True, exist_ok=True)
    layout = 'retention' if mixed else 'q1'
    path = folder/f'{scene.name}_{layout}.json'
    if path.exists():
        return read(path)
    model.eval()
    source = source_scene(scene)
    cameras = scene.test_cameras if test else scene.val_cameras
    if not cameras or (scene.spec['role'] == 'heldout' and not test):
        raise ValueError('留出场景只在固定末步测试')
    seed = (850000000 if test else 810000000) + index*100000 + (50000 if mixed else 0) + args.seed
    if mixed:
        mask = torch.cat([q.flatten() for q in scene_layout(scene, 1, seed)])
        labels = original_order(source, mask)
    else:
        labels = torch.ones(len(scene.raw), dtype=torch.long)
    fields = AllocationUses(source, labels, 1).fields
    batch = scene.record['blocks_per_batch']
    paired = model.layer_config.q1_render_sensitivity
    captured = []
    route = (model.direction_sender.route(capture=lambda *parts: captured.append(parts))
             if paired else nullcontext())
    with route:
        tx = Transmission(model, source, labels, batch, args.eval_blocks)
    alternatives, audit = variants(tx, captured, seed+30000000) if paired else ({}, None)
    if fields['attributes'] != 8*len(tx.clean.tiers):
        raise ValueError('q1 交付的复符号数与实际保留点数不一致')
    errors = {key: [] for key in ('learned', *alternatives)}
    layout_run = model.layer_config.q1_layout in ARMS
    inspect = (layout_run and not mixed and not test and
               (cache is not None or folder.name in (f'{START:06}', '018000')))
    effect = {}
    powers, draws = [], []
    for trial in range(args.trials):
        draw = seed+trial*1024
        packet, rx = receive(geometry, model, source, tx, draw, fields)
        if inspect and trial == 0:
            # 只作接收端消融。坐标、增益、噪声和实际已发的符号数保持一致。
            for label, cut in [('front', slice(0, 4)), ('back', slice(-4, None))]:
                observed = packet.received.clone()
                observed[:, cut] = 0.
                points = decoded_scene(model, replace(packet, received=observed), rx, args.eval_blocks)
                device = points.device
                views = ((c, scene.reference.get(c, device), c.original_image[:3].to(device))
                         for c in cameras)
                effect[label] = render_errors((points,), source, views)[:, 0].tolist()
                del observed, points
        # 只接收一次几何和增益，四路按相同原始槽位及种子生成同一份 AWGN。
        for key, path_tx in [('learned', tx), *alternatives.items()]:
            observed = packet if key == 'learned' else path_tx.draw(model, draw)
            finite = decoded_scene(model, path_tx.clean, replace(rx, power=0.), args.eval_blocks)
            noisy = decoded_scene(model, observed, rx, args.eval_blocks)
            points = (finite, noisy)
            device = finite.device
            del finite, noisy, observed
            views = ((c, scene.reference.get(c, device), c.original_image[:3].to(device))
                     for c in cameras)
            errors[key].append(render_errors(points, source, views).tolist())
            del points
        powers.append(float(rx.power))
        draws.append(draw)
        del packet
    result = dict(scene=scene.name, layout=layout, split='test' if test else 'validation',
                  views=[str(c.image_name) for c in cameras], draws=draws, estimated_power=powers,
                  fields=fields, uses=sum(fields.values()), per_trial_view_mse=errors['learned'],
                  **summarize(errors['learned']))
    if layout_run:
        result['energy'] = energy_stats(tx.clean.received, tx.ids.long()//BLOCK)
        if inspect:
            ref = torch.as_tensor(errors['learned'][0], dtype=torch.float64)[:, 1]
            result['erase_two'] = dict(draw=draws[0], drop_db={
                k: (10*(torch.as_tensor(v, dtype=ref.dtype)/ref).log10()).mean(0).tolist()
                for k, v in effect.items()}, mse=effect)
    if paired:
        result['protection_audit'] = audit
        result['paired'] = {}
        for key in alternatives:
            scores = summarize(errors[key])
            delta = {ref: {name: result[ref][name]-scores[ref][name] for name in ('awgn', 'finite', 'gap')}
                     for ref in ('source', 'photo')}
            result['paired'][key] = dict(**scores, learned_minus_variant=delta, uses=result['uses'])
        result['paired_per_trial_view_mse'] = {k: errors[k] for k in alternatives}
        print(f"{scene.name} {layout} photo AWGN learned minus " +
              ' '.join(f"{k}={v['learned_minus_variant']['photo']['awgn']:+.4f}"
                       for k, v in result['paired'].items()), flush=True)
    if cache is not None and not mixed and model.direction_sender is not None:
        result['directions'] = direction_audit(model, scene, source, tx, rx, cache,
                                               args.probe_blocks if paired else args.eval_blocks,
                                               seed+20000000, alternatives.get('off'))
    write(path, result)
    print(f"{scene.name} {layout} {result['split']} AWGN "
          f"{result['source']['awgn']:.4f}/{result['photo']['awgn']:.4f} dB "
          f"gap {result['source']['gap']:.4f}/{result['photo']['gap']:.4f} dB, "
          f"{result['uses']} 复信道使用/次", flush=True)
    return result


def compare(base, protected):
    if set(base) != set(protected) or not base:
        raise ValueError('两组测试场景或布局不同')
    diffs = {}
    for name, a in base.items():
        b = protected[name]
        if any(a[k] != b[k] for k in ('scene', 'layout', 'split', 'fields', 'uses', 'views', 'draws')):
            raise ValueError(f'{name} 对照条件不一致')
        diffs[name] = {ref: {k: b[ref][k]-a[ref][k] for k in ('finite', 'awgn', 'gap')}
                       for ref in ('source', 'photo')}
    return diffs
