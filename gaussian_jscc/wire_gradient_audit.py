"""只读回放带噪渲染训练，测量当档邻域码字修复参数收到的各项梯度。"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from . import progressive_attribute_experiment as training
from .displacement_evaluation import restore_attribute_state
from .progressive_attribute_channel import configure_stage, state_digest
from .progressive_attribute_snr_check import endpoint_scene
from .stable_raster import stable_rasterization


def flatten(parts):
    return torch.cat([v.detach().reshape(-1) for v in parts])


def compare(wire, other):
    a, b = wire.norm(), other.norm()
    if not b:
        return dict(norm=0., ratio=None, cosine=None, projection=None)
    dot = torch.dot(wire, other)
    return dict(norm=float(b), ratio=float(a/b), cosine=float(dot/(a*b)) if a else None,
                projection=float(dot/b.square()))


def adam_direction(optimizer, parameters, grad, clip):
    """按存档中的 Adam 矩估算下一步下降方向，保持模型、矩与步数不变。"""
    group, = optimizer.param_groups
    if any(group.get(key) for key in ('amsgrad', 'weight_decay', 'maximize')):
        raise ValueError('仅支持项目的普通 Adam')
    b1, b2 = group['betas']
    states = [optimizer.state[p] for p in parameters]
    if not all('step' in s for s in states):
        raise ValueError('缺少邻域修复参数的 Adam 状态')
    steps = {int(s['step']) for s in states}
    if len(steps) != 1:
        raise ValueError('修复头的优化器步数不一致')
    step = steps.pop()+1
    m, v = (flatten(s[k] for s in states).double() for k in ('exp_avg', 'exp_avg_sq'))
    g = grad*clip
    m = (b1*m + (1-b1)*g)/(1-b1**step)
    v = (b2*v + (1-b2)*g.square())/(1-b2**step)
    return group['lr'] * m/(v.sqrt()+group['eps'])


def report(optimizer, params, components, limit):
    # 实际训练梯度包含全部损失。只取当前段邻域头，保留其他参数用于重算全局裁剪。
    full = flatten(p.grad for p in params).double()
    pieces = {k: v.double() for k, v in components.items()}
    wire = pieces['wire']
    pieces['render'] = full - sum(pieces.values())
    pieces['aux_without_wire'] = pieces['latent'] + pieces['attributes'] + pieces['local_response']
    pieces['main'] = full-wire
    if not torch.isfinite(torch.stack(list(pieces.values()))).all():
        raise FloatingPointError('梯度含非有限值')
    ids = {id(p) for p in params}
    others = [p.grad for p in optimizer.param_groups[0]['params'] if p.grad is not None and id(p) not in ids]
    energy = sum((g.norm().double().square() for g in others), full.new_zeros(()))
    def norm(g):
        return float((energy+g.square().sum()).sqrt())
    def step(g):
        return adam_direction(optimizer, params, g, min(1., limit/(norm(g)+1.e-6)))
    current, removed = step(full), step(pieces['main'])
    # 对比同一个时刻、同一历史动量。正值表示拿掉码字梯度后沿该目标下降得更多。
    diff = removed-current
    return dict(wire_norm=float(wire.norm()), all_parameter_norm=norm(full),
                without_wire_parameter_norm=norm(pieces['main']), clip_limit=limit,
                against={k: compare(wire, v) for k, v in pieces.items() if k != 'wire'},
                adam_step_change=float(diff.norm()/current.norm()) if current.norm() else None,
                adam_removal={k: dict(current_descent=float(torch.dot(g, current)),
                                      removed_descent=float(torch.dot(g, removed)),
                                      relative_projection=float(torch.dot(g, diff)/(g.norm()*current.norm()))
                                      if g.norm() and current.norm() else None)
                              for k, g in pieces.items() if k in ('render', 'main')})


def probe(model, optimizer, tier, scene, batches, layouts, cameras, args, scales, seed, limit):
    """复用训练的分块重放和完整渲染反传，同一步分开读出辅助梯度。"""
    training.seed_all(seed)
    model.train()
    model.set_scene_geometry(scene.geometry)
    optimizer.zero_grad(set_to_none=True)
    params = tuple(model.wire_repair.layers[tier-1].context.parameters())
    device = params[0].device
    centers = torch.stack([c.camera_center for c in scene.cameras]).to(device)
    count = sum(int((q > 0).sum()) for q in layouts)
    objective = training.PerceptualImageObjective('mse_ssim', args.ssim_weight, device)
    task = training.PerceptualMultiViewRenderTask(cameras, scene.reference, scene.degree,
                                                 scene.white_background, objective)
    totals = {}
    weights = dict(wire=model.wire_weight, latent=args.latent_weight, attributes=args.attribute_weight,
                   local_response=args.local_response_weight)

    def forward(data, q):
        raw, auxiliary, terms = training.batch_objective(
            model, scene, data, q, cameras, scales, args, response_centers=centers, response_seed=seed+900001)
        if torch.is_grad_enabled():
            for key, weight in weights.items():
                loss = terms['wire_mse' if key == 'wire' else key]
                grad = torch.autograd.grad(loss, params, retain_graph=True)
                part = flatten(grad) * (weight*len(raw)/count)
                totals[key] = totals.get(key, 0.) + part
        return raw, auxiliary, terms

    _, metrics = training.full_scene_step(model, list(zip(batches, layouts, strict=True)), scene.geometry,
        args.snr, 'awgn', task, attr_weight=1., mode='replay', profile=True,
        **training.render_geometry_batches(model.semantic, scene, forward))
    if metrics['retained_gaussians'] != count:
        raise RuntimeError('梯度归约的有效点数与渲染点数不符')
    return dict(report(optimizer, params, totals, limit), metrics=metrics, weights=weights,
                seed=seed, cameras=[str(c.image_name) for c in cameras])


def restore(path, device):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    plan, progress = saved['plan'], saved['progress']
    phase = plan['schedule'][progress['phase_index']]
    tier = phase['stage']
    if (phase['phase'] != 'render' or tier not in (1, 2, 3) or not saved['optimizer']
            or 'noise_render_feedback' in plan or plan['settings']['snr'] != 10.
            or not plan['channel'].get('attribute_context') or not plan['channel'].get('wire_repair')):
        raise ValueError('需要保留 Adam 状态的三档常规渲染阶段存档')
    attr = restore_attribute_state(saved, plan['scene_records'], device)
    if state_digest(attr.semantic.state_dict()) != plan['semantic_slot']['state_sha256']:
        raise ValueError('语义权重与底座不一致')
    opt = configure_stage(attr, tier, phase['lr'])
    opt.load_state_dict(saved['optimizer'])
    attr.wire_weight = progress['wire_calibration'][str(tier)]['weight']
    meta = dict(checkpoint=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                tier=tier, step=progress['step'], render_step=progress['phase_step'],
                architecture=plan['channel'], wire_weight=attr.wire_weight)
    return attr, opt, plan, saved['loss_scales'], meta


def run(args):
    device = torch.device('cuda', 0)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.set_num_threads(3)
    cases = [restore(path, device) for path in args.checkpoint]
    base = cases[0][2]
    if any(not training._same_q1_inputs(base, plan) or scales != cases[0][3]
           for _, _, plan, scales, _ in cases):
        raise ValueError('场景、语义或训练设置不匹配')
    settings = argparse.Namespace(**base['settings'], grouped_attribute_supervision=False,
                                  local_response_weight=base['local_response']['weight'])
    names = [s['name'] for s in base['selected_scenes'] if s['role'] == 'train']
    locations = {s['name']: s for s in training.manifest(args.manifest)}
    plan = dict(cases=[c[-1] for c in cases], seed=args.seed, scenes=names,
                draws=args.draws, mixed=args.mixed, views=settings.views_per_step,
                target='active wire repair context parameters only, all trainable parameters for clipping',
                condition='training views, 10 dB AWGN, XYZ16, transmitted block gains, training masks',
                adam='one hypothetical step with the same optimizer history, no parameter updates')
    directory = args.out
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'plan.json').exists() and json.loads((directory/'plan.json').read_text()) != plan:
        raise ValueError('输出目录与检查计划不匹配')
    training.json_write(directory/'plan.json', plan)
    results = []
    with stable_rasterization(base['render_stability']['bin_budget_bytes']):
        for index, name in enumerate(names):
            if locations[name]['role'] != 'train':
                raise ValueError('只用训练场景')
            print('Loading', name, flush=True)
            scene = endpoint_scene(locations[name], base, cases[0][0], directory, stream_images=True)
            cache = training.cache_scene(cases[0][0], scene, local_response=True)
            for draw in range(args.draws+int(args.mixed)):
                seed = args.seed + index*10007 + draw*107
                mixed = draw == args.draws
                cameras = random.Random(seed).sample(scene.cameras, settings.views_per_step)
                for case, (model, opt, config, scales, meta) in enumerate(cases):
                    path = directory/f'{name}_{case}_{draw}.json'
                    tier = meta['tier']
                    if path.exists():
                        results.append(json.loads(path.read_text()))
                        continue
                    then = time.perf_counter()
                    batches = cache['training_batches']
                    model.set_scene_geometry(scene.geometry)
                    if mixed:
                        layouts = training.scene_layout(scene, tier, seed)
                        batches = [training.masked_batch(model, b, q, local_response=True)
                                   for b, q in zip(batches, layouts, strict=True)]
                    else:
                        layouts = training.layout_for(scene, tier, seed, layers=3)
                    row = probe(model, opt, tier, scene, batches, layouts, cameras, settings, scales,
                                seed, config['render_stability']['render_parameter_grad_limit'])
                    row.update(scene=name, case=case, mixed=mixed, draw=draw, tier=tier, seconds=time.perf_counter()-then)
                    training.json_write(path, row)
                    results.append(row)
                    print(name, 'q'+str(tier), draw, 'render cosine %.4g ratio %.4g step change %.4g seconds %.1f' %
                          (row['against']['render']['cosine'], row['against']['render']['ratio'],
                           row['adam_step_change'], row['seconds']), flush=True)
                    del batches
            del scene, cache
    training.json_write(directory/'complete.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, nargs='+', required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=2)
    parser.add_argument('--seed', type=int, default=207321)
    parser.add_argument('--mixed', action='store_true')
    parser.add_argument('--memory-fraction', type=float, default=.22)
    run(parser.parse_args())
