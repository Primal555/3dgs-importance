"""从相同 q2 检查点配对训练两个收发模块。只在发送端改变邻居残差的可见性。"""
import argparse
import copy
import json
from pathlib import Path
import time

import torch

from .attribute_context_layout import masked_batch
from .attribute_prefix_experiment import phases, sample_mixed, save, visit_at
from .attribute_residual_sharing import ARMS, SharingCodec
from .attribute_sharing_evaluation import evaluate, summarize
from .cli import seed_all
from .modular_config import ModularCodecConfig
from .modular_experiment import json_write
from .perceptual_objective import PerceptualImageObjective, PerceptualMultiViewRenderTask
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, THREE_RATES, frozen_digest
from .progressive_attribute_experiment import batch_objective, sample_blocks
from .progressive_attribute_snr_check import endpoint_scene
from .refinement_views import RefinementViewCycle
from .render_validation import append_json
from .semantic_attribute_codec import SemanticAttributeCodec
from .stable_raster import stable_rasterization
from .training import full_scene_step


def load_models(run):
    ck = torch.load(run/'checkpoints/layer_02.pt', map_location='cpu', weights_only=True)
    parent = ck['plan']
    settings = argparse.Namespace(**parent['settings'])
    settings.local_response_weight = parent['local_response']['weight']
    slot = parent['semantic_slot']
    cfg = LayerConfig(**parent['channel'])
    before = [p for p in parent['schedule'] if p['stage'] <= 2]
    if (cfg.rates != THREE_RATES or settings.snr != 10 or before[-1]['phase'] != 'render'
            or ck['progress']['step'] != sum(p['steps'] for p in before)):
        raise ValueError('需要完成第二档渲染的 10 dB 检查点')
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    semantic = SemanticAttributeCodec(slot['arm'], ModularCodecConfig.from_dict(slot['config']))
    base = SharingCodec(semantic, cfg)
    base.load_state_dict(ck['state'])
    identity = LayeredAttributeCodec.identity(base)
    names = [s['name'] for s in parent['selected_scenes'] if s['role'] == 'train']
    for name in names:
        rows = json.loads((run/'evaluation/layer_02'/name/'summary.json').read_text())['rows']
        if {r['codec_id'] for r in rows if r['layer'] == 2} != {identity}:
            raise ValueError('q2 编解码器与同期记录不一致')
    control = copy.deepcopy(base).attach('control')
    experiment = copy.deepcopy(control)
    experiment.arm = 'residual'
    models = dict(hold=base.attach('hold'), control=control, residual=experiment)
    schedule = [p for p in phases(parent, len(names)) if p['level'] == 2]
    plan = dict(version='q2_residual_sharing_v1', source=str(run.resolve()), codec_id=identity,
                step=ck['progress']['step'], schedule=schedule, scenes=names, seed=settings.seed,
                snr=settings.snr, trials=settings.trials, views=settings.views_per_step,
                lr_scope='new tx and rx only', paired_arms=list(ARMS),
                objective=dict(latent=settings.latent_weight, attributes=settings.attribute_weight,
                               response=settings.local_response_weight, ssim=settings.ssim_weight),
                parameters=sum(p.numel() for p in control.parameters() if p.requires_grad),
                side='reliable XYZ16 reference for paired diagnostics, actual side delivery on A1B2')
    return models, parent, settings, ck['loss_scales'], plan


def prepare_work(model, scene, phase, visit, pattern, seed, block_seed):
    model.set_scene_geometry(scene.geometry)
    if phase == 'bootstrap':
        f, active = sample_blocks(scene.blocks, scene.record['blocks_per_batch'], visit, block_seed)
        groups = [(f, active)]
    else:
        groups = [(f, ids >= 0) for f, ids in zip(scene.groups, scene.group_ids)]
    # 两组共用本步重新计算的掩码、语义目标和局部响应教师。
    device = next(model.parameters()).device
    layouts = []
    for index, (f, active) in enumerate(groups):
        q = sample_mixed(f, active, 2, scene.geometry.span, seed+100003*index, pattern)
        layouts.append(q)
    # 先按原顺序抽样，再合并等宽批次。每个 Morton 块仍独立归一化。
    data = []
    first = 0
    while first < len(groups):
        end = first+1
        while end < min(first+3, len(groups)) and layouts[end].shape[1] == layouts[first].shape[1]:
            end += 1
        features = torch.cat([f for f, _ in groups[first:end]]).to(device)
        q = torch.cat(layouts[first:end]).to(device)
        data.append((masked_batch(model, features, q, local_response=True), q))
        first = end
    return data


def update(model, scene, work, phase, cameras, clean, seed, scales, settings):
    device = next(model.parameters()).device
    model.set_scene_geometry(scene.geometry)
    centers = torch.stack([c.camera_center for c in scene.cameras]).to(device)
    errors = []

    def forward(data, q, index):
        # 为每个批次重置专属随机流，两组与渲染重放均使用同一份噪声。
        gen = torch.Generator(device=device).manual_seed(seed + 30000000 + 100003*index)
        y = data[..., 59:59+model.cfg.latent_dim]
        decoded = model.forward_cached(data[..., :59], y, q, settings.snr,
                                       noiseless=clean, generator=gen)
        if torch.is_grad_enabled():
            mse = (decoded[1].detach()-y).square().mean(-1)
            errors.append(torch.stack([v for tier in (1, 2)
                                       for v in ((q == tier).sum(), (mse*(q == tier)).sum())]))
        return batch_objective(model, scene, data, q, cameras, scales, settings,
                               response_centers=centers, response_seed=seed+1000000,
                               noiseless=clean, reconstruction=decoded)

    if phase == 'bootstrap':
        data, q = work[0]
        _, loss, terms = forward(data.to(device), q.to(device), 0)
        loss.backward()
        metrics = {k+'_loss': float(v.detach()) for k, v in terms.items()}
    else:
        objective = PerceptualImageObjective('mse_ssim', settings.ssim_weight, device)
        task = PerceptualMultiViewRenderTask(cameras, scene.reference, scene.degree, scene.white_background, objective)
        loss, metrics = full_scene_step(model, work, scene.geometry, settings.snr, 'none' if clean else 'awgn',
            task, attr_weight=1., mode='replay', batch_forward=forward, batch_contexts=range(len(work)))
    if not torch.isfinite(loss):
        raise ValueError('训练损失异常')
    counts = torch.stack(errors).sum(0).view(2, 2)
    return dict(loss=float(loss.detach()), tier_mse=(counts[:, 1]/counts[:, 0].clamp_min(1)).tolist(), **metrics)


def weights(models):
    return {name: {k: v for k, v in model.state_dict().items() if k.startswith(('tx.', 'rx.'))}
            for name, model in models.items() if name != 'hold'}


def restore(models, state):
    if set(state) != set(models) - {'hold'}:
        raise ValueError('实验分组与存档不一致')
    for name in state:
        model = models[name]
        delta = state[name]
        if set(delta) != {k for k in model.state_dict() if k.startswith(('tx.', 'rx.'))}:
            raise ValueError('收发模块权重不完整')
        model.load_state_dict({**model.state_dict(), **delta})


def train(models, scenes, settings, scales, parent, plan, out, resume):
    arms = tuple(k for k in models if k != 'hold')
    draw_offset = plan.get('training_draw_offset', 0)
    path = out/'checkpoints/latest.pt'
    log = out/'loss.jsonl'
    frozen = {n: frozen_digest(m) for n, m in models.items()}
    saved = torch.load(path, map_location='cpu', weights_only=True) if resume and path.exists() else None
    finished = 0
    if saved:
        if saved['plan'] != plan:
            raise ValueError('存档不属于本组实验')
        restore(models, saved['weights'])
        finished = saved['step']
    if resume and log.exists():
        with log.open('r+b') as stream:
            stream.truncate(saved['log_bytes'] if saved else 0)
    if finished in (600, plan['schedule'][0]['steps']):
        for scene in scenes:
            evaluate(models, scene, settings, out/f'validation_{finished:06d}', validation=True)
    offset = 0
    for phase in plan['schedule']:
        name, steps = phase['phase'], phase['steps']
        start = max(0, finished-offset)
        if start >= steps:
            offset += steps
            continue
        opts = {arm: torch.optim.Adam([p for p in models[arm].parameters() if p.requires_grad], lr=phase['lr'])
                for arm in arms}
        if start:
            for arm in opts:
                opts[arm].load_state_dict(saved['opts'][arm])
        cycles = [RefinementViewCycle(s.record['train_view_names'], settings.seed+offset+draw_offset, s.name, 2)
                  for s in scenes]
        print('start', name, start, steps, flush=True)
        for local in range(steps):
            index, visit, clean, pattern = visit_at(phase, local, len(scenes))
            view_ids = cycles[index].next(settings.views_per_step)
            if local < start:
                continue
            scene = scenes[index]
            cameras = [scene.cameras[i] for i in view_ids]
            step = offset+local+1
            seed = 1900000+settings.seed+step+draw_offset
            began = time.monotonic()
            work = prepare_work(models['hold'], scene, name, visit, pattern, seed,
                                settings.seed+index*1009+2*100003+draw_offset)
            record = dict(step=step, phase=name, phase_step=local+1, scene=scene.name, clean=clean,
                          pattern=pattern%4, seed=seed, views=[str(c.image_name) for c in cameras])
            for arm, optimizer in opts.items():
                model = models[arm]
                optimizer.zero_grad(set_to_none=True)
                row = update(model, scene, work, name, cameras, clean, seed, scales, settings)
                for key in ('tx', 'rx'):
                    params = [p for p in getattr(model, key).parameters() if p.requires_grad]
                    row[key+'_grad'] = (float(torch.nn.utils.clip_grad_norm_(params, float('inf'), error_if_nonfinite=True))
                                        if params else 0.)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                    parent['render_stability']['render_parameter_grad_limit'], error_if_nonfinite=True)
                record[arm] = dict(row, grad_norm=float(norm))
                optimizer.step()
            del work
            record['seconds'] = time.monotonic()-began
            append_json(log, record)
            last = local+1 == steps
            if local == 0 or (local+1) % (60 if name == 'bootstrap' else 3) == 0 or last:
                print(step, name, scene.name, '/'.join(arms),
                      *(round(record[n]['loss'], 8) for n in opts), round(record['seconds'], 2), flush=True)
            if local == 0 or (local+1) % (300 if name == 'bootstrap' else 12) == 0 or last:
                state = dict(plan=plan, step=step, weights=weights(models), log_bytes=log.stat().st_size,
                             opts={a: o.state_dict() for a, o in opts.items()})
                if last:
                    save(path.with_name(name+'.pt'), state)
                save(path, state)
            if name == 'bootstrap' and (step == 600 or last):
                for s in scenes:
                    evaluate(models, s, settings, out/f'validation_{step:06d}', validation=True)
        offset += steps
        if any(frozen_digest(m) != frozen[n] for n, m in models.items()):
            raise ValueError('冻结底座发生变化')
    save(path.with_name('final.pt'), dict(plan=plan, step=offset, weights=weights(models)))


def main(run, out, resume=False):
    models, parent, settings, scales, plan = load_models(run)
    out.mkdir(exist_ok=resume, parents=True)
    if resume:
        if json.loads((out/'plan.json').read_text()) != plan:
            raise ValueError('续训参数发生变化')
    else:
        json_write(out/'plan.json', plan)
    print(plan, flush=True)
    for model in models.values():
        model.cuda().eval()
    with stable_rasterization(parent['render_stability']['bin_budget_bytes']):
        train_scenes = [endpoint_scene(s, parent, models['hold'], out, stream_images=True)
                        for s in parent['selected_scenes'] if s['role'] == 'train']
        train(models, train_scenes, settings, scales, parent, plan, out, resume)
        del train_scenes
        for spec in parent['selected_scenes']:
            scene = endpoint_scene(spec, parent, models['hold'], out, stream_images=True)
            evaluate(models, scene, settings, out/'evaluation')
            del scene
    summarize(out, parent['selected_scenes'], settings)
    json_write(out/'complete.json', dict(status='complete', plan=plan))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    main(**vars(parser.parse_args()))
