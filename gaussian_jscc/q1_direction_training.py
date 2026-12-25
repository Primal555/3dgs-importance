"""从冻结的语义底座训练 q1。两组共用场景调度、收包、重建损失和渲染回放。"""
import math
from statistics import median

import torch

from .attribute_context_layout import context_visits
from .optimization import preserved_rng
from .perceptual_objective import PerceptualImageObjective, PerceptualMultiViewRenderTask
from .progressive_attribute_experiment import batch_objective
from .q1_direction_link import channel_forward, SNR
from .q1_symbol_layout import PREFIX_WEIGHT
from .training import full_scene_step


def visits(phase, count):
    schedule = context_visits(phase['uniform_awgn_steps']//count, phase['uniform_finite_steps']//count)
    counter = {False: 0, True: 0}
    result = []
    for finite, mixed in schedule:
        result.append((finite, mixed, counter[mixed]))
        counter[mixed] += 1
    if len(result)*count != phase['steps']:
        raise ValueError('训练轮换与三场景预算不一致')
    return result


def sample_indices(blocks, count, number, seed):
    # 两类布局独立洗牌。只从编号重建所需排列，续训无需重放早期样本。
    rows = []
    while len(rows) < count:
        epoch, offset = divmod(number*count+len(rows), blocks)
        rng = torch.Generator().manual_seed(seed+epoch*100003)
        rows.extend(torch.randperm(blocks, generator=rng)[offset:offset+count-len(rows)].tolist())
    return rows


def objective(model, bank, scene, data, batch, cameras, scales, args, *, finite, mixed, response_seed,
              centers, probe=None, prefix_visit=None):
    data, reconstruction, world = channel_forward(model, bank.model, scene, data, batch,
                                                 finite=finite, mixed=mixed, prefix_visit=prefix_visit)
    raw, loss, terms = batch_objective(model, scene, data, batch.layout, cameras, scales, args,
                                      reconstruction=reconstruction, noiseless=finite,
                                      response_centers=centers, response_seed=response_seed, gradient_probe=probe)
    terms.update(reconstruction[2].get('direction_stats', {}))
    if prefix_visit is not None:
        _, short, _ = batch_objective(model, scene, data, batch.layout, cameras, scales, args,
                                      reconstruction=reconstruction[2]['prefix_reconstruction'],
                                      noiseless=finite, response_centers=centers, response_seed=response_seed)
        if probe is not None:
            sent = reconstruction[2]['full_signal']
            main, extra = [torch.autograd.grad(item, sent, retain_graph=True)[0].detach()
                           for item in (loss, PREFIX_WEIGHT*short)]
            probe['prefix_gradient_ratio'] = float(extra.norm()/main.norm().clamp_min(1.e-20))
            probe['prefix_cosine'] = float(torch.nn.functional.cosine_similarity(
                extra.flatten(), main.flatten(), dim=0))
        terms.update(full_objective=loss.detach(), prefix_objective=short.detach())
        loss = loss + PREFIX_WEIGHT*short
    return torch.cat((world, raw[:, 3:]), -1), loss, terms


def bootstrap(model, scene, cache, bank, cameras, scales, args, visit, finite, mixed, number, probe=None,
              *, paired=False):
    seed = bank.seed + (200003 if mixed else 100003)
    rows = sample_indices(len(cache), scene.record['blocks_per_batch'], number, seed)
    batch = bank.get('bootstrap', mixed, number).select(rows)
    device = model.attr_mean.device
    _, loss, terms = objective(model, bank, scene, cache[rows].to(device), batch, cameras, scales, args,
                               finite=finite, mixed=mixed, response_seed=args.seed+900001*visit,
                               centers=torch.stack([c.camera_center for c in scene.cameras]).to(device),
                               probe=probe, prefix_visit=visit if paired else None)
    return loss, terms, batch.seed


def calibrate_wire(model, scenes, caches, banks, scales, args):
    """原 q1 码字修复校准。梯度只在接收端修复层测量，方向头没有辅助目标。"""
    model.wire_weight = 0.
    model.train()
    params = tuple(model.wire_repair.layers[0].parameters())
    rows = []
    with preserved_rng(model.attr_mean.device):
        for scene in scenes:
            for n in range(2):
                loss, terms, _ = bootstrap(model, scene, caches[scene.name], banks[scene.name],
                                            scene.cameras[:args.views_per_step], scales, args,
                                            n+1, False, False, n)
                norms = []
                for item in (loss, terms['wire_mse']):
                    grads = torch.autograd.grad(item, params, retain_graph=True)
                    norms.append(float(torch.stack([x.norm() for x in grads]).norm()))
                if not all(math.isfinite(x) and x > 0. for x in norms):
                    raise ValueError(f'{scene.name} 码字修复梯度异常')
                rows.append(dict(scene=scene.name, main=norms[0], repair=norms[1]))
                del loss, terms, grads
    return dict(weight=.1*median(r['main']/r['repair'] for r in rows), records=rows)


class RenderProbe:
    """在原始渲染 VJP 上分别记录方向和增益梯度，统计本身不改变更新。"""
    def __init__(self, task, sender):
        self.task = task
        if hasattr(sender, 'estimator'):
            self.names = ('render_gain_grad',)
            self.params = (sender.strength.weight,)
        else:
            self.names = ('render_direction_grad', 'render_gain_grad')
            self.params = (sender.output.weight, sender.strength.weight)
        self.sums = [torch.zeros_like(p) for p in self.params]

    def backward_scene(self, scene):
        loss = self.task.backward_scene(scene)
        self.upstream = scene.grad.detach()
        return loss

    def observe(self, raw, auxiliary, offset):
        grads = torch.autograd.grad(raw, self.params, self.upstream[offset:offset+len(raw)], retain_graph=True)
        for total, g in zip(self.sums, grads, strict=True):
            total.add_(g)


def render_step(model, scene, cache, bank, cameras, scales, args, visit, finite, mixed, number, task=None):
    batch = bank.get('render', mixed, number)
    device = model.attr_mean.device
    if task is None:
        distortion = PerceptualImageObjective('mse_ssim', args.ssim_weight, device)
        task = PerceptualMultiViewRenderTask(cameras, scene.reference, scene.degree,
                                             scene.white_background, distortion)
    probe = None
    if (model.direction_sender is not None and not getattr(model.direction_sender, 'bypass', False)
            and (visit <= 2 or visit % 50 == 0)):
        probe = RenderProbe(task, model.direction_sender)
    centers = torch.stack([c.camera_center for c in scene.cameras]).to(device)
    parts = [slice(i, i+args.render_blocks) for i in range(0, len(cache), args.render_blocks)]
    batches = [(cache[sl], batch.layout[sl]) for sl in parts]
    energy_stats = []

    def forward(data, q, sl):
        raw, loss, terms = objective(model, bank, scene, data, batch.select(sl), cameras, scales, args,
                                     finite=finite, mixed=mixed, response_seed=args.seed+900001*visit,
                                     centers=centers)
        if not torch.is_grad_enabled() and 'transferred' in terms:
            # 整场转移比例按实际能量加权，每点功率误差取整场最大值。反传回放不重复统计。
            energy = terms['transmitted_power'] * len(raw)
            energy_stats.append(torch.stack((energy, energy*terms.pop('transferred'), terms.pop('power_error'))))
        return raw, loss, terms

    loss, stats = full_scene_step(model, batches, scene.geometry, SNR, 'none' if finite else 'awgn',
                                  probe or task, attr_weight=1., mode='replay', profile=True,
                                  batch_forward=forward, batch_contexts=parts,
                                  replay_observer=probe.observe if probe else None)
    if energy_stats:
        energy, delta, error = torch.stack(energy_stats).unbind(-1)
        stats.update(transferred=float(delta.sum()/energy.sum().clamp_min(1.e-20)),
                     power_error=float(error.max()))
    for key in ('transmitted_power', 'boost_1', 'boost_2', 'boost_3', 'boost_4'):
        if key+'_loss' in stats:
            stats[key] = stats.pop(key+'_loss')
    if probe:
        stats.update({k: float(g.norm()) for k, g in zip(probe.names, probe.sums)})
    return loss, stats, batch.seed


def update(model, optimizer, scene, cache, bank, cameras, scales, args, phase, visit, spec):
    finite, mixed, number = spec
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if phase == 'bootstrap':
        probe = {'measure_wire_ratio': True} if not finite and visit % 125 == 1 else None
        loss, terms, seed = bootstrap(model, scene, cache, bank, cameras, scales, args, visit,
                                      finite, mixed, number, probe, paired=model.layer_config.q1_layout == 'ordered')
        loss.backward()
        metrics = {k: float(v.detach()) for k, v in terms.items()}
        metrics.update(probe or {})
    else:
        loss, metrics, seed = render_step(model, scene, cache, bank, cameras, scales, args, visit,
                                          finite, mixed, number)
    if not torch.isfinite(loss):
        raise FloatingPointError('q1 信道重建损失无效')
    if model.direction_sender is not None:
        head = model.direction_sender
        if hasattr(head, 'estimator'):
            if any(p.grad is not None for p in head.estimator.parameters()):
                raise RuntimeError('主损失误更新了敏感度预测器')
            metrics.update(protection_enabled=not head.bypass,
                           gain_grad=None if head.bypass else float(head.strength.weight.grad.norm()))
        else:
            metrics.update(direction_grad=float(head.output.weight.grad.norm()),
                           gain_grad=float(head.strength.weight.grad.norm()))
    limit = args.render_grad_limit if phase == 'render' else math.inf
    norm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                limit, error_if_nonfinite=True))
    optimizer.step()
    return dict(metrics, loss=float(loss.detach()), grad_norm=norm, clipped=norm > limit,
                geometry_seed=seed, finite=finite, mixed=mixed)
