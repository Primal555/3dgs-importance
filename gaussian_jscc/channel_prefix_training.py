"""冻结语义底座的两段式信道训练。先建好三档，再从同档渲染周期的断点继续。"""
from contextlib import contextmanager
from copy import copy
import gc
import hashlib
import json

import torch

from .attribute_context_layout import context_visits, scene_layout
from .conditional_render import retained_source
from .modular_checkpoint import capture_rng, restore_rng
from .modular_experiment import json_write
from .optimization import preserved_rng
from .prefix_feedback import RATIO, Visit, combine, high_pass, masked_inputs, primary_pass
from .prefix_feedback_runtime import measure
from .progressive_attribute_evaluation import decode_cached, layout_for
from .rendering import RenderReference
from .stable_raster import window_splits


def split_schedule(rows, args):
    """直接切开原轮换。独立生成两遍会重置每 4 次插入混档的计数。"""
    if (not args.three_tier_scratch or args.through_tier or not args.spatial_content
            or args.spatial_variant != 'split' or not args.surface_consistency
            or not args.stable_context_render or not args.local_response_weight
            or args.joint_direction or args.directional_protection or args.joint_profile
            or args.message_mode != 'scalar12' or args.stop_after_tier or len(rows) != 6):
        raise ValueError('分段高档反馈需要从头训练完整三档双分支 G2 信道')
    n = len(args.train_scenes)
    first, second, base = [], [], 0
    for i, row in enumerate(rows):
        if row['phase'] == 'bootstrap':
            first.append(dict(row, cycle=i, source_start=base))
        else:
            visits = context_visits(row['uniform_awgn_steps']//n, row['uniform_finite_steps']//n)
            half = len(visits)//2
            if not half:
                raise ValueError('每场景需要至少两次渲染更新')
            for dest, turn, offset, part in ((first, 1, 0, visits[:half]), (second, 2, half, visits[half:])):
                counts = {k: n*part.count(v) for k, v in (
                    ('uniform_awgn_steps', (False, False)), ('uniform_finite_steps', (True, False)),
                    ('mixed_awgn_steps', (False, True)), ('mixed_finite_steps', (True, True)))}
                dest.append(dict(row, **counts, steps=n*len(part), render_pass=turn, cycle=i,
                                 visit_offset=offset, source_start=base+n*offset,
                                 awgn_steps=n*sum(not f for f, _ in part),
                                 finite_noiseless_steps=n*sum(f for f, _ in part)))
        base += row['steps']
    return first + second


def describe(plan):
    plan['channel_prefix_feedback'] = dict(
        ratio=RATIO, target='source MSE + SSIM loss / 3, paired prefix noise and same views',
        schedule='second render pass only, q1 alternates q2/q3 per scene, layout and path, q2 to q3',
        optimizer='resume each layer Adam moments and view rotation at its render midpoint',
        mixed='only current sender and receiver attribute context, no core, repair or semantic updates',
        bootstrap='original sparse layouts, recompute semantic targets on retained points',
        render='q1 sparse against retained source, q2/q3 mixed keep all points, original sparse evaluation')
    plan['attribute_context']['supervision'] = plan['channel_prefix_feedback']['mixed']
    plan['prefix_training'] = 'frozen semantics and other increments, higher render gradient to active tier only'
    plan['cache'] = 'resident frozen training blocks, re-encode retained subsets when points are dropped'


def rotation(phase, args):
    n = len(args.train_scenes)
    if phase['phase'] == 'bootstrap':
        return context_visits(phase['uniform_awgn_steps']//n, phase['uniform_finite_steps']//n)
    visits = context_visits(args.render_steps//n, args.render_finite_steps//n)
    start = phase['visit_offset']
    return visits[start:start+phase['steps']//n]


def upper_tiers(phase, visits):
    seen = {}
    result = []
    for key in visits:
        count = seen.get(key, 0)
        seen[key] = count+1
        upper = (2+count%2, 3, 0)[phase['stage']-1] if phase.get('render_pass') == 2 else 0
        result.append(upper)
    return result


def load_render_midpoint(directory, plan, tier):
    path = directory/f'initial_{tier:02d}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    progress = saved['progress']
    previous = plan['schedule'][progress['phase_index']]
    if (saved['family'] != plan['version'] or saved['plan'] != plan
            or previous.get('render_pass') != 1 or previous['stage'] != tier
            or progress['phase_step'] != previous['steps'] or saved['optimizer'] is None):
        raise ValueError('渲染中点存档与训练计划不符')
    return saved


def restore_render_adam(out, phase, plan, optimizer, *, model=None):
    """仅恢复当前层的 Adam 状态，保留其余各层随后已学到的权重。"""
    tier = phase['stage']
    if not plan['channel'].get('split_q1_prediction') and 'nested_layouts' not in plan:
        state = load_render_midpoint(out/'checkpoints', plan, tier)['optimizer']
    else:
        saved = torch.load(out/'checkpoints'/'inherited_adam.pt', map_location='cpu', weights_only=True)
        if saved['plan'] != plan:
            raise ValueError('继承的 Adam 状态与本轮训练计划不符')
        state = saved['optimizers'][tier]
        if tier == 1 and plan['channel'].get('split_q1_prediction'):
            # 原参数顺序不变。新预测层没有接收端的动量历史，由 Adam 首次更新时初始化。
            old, = state['param_groups']
            current, = optimizer.param_groups
            new = list(model.attribute_context[0].predictor.parameters())
            n = len(old['params'])
            if old['params'] != list(range(n)) or list(map(id, current['params'][n:])) != list(map(id, new)):
                raise ValueError('q1 独立预测层的 Adam 参数顺序与存档不符')
            old['params'] = list(range(n + len(new)))
    optimizer.load_state_dict(state)


@contextmanager
def mixed_parameters(model, tier, mixed):
    if not mixed:
        yield
        return
    if model.active_stage != tier:
        raise ValueError('混档训练层与当前信道层不一致')
    # 保留训练时的信道噪声和码字修复掩码。冻结的参数始终保持 grad=None。
    prior = [p for p in model.parameters() if p.requires_grad]
    model.requires_grad_(False)
    model.attribute_context[tier-1].requires_grad_(True)
    try:
        yield
    finally:
        model.requires_grad_(False)
        for p in prior:
            p.requires_grad_(True)


def render_gradients(model, scene, cache, cameras, args, scales, cal, visit, upper, mixed, finite,
                     index, source_step, sizes, nested=None):
    tier = model.active_stage
    model.train()
    model.set_scene_geometry(scene.geometry)
    batches = cache['resident_batches']
    device = batches[0].device
    seed = args.seed+visit*1009+index
    v = Visit(f'q{tier}', 'mixed' if mixed else tier, finite, tier, upper, index)
    stats = {}
    high_layout = None
    if mixed:
        if nested is None:
            layouts = scene_layout(scene, tier, seed, retain_all=tier > 1)
        else:
            from .nested_layouts import prefixes
            final, kind, budget = nested
            layouts, high_layout = prefixes(final, tier, upper)
            final_rows = torch.cat([q[ids >= 0] for q, ids in zip(final, scene.group_ids, strict=True)])
            stats.update(layout_kind=kind, layout_budget=budget, final_counts=torch.bincount(
                final_rows, minlength=4).tolist(), final_sha256=hashlib.sha256(
                    final_rows.byte().numpy().tobytes()).hexdigest())
        counts = sum(torch.bincount(q[ids >= 0], minlength=4)
                     for q, ids in zip(layouts, scene.group_ids, strict=True))
        stats.update(tier_counts=counts.tolist())
        if tier == 1 or nested is not None:
            # 先按原 PLY 的有效行筛出保留点，再分别重算编码特征与参考图。
            scene = copy(scene)
            raw = retained_source(scene, layouts, 'cpu')
            scene.reference = RenderReference(raw, scene.degree, scene.white_background)
            batches = masked_inputs(model.semantic, batches, layouts, sizes['mask'])
    else:
        layouts = layout_for(scene, tier, seed, layers=3)
    if upper:
        with preserved_rng(device):
            high, report = high_pass(model, scene, batches, layouts, cameras,
                                     sizes[f'h{tier}{upper}'], args, v, final_prefix=high_layout)
        params = [p for p in model.parameters() if p.requires_grad]
        extra = [p.grad for p in params]
        model.zero_grad(set_to_none=True)
    key = f'm{tier}' if mixed else f'q{tier}'
    loss, main = primary_pass(model, scene, batches, layouts, cameras, sizes[key], args,
                              scales, v, source_step, cal, cache,
                              full_support=mixed and tier > 1 and nested is None)
    stats.update(main)
    if upper:
        original = [p.grad for p in params]
        for p, g in zip(params, extra, strict=True):
            p.grad = g
        stats.update(feedback=dict(tier=upper, loss=float(high), stats=report, **combine(params, original)))
        if device.type == 'cuda':
            stats['peak_allocated_mib'] = max(main['peak_allocated_mib'], report['peak_allocated_mib'])
    return loss, stats


class ChannelRuntime:
    """训练保持原始批次和随机顺序，仅按当前显卡吞吐调整执行分片。"""
    def __init__(self, model, scenes, caches, scales, args, out, run):
        from .joint_direction_profile import resident_data
        self.model, self.scenes, self.caches = model, scenes, caches
        self.device = next(model.parameters()).device
        self.args, self.scales, self.run = copy(args), scales, run
        self.bank = None
        self.path = out/'channel_profile.json'
        gpu = torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else 'cpu'
        self.log = dict(gpu=gpu, sizes={}, timings={}, retries=[])
        if self.path.is_file():
            saved = json.loads(self.path.read_text())
            if saved['gpu'] == gpu:
                self.log = saved
        self.sizes = self.log['sizes']
        resident_data(caches, self.device)

    def prepare(self, phase, cal):
        tier = phase['stage']
        prior = self.model.identity()
        # 从三档中点接入时只实测剩余的渲染、反馈与验证路径。
        keys = [f'b{tier}'] if phase['phase'] == 'bootstrap' else []
        keys.append(f'eval{tier}')
        if phase['phase'] == 'render':
            keys += (['mask'] if tier == 1 or self.bank else []) + [f'q{tier}', f'm{tier}']
            if phase['render_pass'] == 2:
                keys += {1:['h12', 'h13'], 2:['h23'], 3:[]}[tier]
        for key in keys:
            if key in self.sizes:
                continue
            if self.device.type != 'cuda':
                self.sizes[key] = 1
                json_write(self.path, self.log)
                continue
            with preserved_rng(self.device):
                self.profile(phase, cal, key)
            self.model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            json_write(self.path, self.log)
        if prior != self.model.identity():
            raise RuntimeError('合批测速改变了模型权重')
        self.model.spatial_eval_groups = min(v for k,v in self.sizes.items() if k.startswith('eval'))
        self.args.spatial_eval_groups = self.model.spatial_eval_groups
        if phase['phase'] == 'bootstrap':
            self.args.gpu_samples = bool(self.sizes[f'b{tier}'])
        print('执行分片', self.sizes, flush=True)

    def profile(self, phase, cal, key):
        scene, model, args = self.scenes[0], self.model, self.args
        cache = self.caches[scene.name]
        tier = phase['stage']
        model.set_scene_geometry(scene.geometry)
        views = scene.cameras[:args.views_per_step]
        sample = copy(scene)
        n = min(96 if key.startswith('eval') else 12, len(scene.groups))
        sample.groups, sample.group_ids = scene.groups[:n], scene.group_ids[:n]
        sample.raw = scene.raw[:sum(int((ids >= 0).sum()) for ids in sample.group_ids)]
        data = cache['resident_batches'][:n]
        layouts = layout_for(sample, tier, 42, layers=3)
        if key == 'mask':
            layouts = scene_layout(sample, 1, 42)
        nested = None
        if self.bank and key.startswith('m'):
            nested = self.bank.bank[scene.name][100][:n], 'policy', 100

        def execute(groups):
            if key.startswith('eval'):
                model.spatial_eval_groups = groups
                source = [b[..., :59+model.cfg.latent_dim] for b in data]
                return decode_cached(model, scene, source, layouts, args.snr, args.seed+1000)[0]
            model.train()
            if key == 'mask':
                return torch.cat([x.flatten() for x in masked_inputs(model.semantic, data, layouts, groups)])
            if key.startswith('b'):
                cfg = copy(args)
                cfg.gpu_samples = bool(groups)
                loss, _ = self.run(model, scene, cache, dict(phase, phase='bootstrap'), 2,
                                   views, self.scales, cfg, 0, global_step=4)
            elif key.startswith('h'):
                v = Visit(f'q{tier}', tier, False, tier, int(key[-1]), 0)
                loss, _ = high_pass(model, sample, data, layouts, views, groups, args, v)
            else:
                mixed = key.startswith('m')
                with mixed_parameters(model, tier, mixed):
                    loss, _ = render_gradients(model, sample, dict(resident_batches=data), views,
                        args, self.scales, cal, 2, 0, mixed, False, 0, 4, dict(self.sizes, **{key:groups}),
                        nested=nested)
            grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
            if not grads.norm() > 0:
                raise RuntimeError('实测步骤没有收到梯度')
            return torch.cat((loss.reshape(1), grads)).cpu()

        candidates = [2, 3, 4, 6, 8, 12]
        if key.startswith('eval'):
            candidates = [8, 16, 24, 32, 48, 64, 96]
        elif key.startswith('b'):
            candidates = [0, 1]
        with preserved_rng(self.device):
            execute(candidates[0])
        rows, size = measure(self, key, candidates, execute, reserve=2200)
        self.sizes[key] = size
        self.log['timings'][key] = rows

    def update(self, phase, scene, cameras, cal, visit, upper, mixed, finite, index, step):
        model, args, tier = self.model, self.args, phase['stage']
        source_step = phase['source_start'] + step
        cache = self.caches[scene.name]
        bootstrap = phase['phase'] == 'bootstrap'
        keys = [f'b{tier}'] if bootstrap else [f'm{tier}' if mixed else f'q{tier}']
        nested = None
        if not bootstrap and mixed and (tier == 1 or self.bank):
            keys.append('mask')
            if self.bank:
                # 使用段内原始顺序计算序号，重启、测速和 OOM 重试均不改变抽样。
                turn = visit - phase['visit_offset'] - 1
                position = rotation(phase, args)[:turn].count((finite, True))
                nested = self.bank.draw(scene, args.seed+visit*1009+index, index, position)
        if upper:
            keys.append(f'h{tier}{upper}')
        before = window_splits.get()
        rng = None if bootstrap else capture_rng()
        while True:
            try:
                with mixed_parameters(model, tier, mixed):
                    if bootstrap:
                        loss, stats = self.run(model, scene, cache, phase, visit, cameras, self.scales, args,
                            index, global_step=source_step, noiseless=finite, mixed=mixed)
                    else:
                        loss, stats = render_gradients(model, scene, cache, cameras, args, self.scales,
                        cal, visit, upper, mixed, finite, index, source_step, self.sizes, nested=nested)
                break
            except torch.cuda.OutOfMemoryError:
                retry = {k:self.sizes[k] for k in keys if self.sizes[k] > 1}
                if bootstrap or not retry:
                    raise
            model.zero_grad(set_to_none=True)
            for entry in self.caches.values():
                for k in list(entry):
                    if isinstance(k, tuple) and k[0] == 'g2':
                        del entry[k]
            gc.collect()
            torch.cuda.empty_cache()
            for k, size in retry.items():
                self.sizes[k] = max(1, size//2)
            self.log['retries'].append(dict(reason='CUDA OOM', source_step=source_step,
                before=retry, after={k:self.sizes[k] for k in retry}))
            json_write(self.path, self.log)
            print('按同一组噪声重新合批', self.log['retries'][-1], flush=True)
            restore_rng(rng)
        stats.update(source_step=source_step, render_pass=phase.get('render_pass'),
                     groups={k:self.sizes[k] for k in keys}, spatial_only=mixed,
                     raster_window_splits=window_splits.get()-before)
        return loss, stats
