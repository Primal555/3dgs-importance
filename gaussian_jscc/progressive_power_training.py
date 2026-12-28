"""在冻结的 G2 编解码器上，按场景和布局轮换，逐段训练保护方向。"""
import argparse
import gc
import json
from pathlib import Path
import time

import torch

from . import coordinated_objective, efficiency_objective
from .anchored_direction import AnchoredDirection, projection_cost
from .block_direction import Segment
from .coordinated_direction import (CONSISTENCY, FIXED, MAX_SINE, VERSION as COORDINATED,
                                    CoordinatedDirection)
from .independent_direction import LOCAL
from .efficient_direction import EfficientDirection, MAX_ANGLE, VERSION as EFFICIENCY
from .mean_power import training_ratio
from .online_geometry_training import digest, load, read, write
from .paired_receiver import SIGMA, SNR
from .progressive_power import (ENDS, METRICS, MODES, STAGES, TRAIN, VERSION, network, prefix_cue,
                                train_loss)
from .progressive_power_cache import base_state, cache_dir, check_weighting, frozen_prefix
from .sibling_geometry import BLOCK
from .value_experiment import save


CYCLE = len(TRAIN)*5
RENDER_STEPS = 10*CYCLE


def schedule(index):
    """每个场景先后轮到四次整档、一次混档。每五步一次混档，三个场景错开。"""
    return TRAIN[index % len(TRAIN)], MODES[int(index % 5 == 4)]


def inventory(out, stage, hashes, prefix, *, version=VERSION, partial=False, anchored=False):
    weighting = check_weighting(stage, version == COORDINATED, partial)
    inputs, records = {}, {}
    for layout in MODES:
        for name in TRAIN:
            folder = cache_dir(out, stage, name, layout)
            path = folder/'response.pt'
            entry = read(folder/'ready.json')
            p = entry['plan']
            if (p['version'] != version or p['stage'] != stage or p['scene'] != name
                    or p.get('anchored', False) != anchored
                    or p.get('point_alpha', 1.) != weighting.get('point_alpha', 1.)
                    or p['base'] != hashes or p['prefix'] != prefix or p['layout'] != layout
                    or p['snr_db'] != SNR or p['split'] != 'validation'
                    or set(p['training_views']).intersection(p['views'])
                    or set(p['training_draws']).intersection(p['draws'])
                    or len(p['training_draws'])*p['probes'] != 64 or entry['sha256'] != digest(path)):
                raise ValueError(f'q{stage} {name} {layout} 响应与底座、前缀或训练样本不匹配')
            state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
            if state['plan'] != p:
                raise ValueError('缓存身份与记录不同')
            if anchored:
                replay = state['replay']
                seg = Segment.from_packet(replay['tiers'], replay['counts'], stage)
                wave = prefix_cue(replay['sent'], seg, stage, state['live'], full=True)
                if not torch.allclose(wave.unflatten(1, (-1, LOCAL)).sum(2) /
                                      state['live'].unflatten(1, (-1, LOCAL)).sum(2, keepdim=True).clamp_min(1),
                                      state['wire_mean'], rtol=2.e-5, atol=2.e-6):
                    raise ValueError('逐点前档和归档的组均值不符')
                state['wire'] = wave
            inputs[name, layout] = state
            records[f'{name}/{layout}'] = entry['sha256']
    return inputs, records


def common_basis(inputs, stage):
    """只用三个训练场景的整档投影，每个场景权重相同。"""
    matrix = torch.stack([inputs[n, 'uniform']['projector'] for n in TRAIN]).mean(0)
    width = ENDS[stage]-ENDS[stage-1]
    if matrix.shape != (width, width) or not torch.isfinite(matrix).all():
        raise ValueError('增量段公共投影无效')
    return torch.linalg.eigh(matrix.double()).eigenvectors.flip(1).float().contiguous()


class Samples:
    """优先让整档响应常驻 GPU。其余响应保留主机映射，按实际抽到的块搬运。"""

    def __init__(self, state, batch, device):
        self.batch = batch
        self.code, self.live, self.prefix = (state[k].to(device) for k in ('code', 'live', 'prefix'))
        f = state['factors']
        self.scale = state['scale']
        if (len(self.code) < batch or self.code.shape[:2] != self.live.shape
                or f.shape != (*self.live.shape, 64, self.code.size(-1)) or f.dtype != torch.float16
                or self.prefix.shape != (len(f), BLOCK//LOCAL, 64) or not 0 < self.scale < float('inf')):
            raise ValueError('缓存批量或维度不匹配')
        if self.code.is_cuda:
            free = torch.cuda.mem_get_info(self.code.device)[0]
            # 为批量读取、float32 乘积与反向图留出按实际张量大小计算的工作区。
            workspace = 2*2**30 + 7*batch*f[0].numel()*f.element_size()
            if free > f.numel()*f.element_size()+workspace:
                f = f.to(device)
        self.factors = f

    def draw(self, cpu_rng):
        ids = torch.randperm(len(self.code), generator=cpu_rng)[:self.batch]
        here = ids.to(self.code.device)
        x, live, offset = (a.index_select(0, here) for a in (self.code, self.live, self.prefix))
        j = self.factors.index_select(0, here if self.factors.is_cuda else ids)
        return x, live, j.to(device=x.device, dtype=torch.float32).mul_(self.scale), offset


def start_plan(stage, hashes, prefix, records, steps, batch, seed, lr, *, coordinated=False, partial=False,
               anchored=False, efficiency=False):
    if steps < CYCLE or steps % CYCLE or batch < 1 or not 0 < lr < float('inf'):
        raise ValueError('训练步数需覆盖完整的场景和混档周期，批量与学习率必须为正')
    width = ENDS[stage]-ENDS[stage-1]
    plan = dict(version=VERSION, stage=stage, base=hashes, prefix=prefix, responses=records,
                training=list(TRAIN), steps=steps, sample_blocks=batch, seed=seed, lr=lr, snr_db=SNR,
                uniform_per_scene=4*steps//CYCLE, mixed_per_scene=steps//CYCLE,
                width=width, rank=width//4, group_size=LOCAL,
                target='组内累加前缀误差与增量误差的带符号渲染响应后平方，反传时减去冻结项',
                power='每段每个物理块独立守恒，均值固定 4/3，差异倍率由两端根据各自观测独立推断',
                selection='预定末步。每档独立训练，仅更新本段，低档权重固定')
    if coordinated:
        if stage not in (2, 3):
            raise ValueError('协调方向训练从已冻结的 q1 开始')
        plan.update(version=COORDINATED, target='仅对本段组内联合渲染响应求导，前档波形仅作输入',
                    power='冻结原 q1。增强段按物理块独立守恒，均值固定 4/3，差异固定倍率',
                    fixed_ratio=FIXED, max_sine=MAX_SINE, consistency_relative_grad=CONSISTENCY,
                    calibration='逐步对局部方向参数校准梯度范数', observations=2,
                    context='按本段实际行序分组，发送端取已发前档均值，接收端取独立带噪前档均值')
    plan.update(check_weighting(stage, coordinated, partial))
    if efficiency:
        if anchored or coordinated != (stage > 1) or partial != (stage > 1):
            raise ValueError('效率组从基础段开始，增强段采用固定倍率和半归一化')
        plan.update(efficiency=EFFICIENCY,
                    target='0.5 × 实际带噪误差 + 0.5 ×（收发完全匹配的能量风险 + 带噪逆变换对干净波形的损伤）',
                    scale_for_damage='沿用带噪接收的方向、倍率和整块尺度')
        if coordinated:
            plan.pop('max_sine')
            plan.update(max_principal_angle=MAX_ANGLE, consistency_formula='subspace_residual_v1',
                        directions='每组在本段完整正交补空间联合选向')
    if anchored:
        if not (coordinated and partial):
            raise ValueError('固定公共方向需要半归一化的增强层')
        plan.update(anchored=True, response_steps=steps, render_steps=RENDER_STEPS, steps=steps+RENDER_STEPS,
                    consistency_formula='unit_axis_sum_difference_v1',
                    render_views=4, render_lr=lr/4, render_uniform_per_scene=4*RENDER_STEPS//CYCLE,
                    render_mixed_per_scene=RENDER_STEPS//CYCLE,
                    render_target='原场景 RGB MSE 与同噪声公共方向 MSE 的逐视角比值平方',
                    context='冻结初始公共轴，按本段分组读取本端前档的逐点波形和当前段均值')
    return plan


def restore(folder, plan, model, opt, cpu_rng, noise_rng):
    path = folder/'latest.pt'
    if not path.exists():
        return 0
    state = load(path)
    if state['plan'] != plan or not 0 < state['step'] <= plan['steps']:
        raise ValueError('续训检查点与本次计划不一致')
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    cpu_rng.set_state(state['sampling'])
    noise_rng.set_state(state['noise'])
    return state['step']


def train_response(args):
    stage, out = args.stage, args.out
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(5)
    torch.backends.cuda.matmul.allow_tf32 = False
    coordinated = getattr(args, 'coordinated', False)
    partial = getattr(args, 'partial_normalization', False)
    anchored = getattr(args, 'anchored', False)
    efficiency = getattr(args, 'efficiency', False)
    metrics = coordinated_objective.METRICS if coordinated else METRICS
    if anchored:
        metrics = coordinated_objective.ANCHORED_METRICS
    if efficiency:
        metrics = efficiency_objective.METRICS
    _, hashes = base_state(args.base, stage)
    _, prefix = frozen_prefix(out, hashes, stage-1, 'cpu', coordinated=coordinated, partial=partial,
                              anchored=anchored)
    inputs, records = inventory(out, stage, hashes, prefix, version=COORDINATED if coordinated else VERSION,
                                partial=partial, anchored=anchored)
    plan = start_plan(stage, hashes, prefix, records, args.steps, args.batch, args.seed, args.lr,
                      coordinated=coordinated, partial=partial, anchored=anchored, efficiency=efficiency)
    folder = out/f'q{stage}'/'train'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'plan.json').exists() and read(folder/'plan.json') != plan:
        raise ValueError('已有其他训练计划')
    if (folder/'final.pt').exists():
        raise ValueError('该档已保存正式权重')
    if anchored and (folder/'before_render.pt').exists():
        return
    write(folder/'plan.json', plan)
    build = CoordinatedDirection if coordinated else network
    if anchored:
        build = AnchoredDirection
    if efficiency and coordinated:
        build = EfficientDirection
    model = build(stage, common_basis(inputs, stage)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.001, fused=device.type == 'cuda')
    cpu_rng = torch.Generator().manual_seed(80600000+args.seed+stage)
    noise_rng = torch.Generator(device=device).manual_seed(81920000+args.seed+stage)
    start = restore(folder, plan, model, opt, cpu_rng, noise_rng)
    storage = coordinated_objective.PackedSamples if coordinated else Samples
    if efficiency:
        common = model.basis[:, :model.rank]
        sources = {key: efficiency_objective.EfficiencySamples(v, args.batch, device, common)
                   for key, v in inputs.items()}
    else:
        sources = {key: storage(v, args.batch, device) for key, v in inputs.items()}
    del inputs
    for key, sample in sources.items():
        if coordinated or efficiency:
            sample.label = f'q{stage} {key[0]}/{key[1]} response'
        detail = ('Gram chunk', sample.gram_chunk) if efficiency else ()
        print(key, sample.factors.device, tuple(sample.factors.shape), *detail, flush=True)
    # 每条记录按场景和布局拆分，续训只读最新检查点之前的完整记录。
    t0 = time.monotonic()
    report = []
    for i in range(start, args.steps):
        key = schedule(i)
        opt.zero_grad(set_to_none=True)
        if efficiency:
            report.append(efficiency_objective.step_gradients(model, sources[key], cpu_rng, noise_rng))
        elif coordinated:
            report.append(coordinated_objective.step_gradients(model, sources[key], cpu_rng, noise_rng))
        else:
            x, live, factors, offset = sources[key].draw(cpu_rng)
            eps = torch.randn(x.shape, device=device, generator=noise_rng)*SIGMA
            loss, stats = train_loss(model, x, live, factors, offset, eps, SIGMA**2)
            loss.backward()
            heads = [torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in module.parameters()]))
                     for module in (model.gain, model.local, model)]
            report.append(torch.cat((stats, torch.stack(heads))))
            del factors, loss, offset, x, live, eps
        opt.step()
        step = i+1
        if step == start+CYCLE or step % 150 == 0 or step == args.steps:
            a = torch.stack(report).cpu()
            if not torch.isfinite(a).all():
                raise FloatingPointError(f'q{stage} 第 {step} 步前出现非有限损失或梯度')
            by_key = {}
            for k in sources:
                ix = [i for i in range(len(a)) if schedule(step-len(a)+i) == k]
                if ix:
                    by_key['/'.join(k)] = dict(n=len(ix), **dict(zip(metrics, a[ix].mean(0).tolist(), strict=True)))
            row = dict(step=step, mean_of=len(a), previous_step=start, seconds=round(time.monotonic()-t0, 3),
                       peak_mib=torch.cuda.max_memory_allocated()//2**20 if device.type == 'cuda' else 0,
                       max_grad=float(a[:, -1].max()), by_scene_layout=by_key,
                       **dict(zip(metrics, a.mean(0).tolist(), strict=True)))
            if coordinated or efficiency:
                row['response_chunks'] = {'/'.join(key): src.response_chunk for key, src in sources.items()}
            if anchored:
                # 使用独立、固定的诊断样本，不消耗训练的随机数。六种布局逐次轮换。
                probe = list(sources)[(step//150) % len(sources)]
                row['half_weighted_ideal'] = dict(source='/'.join(probe),
                                                  **projection_cost(model, sources[probe], 4591+stage))
            with (folder/f'metrics_from_{start:06}.jsonl').open('a', encoding='utf-8') as fp:
                fp.write(json.dumps(row, allow_nan=False)+'\n')
            print('q', stage, step, row['seconds'], 'sec', row['peak_mib'], 'MiB',
                  *(round(row[m], 5) for m in metrics), flush=True)
            report.clear()
        if step % 1500 == 0 or step == args.steps:
            state = dict(plan=plan, step=step, model=model.state_dict())
            save(folder/'latest.pt', dict(state, optimizer=opt.state_dict(),
                                          sampling=cpu_rng.get_state(), noise=noise_rng.get_state()))
            if step % 4500 == 0:
                save(folder/f'step_{step:06}.pt', state)
    uniform = {name: (v.code, v.live) for (name, mode), v in sources.items() if mode == 'uniform'}
    ratio = FIXED if coordinated else training_ratio(model, uniform, args.batch)
    name = 'before_render.pt' if anchored else 'final.pt'
    save(folder/name, dict(plan=plan, step=args.steps, model=model.state_dict(), training_ratio=ratio))
    print('q', stage, name, ratio, flush=True)


def train(args):
    train_response(args)
    if getattr(args, 'anchored', False):
        from .anchored_render import refine
        gc.collect()
        if torch.device(args.device).type == 'cuda':
            torch.cuda.empty_cache()
        refine(args, schedule)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--stage', type=int, choices=STAGES, required=True)
    parser.add_argument('--steps', type=int, default=45000)
    parser.add_argument('--batch', type=int, default=384)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=.0008)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--coordinated', action='store_true')
    parser.add_argument('--partial-normalization', action='store_true')
    parser.add_argument('--anchored', action='store_true')
    parser.add_argument('--efficiency', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--root', type=Path)
    train(parser.parse_args())
