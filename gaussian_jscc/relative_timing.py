"""实测位移训练的前 500 步和两个整场景轮换。跳过中间更新，仅用于测时和检查梯度。"""
from pathlib import Path
import time

import numpy as np
import torch

from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, arguments, specs_for, start
from .displacement_evaluation import reference_views
from .online_geometry_scene import sources
from .online_geometry_training import append, write
from .progressive_allocation_codec import checked_tiers
from .relative_channel import RelativeChannel
from .relative_experiment import LAYOUTS, render_pair, report_window, schedule, train_step
from .relative_impact import prepare


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def snapshot(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).clone()


@torch.no_grad()
def diagnostics(net, before):
    # 全局裁剪对所有梯度使用同一个系数，裁剪后依旧可以测量各组的平方范数占比。
    grads = [(name, p.grad.square().sum()) for name, p in net.named_parameters() if p.grad is not None]
    norm_sq = torch.stack([g for _, g in grads]).sum()
    freq_sq = torch.stack([g for name, g in grads if name.endswith('basis.weight')])
    return dict(post_norm=float(norm_sq.sqrt()), frequency_fraction=float(freq_sq.sum()/norm_sq),
                frequency_by_level=(freq_sq/norm_sq).tolist(),
                relative_update=float((snapshot(net)-before).norm()/before.norm()))


def validation_time(args, model, attr, scenes, config):
    # 只在验证视角计时，无需运行独立测试集或选择模型。
    for scene in scenes:
        spec = specs_for(scene, 'validation', config, args.trials)[0]
        measure = reference_views(scene, spec, attr.attr_mean.device, only_spec=True)
        for key in ('q3', 'b80'):
            path = args.curve/scene.name/key/'tiers.npy'
            q = checked_tiers(np.load(path, allow_pickle=False), len(scene.raw), 3)
            fields = AllocationUses(scene, q, 3).fields
            begin = clock()
            render_pair(model, attr, scene, spec, q, config.attribute_batch, fields, measure)
            elapsed = clock()-begin
            append(args.out/'validation.jsonl', dict(scene=scene.name, layout=key, views=len(spec.views),
                                                   pair_seconds=elapsed))
            print('validation pair', scene.name, key, round(elapsed, 3), flush=True)
        del measure


def run(args):
    if args.device != 'cuda' or args.resume:
        raise ValueError('请在 CUDA 上指定全新的测时目录')
    model, attr, records, config, _, plan = prepare(args)
    if any(p.requires_grad for p in [*model.parameters(), *attr.parameters()]):
        raise ValueError('底座必须冻结')
    steps, samples = 8000, 500
    render_samples = 2*len(SCENES[:2])*len(LAYOUTS)
    plan.update(version='relative_timing_v1', gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                seed=config.seed, batch_blocks=config.blocks, views_per_step=config.views_per_step,
                online_samples=samples, render_samples=render_samples, render_schedule_start=steps,
                lr=.0005, render_lr=.00005, memory_fraction=args.memory_fraction)
    start(args, plan)
    (args.out/'windows').mkdir()
    torch.manual_seed(config.seed)
    model.relative_tail = net = RelativeChannel().to(attr.attr_mean.device)
    opt = torch.optim.AdamW(net.parameters(), lr=plan['lr'], weight_decay=0.)
    scenes = list(sources(args.manifest, args.root, {n: records[n] for n in SCENES[:2]}))
    views, timings = {}, {}
    for done in (0, samples):
        begin = clock()
        report_window(args.out, model, attr, scenes, config, done)
        timings[f'window_{done}'] = clock()-begin
        phase = 'render' if done else 'codec'
        if done:
            opt.param_groups[0]['lr'] = plan['render_lr']
        for j in range(render_samples if done else samples):
            i = steps+j if done else j
            scene, key, spec = schedule(scenes, config, i, steps)
            if done and scene.name not in views:
                views[scene.name] = scene.views()
            before = snapshot(net)
            torch.cuda.reset_peak_memory_stats()
            begin = clock()
            row = train_step(model, attr, config, scene, spec, key, opt, views.get(scene.name))
            elapsed = clock()-begin
            row.update(step=i+1, phase=phase, seconds=elapsed,
                       peak_mib=torch.cuda.max_memory_allocated()/2**20, **diagnostics(net, before))
            append(args.out/'training.jsonl', row)
            if done or j == 0 or (j+1) % 50 == 0:
                print(phase, j+1, scene.name, key, 'sec', round(elapsed, 3), 'MiB', round(row['peak_mib']),
                      'grad', round(row['grad_norm'], 4), flush=True)
    views.clear()
    write(args.out/'windows_seconds.json', timings)
    validation_time(args, model, attr, scenes, config)
    write(args.out/'complete.json', dict(online=samples, render=render_samples, **timings))
    print('complete', flush=True)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--center-run', type=Path, required=True)
    parser.add_argument('--curve', type=Path, required=True)
    run(parser.parse_args())
