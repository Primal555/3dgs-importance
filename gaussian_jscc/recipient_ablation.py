"""同一份 G2 收包上，逐档测量高档邻居的属性增强消息对接收点的作用。"""
from argparse import ArgumentParser
from contextlib import nullcontext
import gc
import hashlib
from pathlib import Path
from statistics import fmean
import time

import torch

from .attribute_context_layout import masked_batch, scene_layout
from .attribute_neighborhood import neighborhood, received_context
from .channel_host_memory import proc_memory
from .cli import seed_all
from .conditional_delivery_experiment import PairedCodec, VERSION, upgrade, verify_noise
from .conditional_render import retained_source
from .context_wire_calibration import check_endpoint
from .data import to_raw
from .local_response import camera_directions
from .modular_experiment import json_write
from .optimization import preserved_rng
from .pointnet_context import gather
from .position_delivery import delivered_positions
from .prefix_feedback_experiment import read, retry_smaller
from .prefix_feedback_runtime import MIB, Runtime, SCENES, measure
from .progressive_attribute_channel import spatial_batches, state_digest
from .progressive_attribute_supervision import FIELDS, attribute_errors
from .rendering import render
from .semantic_attribute_codec import reuse_decoder_geometry
from .stable_raster import stable_rasterization, window_splits


MODES = ('high_base', 'high_all')
TIERS = (1, 2)
PSNR = ('source_psnr', 'photo_psnr')
STAGES = ('before_coverage', 'after_coverage')


def beneficiaries(q, graph):
    """保留点的 Morton 顺序。0 表示没有高档邻居，1、2 表示受益点的本档。"""
    above = graph.valid & (gather(q, graph.ids) > q[..., None])
    return q.masked_fill(~above.any(-1), 0)


def message_variants(model, received, scales, q, xyz, graph, snr, recipients, *, include_single=True):
    """信道译码一次。两档分别介入，避免另一档的变化经语义解码器传回本档。"""
    trace, states = [], []

    def save_states(module, inputs):
        # 末层消息的输入包括各档信道输出，尚未加上属性消息。
        states.extend(inputs[0])

    last = scales.shape[1]
    with (model.attribute_context[last-1].receiver.register_forward_pre_hook(save_states)
          if include_single else nullcontext()):
        full, _ = model.receive(received, scales, q, xyz, snr, graph=graph, prefix_trace=trace)
    if len(trace) != last or (include_single and len(states) != last):
        raise RuntimeError('收包缺少完整的属性消息前缀')
    yield 'full', full, q > 0
    for tier in TIERS:
        selected = recipients == tier
        if not selected.any():
            continue
        if include_single:
            one = received_context(model.attribute_context, states, q, graph, trace[-1][-1],
                                   mode='high_base', focus=tier)
            yield f'q{tier}_high_base', one, selected
        # G2 的信道状态和属性消息分开。全部高档邻居截至本档后，此点不再收到新段，
        # 其本档收包结果正是 high_all。保留其他点的完整状态，特别是供给增强段的点。
        capped = torch.where(selected[..., None], trace[tier-1][0], full)
        yield f'q{tier}_high_all', capped, selected


def decode_variants(model, geometry, received, scales, q, xyz, graph, snr, recipients, *, include_single=True):
    """仅保存要替换的行。条件化模型同时读出覆盖补偿前后的结果。"""
    separate = model.delivery_decoder is not None
    rows = {}
    for key, latent, mask in message_variants(model, received, scales, q, xyz, graph, snr, recipients,
                                              include_single=include_single):
        predicted = model.decode_received(latent, q, xyz, 10.**(-snr/10.)/2, graph=graph, separate=separate)
        variants = predicted if separate else (predicted,)
        rows[key] = torch.stack([to_raw(result[mask], geometry, model) for result in variants])
    return rows


@torch.no_grad()
def reconstruct(model, geometry, data, layouts, snr, seeds, groups, *, include_single=True):
    """按原始批次抽噪声。每个合批只构图和编码一次，试次共用解码几何。"""
    device = model.attr_mean.device
    draws = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    results = [{} for _ in draws]
    cohorts, sizes = [], []
    model.set_scene_geometry(geometry)
    first = 0
    for features, q, chunks in spatial_batches(data, layouts, groups):
        sizes.append(len(chunks))
        q = q.to(device)
        inputs = masked_batch(model, features.to(device), q)
        xyz = delivered_positions(inputs[..., :3], q, model.cfg)
        graph = neighborhood(model.neighbor, xyz, q > 0)
        recipients = beneficiaries(q, graph)
        cohorts.append(recipients[q > 0].cpu())
        z, scales = model.encode(inputs[..., 59:], q, snr, first_block=first, xyz=xyz, graph=graph)
        first += len(q)
        with reuse_decoder_geometry(model.semantic):
            for generator, buffers in zip(draws, results, strict=True):
                received = PairedCodec.transmit(z, snr, generator=generator, chunks=chunks)
                rows = decode_variants(model, geometry, received, scales, q, xyz, graph, snr, recipients,
                                       include_single=include_single)
                # 各试次按顺序渲染，主机只缓存正常点和受益点补丁，避免同时常驻多套整场点云。
                for key, value in rows.items():
                    buffers.setdefault(key, []).append(value.cpu())
    return torch.cat(cohorts), results, sizes


def recipient_errors(raw, target, ids, tier, cameras, device, chunk):
    """按完整受益点集合和全部测试方向计算物理属性 MSE，沿用原实验的四个属性组。"""
    centers = torch.stack([camera.camera_center for camera in cameras]).to(device)
    points = target[ids]
    variants = {'full': raw['full'][0, ids]}
    variants.update({mode: raw[f'q{tier}_{mode}'][0] for mode in MODES})
    sums = torch.zeros(len(variants), len(FIELDS), device=device, dtype=torch.float64)
    for start in range(0, len(points), chunk):
        part = slice(start, start+chunk)
        source = points[part]
        dirs = camera_directions(source[:, :3], centers)
        for i, pred in enumerate(variants.values()):
            errors = attribute_errors(pred[part], source, dirs)
            sums[i] += torch.stack([errors[key].sum(dtype=torch.float64) for key in FIELDS])
    if not torch.isfinite(sums).all():
        raise FloatingPointError('受益点的属性误差非有限')
    return {key: dict(zip(FIELDS, row)) for key, row in zip(variants, (sums/len(ids)).tolist())}


class RetainedReferences:
    """真实保留点沿用原 PLY 的位置和属性。四次噪声回放共用同一组参考图。"""

    def __init__(self, scene, target):
        self.scene, self.target, self.cache = scene, target, {}

    def get(self, camera):
        device = self.target.device
        if id(camera) not in self.cache:
            source = self.scene.reference.get(camera, device)
            retained = render(self.target, camera, self.scene.degree, self.scene.white_background)
            self.cache[id(camera)] = (source.cpu(), retained.cpu())
            return source, retained
        return tuple(image.to(device) for image in self.cache[id(camera)])


def paired_quality(raw, indices, scene, cameras, device, *, retained=None):
    """每个视角只读一次照片与源图。每个阶段都从同阶段正常结果替换指定受益点。"""
    stages = STAGES[:len(raw['full'])]
    values = {stage: {key: [] for key in raw} for stage in stages}
    components = {}
    scratch = torch.empty_like(raw['full'][0])
    for camera in cameras:
        photo = camera.original_image[:3].to(device)
        if retained is None:
            targets = scene.reference.get(camera, device), photo
        else:
            source, kept = retained.get(camera)
            targets = source, photo, kept
            # PSNR 沿用原单精度评估，MSE 差分与交叉项独立用双精度计算。
            source, kept = source.double(), kept.double()
            removed = source-kept
        for j, stage in enumerate(stages):
            full = raw['full'][j]
            for key in ('full', *indices):
                if key == 'full':
                    current = full
                else:
                    current = scratch.copy_(full)
                    current.index_copy_(0, indices[key], raw[key][j])
                image = render(current, camera, scene.degree, scene.white_background)
                values[stage][key].append(torch.stack([(image-y).square().mean() for y in targets]))
                if retained is not None:
                    image = image.double()
                    source_mse = (image-source).square().mean()
                    kept_mse = (image-kept).square().mean()
                    if key == 'full':
                        normal, normal_source, normal_kept = image, source_mse, kept_mse
                    else:
                        cross = 2*((normal-image)*removed).mean()
                        terms = torch.stack((source_mse-normal_source, kept_mse-normal_kept, cross))
                        components.setdefault((stage, key), []).append(terms)
    for scores in values.values():
        for key, views in scores.items():
            psnr = (-10*torch.stack(views).clamp_min(1.e-12).log10()).cpu()
            if not torch.isfinite(psnr).all():
                raise FloatingPointError('渲染指标非有限')
            scores[key] = dict(zip(PSNR, psnr[:, :2].double().mean(0).tolist()),
                               per_view_source_photo=psnr[:, :2].tolist())
            if retained is not None:
                scores[key].update(retained_psnr=float(psnr[:, 2].double().mean()),
                                   per_view_retained_psnr=psnr[:, 2].tolist())
    return values, components


def decomposition(terms, normal, capped):
    """逐视角核验完整图 MSE 降幅等于保留图 MSE 降幅加删点残差交叉项。"""
    matrix = torch.stack(terms).cpu()
    total, kept, cross = matrix.unbind(1)
    residual = total-kept-cross
    if not torch.isfinite(matrix).all() or residual.abs().max() > 1.e-13:
        raise FloatingPointError('完整图与保留图的 MSE 差分恒等式不成立')
    names = ('source_mse_reduction', 'retained_mse_reduction', 'deletion_cross_term')
    result = dict(zip(names, matrix.mean(0).tolist()), identity_max_abs=float(residual.abs().max()))
    views = []
    for i, values in enumerate(matrix.tolist()):
        row = dict(zip(names, values))
        for j, key in enumerate(PSNR):
            row[key+'_gain_db'] = normal['per_view_source_photo'][i][j] - capped['per_view_source_photo'][i][j]
        row['retained_psnr_gain_db'] = normal['per_view_retained_psnr'][i] - capped['per_view_retained_psnr'][i]
        views.append(row)
    return dict(result, per_view=views)


def gains(quality, errors, components):
    """统一为正值表示正常接收增强消息获益。覆盖补偿的效果单独给出。"""
    effects = {}
    keys = PSNR + ('retained_psnr',) if 'retained_psnr' in quality['before_coverage']['full'] else PSNR
    for key in quality['before_coverage']:
        if key == 'full':
            continue
        tier, mode = key.split('_', 1)
        delta = {}
        if tier in errors:
            mse = errors[tier]
            delta['mse_reduction'] = {k: mse[mode][k]-mse['full'][k] for k in FIELDS}
        for stage, values in quality.items():
            delta[stage] = {k+'_gain_db': values['full'][k]-values[key][k] for k in keys}
            if (stage, key) in components:
                delta[stage].update(decomposition(components[stage, key], values['full'], values[key]))
        effects[key] = delta
    if 'after_coverage' in quality:
        effects['coverage'] = {k+'_gain_db': quality['after_coverage']['full'][k]
                              - quality['before_coverage']['full'][k] for k in keys}
    return effects


@torch.no_grad()
def score_trial(scene, target, cohorts, buffers, device, chunk, *, retained=None):
    raw = {key: torch.cat(parts, dim=1).to(device) for key, parts in buffers.items()}
    if len(target) != len(cohorts) or raw['full'].shape[1] != len(target):
        raise ValueError('保留点原始顺序与译码行数不一致')
    errors, indices = {}, {}
    for tier in TIERS:
        ids = torch.where(cohorts == tier)[0].to(device)
        if not len(ids):
            continue
        for mode in (MODES if retained is None else ('high_all',)):
            key = f'q{tier}_{mode}'
            if raw[key].shape[1] != len(ids):
                raise ValueError('补丁与受益点数不一致')
            indices[key] = ids
        if retained is None:
            errors[f'q{tier}'] = recipient_errors(raw, target, ids, tier, scene.test_cameras, device, chunk)
    quality, components = paired_quality(raw, indices, scene, scene.test_cameras, device, retained=retained)
    result = dict(quality=quality, gains=gains(quality, errors, components))
    if retained is None:
        result['attribute_mse_before_coverage'] = errors
    return result


def mean_metrics(rows):
    if isinstance(rows[0], dict):
        return {key: (max(row[key] for row in rows) if key == 'identity_max_abs'
                      else mean_metrics([row[key] for row in rows]))
                for key in rows[0] if not key.startswith('per_view')}
    return fmean(rows)


def load_endpoint(rt, run, hashes):
    saved = torch.load(run/'checkpoints/step_001800.pt', map_location='cpu', weights_only=True)
    plan = saved['plan']
    if (saved['family'] != VERSION or plan['version'] != VERSION or plan['source_sha256'] != rt.hash
            or saved['progress']['step'] != 1800 or plan['total_updates'] != 1800
            or plan['reference_noise_sha256'] != hashes or plan['scene_records'] != rt.source['scene_records']
            or plan['semantic_slot'] != rt.source['semantic_slot']
            or any(plan['settings'][k] != getattr(rt.settings, k) for k in ('snr', 'trials', 'seed'))):
        raise ValueError('条件化存档与 G2 底座、场景或噪声不匹配')
    model = upgrade(rt.model)
    if model.layer_config.to_dict() != plan['channel']:
        raise ValueError('条件化信道与存档配置不匹配')
    model.load_state_dict(saved['state'], strict=True)
    complete = read(run/'complete.json')
    if ((complete['version'], complete['step'], complete['codec_id']) != (VERSION, 1800, model.identity())
            or state_digest(model.semantic.state_dict()) != plan['semantic_slot']['state_sha256']):
        raise ValueError('条件化存档与最终测试或固定语义权重不匹配')
    for arm in (rt.model, model):
        check_endpoint(arm)
    return model


def archive(run, name, identity, views, seeds):
    report = read(run/'evaluation/test'/name/'summary.json')
    rows = [r for r in report['rows'] if r['layer'] == 'mixed' and r['path'] == 'awgn']
    if (report['codec_id'] != identity or report['scope'] != 'test' or report['views'] != views
            or [(r['trial'], r['seed']) for r in rows] != list(enumerate(seeds))):
        raise ValueError(f'{name} 的原测试视角、试次或权重不匹配')
    return rows


def profile(rt, run, model, scene, data, layouts, seed, *, retained_reference=False):
    """在同一批真实混档点上，对照原先的合批粒度、较小分片与整批。"""
    path = run/'profile.json'
    previous = read(path)['sizes'] if path.exists() else {}
    if (run/'runtime_sizes.json').exists():
        previous = read(run/'runtime_sizes.json')['sizes']
    old = min(previous.get('eval2', 48), previous.get('eval3', 48))
    count = min(max(96, old), len(data))
    candidates = sorted({min(old, count), count, max(1, count//2), max(1, count//4), max(1, count//8)})

    def execute(groups, n=count):
        ids, (buffers,), _ = reconstruct(model, scene.geometry, data[:n], layouts[:n], rt.settings.snr,
                                        [seed], groups, include_single=not retained_reference)
        return torch.cat([ids.float(), *(torch.cat(buffers[k], dim=1).flatten() for k in sorted(buffers))])

    identity = model.identity()
    with preserved_rng(rt.device):
        execute(1, 1)
        rows, size = measure(rt, 'eval_recipient', candidates, execute, reserve=1024)
    if model.identity() != identity:
        raise RuntimeError('测速改变了模型')
    json_write(rt.out/'profile.json', dict(model=identity, scene=scene.name, prior=old, sample_batches=count,
                                          candidates=rows, selected=size, gpu=torch.cuda.get_device_name()))
    return dict(paired=size)


@torch.no_grad()
def evaluate(rt, model, scene, data, layouts, target, seeds, groups, reference=None, *, retained_reference=False):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    cohorts, trials, batches = reconstruct(model, scene.geometry, data, layouts, rt.settings.snr, seeds, groups,
                                          include_single=not retained_reference)
    torch.cuda.synchronize()
    decoded = time.perf_counter()-start
    counts = {f'q{tier}': int((cohorts == tier).sum()) for tier in TIERS}
    print(scene.name, '受益点', counts, '合批', groups, '译码秒数', round(decoded, 2), flush=True)
    chunk = None if retained_reference else groups*data[0].shape[0]*data[0].shape[1]
    retained = RetainedReferences(scene, target) if retained_reference else None
    metrics, records = [], []
    split = window_splits.get()
    for trial, (seed, buffers) in enumerate(zip(seeds, trials, strict=True)):
        rt.host.headroom('recipient_render', trial, rt.scenes.values())
        values = score_trial(scene, target, cohorts, buffers, rt.device, chunk, retained=retained)
        buffers.clear()
        metrics.append(values)
        row = dict(trial=trial, seed=seed, **values)
        if reference is not None:
            normal = values['quality']['after_coverage']['full']
            diff = {k: normal[k]-reference[trial][k] for k in PSNR}
            row['normal_minus_archive_db'] = diff
            if max(map(abs, diff.values())) > .002:
                raise ValueError(f'{scene.name} 试次 {trial} 未复现原条件化测试，差异 {diff}')
        records.append(row)
        print(scene.name, '试次', trial, '补偿前限制全部高档邻居的照片收益 dB',
              {k: v['before_coverage']['photo_psnr_gain_db'] for k, v in values['gains'].items()
               if k.endswith('high_all')}, flush=True)
    torch.cuda.synchronize()
    return dict(codec_id=model.identity(), recipients=counts,
                cohort_sha256=hashlib.sha256(cohorts.numpy().tobytes()).hexdigest(),
                groups=groups, merged_batches=batches, attribute_chunk=chunk,
                raster_splits=window_splits.get()-split, peak_mib=torch.cuda.max_memory_allocated()/MIB,
                decode_seconds=decoded, seconds=time.perf_counter()-start,
                trials=records, mean=mean_metrics(metrics))


def run_experiment(rt, run, *, retained_reference=False):
    previous = rt.out/'plan.json'
    if previous.exists() and read(previous).get('retained_reference', False) != retained_reference:
        raise ValueError('保留图复核与原邻居消融必须使用不同的输出目录')
    hashes = verify_noise(rt.device)
    conditional = load_endpoint(rt, run, hashes)
    models = {} if retained_reference else dict(initial=rt.model)
    models['conditional_1800'] = conditional
    cfg = rt.settings
    seeds = [cfg.seed+1000+i for i in range(cfg.trials)]
    plan = dict(source_sha256=rt.hash, codec_ids={k: model.identity() for k, model in models.items()},
                scope='test', snr_db=cfg.snr, seeds=seeds, noise_hashes=hashes, layout_seed=cfg.seed+700001,
                delivery='固定 XYZ16、档位、块尺度和属性收包，假定侧信息可靠，仅记录每次属性复符号数',
                population='原混档布局中的全部有高档邻居的 q1、q2 点，按受益点本档分别介入',
                high_base='只将一位最高档邻居截至本档，同档按收包近邻顺序选第一位',
                high_all='将所有高档邻居的属性消息截至本档，保留共同前缀',
                reference='补偿前的属性对照为原 PLY。每档只替换该档受益点，源图为完整原 PLY 渲染',
                gain='MSE 为受限减正常，PSNR 为正常减受限。覆盖补偿为正常分支补偿后减补偿前',
                gpu=torch.cuda.get_device_name(), free_mib=torch.cuda.mem_get_info()[0]//MIB,
                host_mib=proc_memory())
    if retained_reference:
        del plan['high_base']
        plan.update(retained_reference=True,
                    reference='完整图为原 PLY 渲染，保留图为原 PLY 中同一批 q>0 点渲染，照片为原测试相机照片',
                    decomposition='完整图 MSE 降幅 = 保留图 MSE 降幅 + 2·mean[(正常图−截断图)·(完整图−保留图)]',
                    per_view='逐视角顺序与 views 相同。MSE 分解使用双精度，identity_max_abs 记录最大绝对残差')
    json_write(rt.out/'plan.json', plan)
    sizes, results = None, {}
    for name in SCENES:
        scene, cache = rt.load(name)
        views = [str(c.image_name) for c in scene.test_cameras]
        original = archive(run, name, plan['codec_ids']['conditional_1800'], views, seeds)
        layouts = scene_layout(scene, 3, plan['layout_seed'])
        labels = torch.cat([q[ids >= 0] for q, ids in zip(layouts, scene.group_ids, strict=True)])
        target = retained_source(scene, layouts, rt.device)
        data = [d[..., :59] for d in cache.get('resident_batches', cache['batches'])]
        if sizes is None:
            sizes = profile(rt, run, conditional, scene, data, layouts, seeds[0],
                            retained_reference=retained_reference)
        report = dict(views=views, tier_counts=torch.bincount(labels, minlength=4).tolist(),
                      layout_sha256=hashlib.sha256(labels.numpy().tobytes()).hexdigest(),
                      attribute_complex_symbols=int(labels.new_tensor(rt.model.layer_config.rates)[labels].sum()),
                      models={})
        for label, model in models.items():
            print('开始', name, label, flush=True)
            rt.host.headroom('recipient_decode', scenes=rt.scenes.values())
            record = retry_smaller(rt, sizes, ['paired'], lambda: evaluate(
                rt, model, scene, data, layouts, target, seeds, sizes['paired'],
                original if label == 'conditional_1800' else None, retained_reference=retained_reference))
            if (record['codec_id'] != plan['codec_ids'][label] or
                    any(v['cohort_sha256'] != record['cohort_sha256'] for v in report['models'].values())):
                raise ValueError('模型权重发生改变或两个模型的受益点集合不同')
            report['models'][label] = record
            json_write(rt.out/name/'summary.json', report)
        results[name] = report
        json_write(rt.out/'summary.json', dict(plan=plan, scenes=results))
        rt.caches.pop(name)
        rt.scenes.pop(name)
        del scene, cache, data, target
        gc.collect()


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('base', 'manifest', 'run', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--retained-reference', action='store_true',
                        help='仅复核 1800 步模型，加入保留点源图并分解限制全部高档邻居时的 MSE 收益')
    args = parser.parse_args()
    if args.out.resolve() in (args.base.resolve(), args.run.resolve()):
        parser.error('消融输出目录须与底座、条件化训练目录分开')
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    seed_all(42)
    with stable_rasterization():
        run_experiment(Runtime(args.base, args.manifest, args.out), args.run,
                       retained_reference=args.retained_reference)


if __name__ == '__main__':
    main()
