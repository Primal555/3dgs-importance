"""在相同接收噪声下评测 q2 协同，分开记录点对干预和整包交付。"""
import copy
import hashlib
import json
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import TemporaryDirectory

import torch

from .attribute_center_probe import center_layout, measure
from .attribute_residual_sharing import ARMS
from .modular_experiment import json_write
from .pointnet_context import gather
from .position_delivery import delivered_positions
from .progressive_attribute_evaluation import deliver_packet
from .progressive_attribute_experiment import cache_scene
from .progressive_attribute_packet import export_packet, receive_packet


PRIMARY = 'A1B2'
LAYOUTS = (PRIMARY, 'A1B1', 'A2B1', 'A2B2')
KEYS = ('source_psnr', 'photo_psnr', 'source_mse', 'photo_mse')


def pair_masks(q, ids, valid):
    """A 为 q1，B 为 q2。每点只取相互选中的最近异档邻居，配对不重叠。"""
    other = gather(q, ids)
    different = valid & (q > 0)[..., None] & (other > 0) & (other != q[..., None])
    first = different.long().argmax(-1, keepdim=True)
    index = ids.gather(-1, first).squeeze(-1)
    partner = torch.where(different.any(-1), index, -1)
    matched = (partner >= 0) & (gather(partner, index) == torch.arange(q.shape[1], device=q.device))
    return matched & (q == 1), matched & (q == 2)


@torch.no_grad()
def pair_layouts(model, scene):
    device = next(model.parameters()).device
    layouts = {k: [] for k in LAYOUTS}
    selected = []
    for f, rows in zip(scene.groups, scene.group_ids):
        active = (rows >= 0).to(device)
        xyz = delivered_positions(f[..., :3].to(device), active.long(), model.cfg)
        ids, valid, _ = model.neighbor.neighborhood(xyz, active)
        q = center_layout(xyz*scene.geometry.span.to(device), active, ids).clamp_max(2)
        a, b = pair_masks(q, ids, valid)
        selected.append(torch.stack((a[active], b[active])).cpu())
        for name in layouts:
            mapped = torch.where(a, int(name[1]), torch.where(b, int(name[3]), q))
            layouts[name].append(mapped.cpu())
    a, b = torch.cat(selected, dim=1)
    if not a.any() or a.sum() != b.sum() or len(a) != len(scene.raw):
        raise RuntimeError('配对数量或场景点序不一致')
    return layouts, a, b


def interventions(held, changed, a, b):
    # 只替换接收端最终的渲染属性，其余点逐位沿用保留组。
    return {name: torch.where(mask[:, None], changed, held) for name, mask in [('A_only', a), ('B_only', b)]}


def compare_layouts(values):
    low = values['A2B1']-values['A1B1']
    high = values['A2B2']-values['A1B2']
    return dict(drop_cost_B1=low, drop_cost_B2=high, drop_cost_reduction=low-high,
                equal_symbols_A1B2_vs_A2B1=values['A1B2']-values['A2B1'])


def delivery_summary(results):
    success = [r['metrics'] for r in results if r['status'] == 'success']
    return dict(attempts=len(results), successes=len(success), success_rate=len(success)/len(results),
                uses_per_attempt=[r['total_channel_uses'] for r in results],
                conditional={k: fmean(s[k] for s in success) for k in KEYS} if success else None)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def summarize(out, specs, settings):
    report = {}
    for spec in specs:
        scene = spec['name']
        root = out/'evaluation'/scene
        result = report[scene] = {}
        for path in ('awgn', 'finite_noiseless'):
            count = settings.trials if path == 'awgn' else 1
            rows = {layout: [read(root/layout/f'{path}_{i}.json') for i in range(count)] for layout in LAYOUTS}
            for i in range(count):
                if len({rows[l][i]['seed'] for l in LAYOUTS}) != 1:
                    raise ValueError('跨布局噪声未配对')
            stats = {}
            for key in KEYS[:2]:
                arms = {}
                for arm in ARMS:
                    v = {layout: [r['arms'][arm]['metrics'][key] for r in rows[layout]] for layout in LAYOUTS}
                    values = {l: fmean(x) for l, x in v.items()}
                    deltas = [compare_layouts({l:x[i] for l,x in v.items()}) for i in range(count)]
                    arms[arm] = dict(means=values, **compare_layouts(values),
                                     reduction_std=pstdev(d['drop_cost_reduction'] for d in deltas))
                    if arm != 'hold':
                        for cohort in ('A_only', 'B_only'):
                            arms[arm][cohort] = fmean(r['arms'][arm][cohort][key]-r['arms']['hold']['metrics'][key]
                                                     for r in rows[PRIMARY])
                d = [r['arms']['residual']['metrics'][key]-r['arms']['control']['metrics'][key] for r in rows[PRIMARY]]
                stats[key] = dict(arms=arms, residual_minus_control=d, mean=fmean(d), std=pstdev(d))
            result[path] = dict(metrics=stats, uses={l: {a: t[0]['arms'][a]['accounting']['total_channel_uses']
                                                   for a in ARMS} for l,t in rows.items()})
        result['actual_A1B2'] = {arm: delivery_summary(
            [read(root/'delivery'/arm/str(i)/'result.json') for i in range(settings.trials)]) for arm in ARMS}
    json_write(out/'summary.json', report)


@torch.no_grad()
def evaluate(models, scene, settings, out, validation=False, *, validation_trials=1, reuse_hold=None):
    if next(iter(models)) != 'hold':
        raise ValueError('局部干预需要先解码原始保留组')
    for model in models.values():
        model.eval().set_scene_geometry(scene.geometry)
    root = out/scene.name
    root.mkdir(parents=True, exist_ok=True)
    views = copy.copy(scene)
    if validation:
        views.test_cameras = scene.val_cameras
    photos = [cam.original_image[:3].cpu() for cam in views.test_cameras]
    layouts, a, b = pair_layouts(models['hold'], scene)
    cached = cache_scene(models['hold'], scene)['batches']
    trials = validation_trials if validation else settings.trials
    scope = 'validation' if validation else 'test'
    for layout in (PRIMARY,) if validation else LAYOUTS:
        tiers = layouts[layout]
        table = torch.cat([t[t > 0] for t in tiers])
        digest = hashlib.sha256(table.byte().numpy().tobytes()).hexdigest()
        expected = sum(int((table == i).sum()) * n for i, n in enumerate((0, 8, 24)))
        for i in range(trials+1):
            clean = i == trials
            tag = 'finite_noiseless_0' if clean else f'awgn_{i}'
            seed = 702100+i if validation else settings.seed+1000+(0 if clean else i)
            target = root/layout/(tag+'.json')
            if target.exists():
                old = read(target)
                if (old['scope'] != scope or old['seed'] != seed or old['tier_sha256'] != digest
                        or set(old['arms']) != set(models)):
                    raise ValueError('已有评估记录与当前实验不匹配')
                continue
            rows = {}
            for arm, model in models.items():
                with TemporaryDirectory(dir=out) as tmp:
                    tx = Path(tmp)/'sender'
                    size, cost = export_packet(model, scene, cached, tiers, settings.snr, seed, tx, noiseless=clean)
                    if size['payload_complex_symbols'] != expected:
                        raise RuntimeError('属性发送次数与分档不符')
                    raw = receive_packet(model, tx)
                row = rows[arm] = dict(packet=size, accounting=cost, codec_id=model.identity(),
                                       metrics=measure(raw, views, photos))
                if arm == 'hold':
                    held = raw
                elif layout == PRIMARY:
                    for name, partial in interventions(held, raw, a, b).items():
                        row[name] = measure(partial, views, photos)
                    del partial
                del raw
            del held
            json_write(target, dict(scope=scope, seed=seed, tier_sha256=digest, pairs=int(a.sum()),
                                    tiers=torch.bincount(table, minlength=3).tolist(), arms=rows))
            print(scope, scene.name, layout, tag, '/'.join(models), 'photo',
                  *(round(rows[h]['metrics']['photo_psnr'], 5) for h in models), flush=True)
    if validation:
        return
    # 换档诊断保留可靠侧信息。主布局另用原有数字参照链路核对实际交付。
    for i in range(trials):
        trial = read(root/PRIMARY/f'awgn_{i}.json')
        for arm, model in models.items():
            folder = root/'delivery'/arm/str(i)
            folder.mkdir(exist_ok=True, parents=True)
            if (folder/'result.json').exists():
                continue
            if arm == 'hold' and reuse_hold is not None:
                # 固定底座已实际交付。只有分档、种子、模型、账本和重算画质都相同才复用实测。
                old_root = reuse_hold/'evaluation'/scene.name
                source = read(old_root/PRIMARY/f'awgn_{i}.json')
                ref, now = source['arms'][arm], trial['arms'][arm]
                old_path = old_root/'delivery'/arm/str(i)/'result.json'
                result = read(old_path)
                if (source['seed'] != trial['seed'] or source['tier_sha256'] != trial['tier_sha256']
                        or any(ref[k] != now[k] for k in ('codec_id', 'accounting', 'packet'))
                        or any(abs(ref['metrics'][k]-now['metrics'][k]) > .005 for k in KEYS[:2])
                        or result['total_channel_uses'] != now['accounting']['total_channel_uses']):
                    raise RuntimeError('保留组与历史实测不匹配')
                json_write(folder/'result.json', dict(result, reused_from=str(old_path)))
                continue
            with TemporaryDirectory(dir=folder) as tmp:
                tx, rx = Path(tmp)/'sender', Path(tmp)/'receiver'
                _, cost = export_packet(model, scene, cached, layouts[PRIMARY], settings.snr, trial['seed'], tx)
                old = trial['arms'][arm]
                if cost != old['accounting'] or old['codec_id'] != model.identity():
                    raise RuntimeError('交付计费或权重与配对诊断不一致')
                raw = receive_packet(model, tx)
                metrics = measure(raw, views, photos)
                if any(abs(metrics[k]-old['metrics'][k]) > .005 for k in KEYS[:2]):
                    raise RuntimeError('实际发送与配对诊断的画质不一致')
                torch.cuda.empty_cache()
                result = deliver_packet(model, tx, rx, folder, raw, cost, metrics, settings, i)
                json_write(folder/'result.json', result)
                del raw
