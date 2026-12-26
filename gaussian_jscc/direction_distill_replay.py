"""同一双分支 q1、坐标 JSCC 收包、属性噪声和验证相机上的 A/B/C 回放。"""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from .allocation import scene_fingerprint
from .budgeted_allocation_evaluation import tier_hash
from .codeword_sensitivity import estimate, scores
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, specs_for
from .context_keep_experiment import photo
from .context_wire_calibration import Transmission
from .context_wire_experiment import receive
from .data import Geometry
from .direction_distillation import exact_replay, frame_statistics, sender_cache, teacher_labels
from .displacement_evaluation import restore_context
from .online_geometry_scene import decoded_scene, receiver_batches, sources
from .online_geometry_training import digest, load, read, write
from .semantic_attribute_codec import reuse_decoder_geometry
from .spatial_noise_paths import Receiver, pack, raw
from .spatial_protection import SCAN_PERCENT, render_errors
from .value_experiment import codec, save


NAMES = ('truck', 'playroom', 'bonsai')


def verify_layout(plan, archive, geometry, scene, specs, fields, labels):
    pilots = plan['pilot_views']
    if (plan['version'] != 'split_q1_directional_power_v1' or plan['scene'] != scene.name
            or plan['geometry'] != geometry or plan['split'] != 'validation' or plan['snr_db'] != 10.
            or plan['rank'] != 4 or plan['target_percent'] != list(SCAN_PERCENT)
            or plan['views'] != list(specs[0].views) or plan['geometry_draw'] != specs[0].draw
            or plan['attribute_draws'] != [s.draw for s in specs]
            or set(pilots).intersection(plan['views']) or not set(pilots) <= set(scene.record['train_view_names'])
            or set(plan['pilot_draws']).intersection(plan['attribute_draws'])
            or archive['tier_sha256'] != tier_hash(labels) or archive['fields'] != fields
            or archive['uses'] != sum(fields.values()) or fields['attributes'] != 8*len(scene.raw)):
        raise ValueError(f'{scene.name} 教师与当前 q1 的收包、视角或开销不匹配')


@dataclass
class Replay:
    scene: object
    tx: object
    rx: object
    views: list
    archive: dict
    cache: object
    noise: torch.Tensor
    gram: torch.Tensor
    draws: tuple
    packet_hash: str

    @property
    def reference(self):
        return self.cache.target.flatten(0, 1)[:self.cache.points]

    @property
    def visible(self):
        return self.cache.visible.flatten()[:self.cache.points]


def real_views(scene, names, device):
    # 参考图和照片在主机只保留一份。按场景搬到 GPU，每档功率共用。
    lookup, ref = scene.views(selected=names)
    return [(lookup[k], ref.get(lookup[k], device).cpu(), photo(lookup[k], 'cpu')) for k in names]


def packet_digest(clean, noise, rx):
    # 同一个种子跨 GPU 可能生成不同的属性噪声和坐标收包。续训前核对实际张量。
    key = sha256()
    for t in (clean, noise, rx.unit, rx.frame, rx.gains, rx.power):
        x = torch.as_tensor(t).detach().cpu().contiguous().numpy()
        key.update(str((x.shape, x.dtype)).encode())
        key.update(x.tobytes())
    return key.hexdigest()


@torch.no_grad()
def frozen_deliveries(args, hashes, *, names=NAMES):
    """复用同一双分支权重、Morton 顺序、方向标签和验证收包，按场景交付。"""
    args.phase = 'check'
    model, _, records, config, _, geometry = codec(args, SCENES[:2])
    state = load(args.teacher/'layer_01.pt')
    rec = state['plan']['scene_records']['bonsai']
    entry = next(s for s in read(args.manifest)['scenes'] if s['name'] == 'bonsai')
    records['bonsai'] = dict(rec, ply_sha256=digest(args.root/entry['ply']))
    attr = restore_context(state, records, torch.device(args.device), through=1)
    if (attr.layer_config.spatial_variant != 'split' or attr.protection is not None
            or attr.direction_sender is not None):
        raise ValueError('需要未插入保护层的双分支 q1')
    print('冻结 q1', attr.identity(), 'step', state['progress']['step'], flush=True)
    for scene in sources(args.manifest, args.root, {k: records[k] for k in names}):
        name = scene.name
        folder = args.teacher/name
        out = args.out/name
        out.mkdir(exist_ok=True)
        plan = read(folder/'plan.json')
        archive = read(folder/'q1.json')
        if (scene_fingerprint(scene.raw[np.argsort(scene.order)]) != state['plan']['scene_records'][name]['fingerprint']
                or plan['checkpoints']['split'][0] != hashes['layer_01.pt']):
            raise ValueError(f'{name} 点云或教师权重发生变化')
        specs = specs_for(scene, 'validation', config, 4, scenes=(*SCENES, 'bonsai'))
        labels = torch.ones(len(scene.raw), dtype=torch.long)
        fields = AllocationUses(scene, labels, 3).fields
        verify_layout(plan, archive, geometry, scene, specs, fields, labels)
        teacher = torch.load(folder/'directions.pt', map_location='cpu', mmap=True, weights_only=True)
        if teacher['plan'] != plan or teacher['training'] != read(folder/'fit.json'):
            raise ValueError(f'{name} 方向文件与归档不一致')
        u, visible = teacher_labels(teacher['frames'], teacher['training']['responsive'])
        del teacher
        tx = Transmission(attr, scene, labels, config.attribute_batch, plan['batch'])
        _, rx = receive(model, attr, scene, tx, plan['geometry_draw'], fields)
        if abs(float(rx.power)-archive['noise_power']) > 1.e-5:
            raise ValueError(f'{name} 坐标链路的噪声估计与历史收包不匹配')
        print(f'{name} 缓存 {len(scene.raw)} 点，有效教师 {int(visible.sum())}，'
              f'实际复信道使用 {sum(fields.values())}', flush=True)
        yield model, attr, scene, tx, rx, plan, archive, u, visible
        del u, visible, rx, tx


@torch.no_grad()
def prepare(args, hashes):
    prepared = {}
    for _, attr, scene, tx, rx, plan, archive, u, visible in frozen_deliveries(args, hashes):
        name = scene.name
        out = args.out/name
        cache = sender_cache(attr, scene, tx, u, visible, plan['batch'])
        del u
        views = real_views(scene, plan['views'], args.device)
        # 仅验证使用。独立相机和独立噪声的雅可比不进入训练。
        path = out/'validation_gram.pt'
        if not path.exists():
            gram = estimate(attr, tx, rx, scene, [cam for cam, _, _ in views], plan['attribute_draws'],
                            plan['validation_probes_per_draw'], args.probe_chunk, plan['selection_seed']+3, 'validation')
            save(path, dict(teacher=hashes[f'{name}/directions.pt'], gram=gram))
            del gram
        saved = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        if saved['teacher'] != hashes[f'{name}/directions.pt']:
            raise ValueError('验证敏感度与教师存档不匹配')
        noise = torch.stack([tx.draw(attr, seed).received-tx.clean.received for seed in plan['attribute_draws']])
        prepared[name] = Replay(scene, tx, rx, views, archive, cache, noise, saved['gram'],
                                tuple(plan['attribute_draws']), packet_digest(tx.clean.received, noise, rx))
    return attr, prepared


@torch.no_grad()
def render_paths(attr, bundle, signals, chunk):
    scene, tx, rx = bundle.scene, bundle.tx, bundle.rx
    geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
    attr.set_scene_geometry(geom)
    trials = len(bundle.noise)
    device = bundle.noise.device
    images = {k: torch.empty(trials, len(scene.raw), scene.raw.shape[-1], device=device) for k in signals}
    for rows, _, live, _, scales, q, xyz in receiver_batches(tx.clean, rx, chunk, rx.unit):
        receiver = Receiver(attr, q, xyz, scales, float(rx.power), trials)
        with reuse_decoder_geometry(attr.semantic):
            for name, signal in signals.items():
                z = pack(signal[:, rows].flatten(0, 1), receiver.q > 0)
                decoded = receiver.trace(z)['semantic']
                images[name][:, rows] = raw(attr, geom, decoded, live, trials)
                del z, decoded
    views = [(c, source.to(device), image.to(device)) for c, source, image in bundle.views]
    return {k: render_errors(points, scene, views).tolist() for k, points in images.items()}


@torch.no_grad()
def check_baseline(attr, bundle, errors, chunk):
    """逐次运行原接收器，检查同卡批量回放。历史跨卡差异单独记录。"""
    tx, rx, scene = bundle.tx, bundle.rx, bundle.scene
    views = [(c, x.to(bundle.noise.device), y.to(bundle.noise.device)) for c, x, y in bundle.views]
    points = []
    for seed, eps in zip(bundle.draws, bundle.noise, strict=True):
        packet = tx.draw(attr, seed)
        if not torch.equal(packet.received-tx.clean.received, eps):
            raise ValueError(f'{scene.name} 验证噪声与实际收包不同')
        points.append(decoded_scene(attr, packet, rx, chunk))
    points.append(decoded_scene(attr, tx.clean, rx, chunk))
    direct = render_errors(torch.stack(points), scene, views).double().cpu()
    actual = torch.as_tensor(errors['natural'], dtype=torch.float64)
    if actual.shape != direct[:, :-1].shape:
        raise ValueError(f'{scene.name} 缺少直接回放视角或噪声试次')
    diff = (10*(actual/direct[:, :-1]).log10()).abs().max()
    if not torch.isfinite(diff) or diff > .01:
        raise ValueError(f'{scene.name} A 组与本机原接收器逐视角最大偏差 {float(diff):.6g} dB')
    errors['zero'] = direct[:, -1:].tolist()
    metrics = dict(replay_max_db=float(diff))
    for key in ('natural', 'zero'):
        old = torch.as_tensor(bundle.archive['mse_view_trial_reference'][key], dtype=torch.float64)
        now = torch.as_tensor(errors[key], dtype=torch.float64)
        if old.shape != now.shape:
            raise ValueError(f'{scene.name} 历史回放视角或试次不匹配')
        delta = 10*(old/now).log10()
        metrics[f'historical_{key}_max_db'] = float(delta.abs().max())
        metrics[f'historical_{key}_delta_db'] = delta.mean((0, 1)).tolist()
    return metrics


def paired_result(path, bundle):
    result = read(path)
    if result.get('packet_hash') != bundle.packet_hash:
        raise ValueError(f'{bundle.scene.name} 续训收包变化，需重新生成配对验证')
    return result


@torch.no_grad()
def evaluate(args, attr, bundle, *, sender=None, step=0):
    name = bundle.scene.name
    out = args.out/name
    fixed = sender is None
    key = 'B' if fixed else 'C'
    path = out/('baseline.json' if fixed else f'step_{step:06}.json')
    if path.exists():
        return paired_result(path, bundle)
    u = bundle.reference if fixed else bundle.cache.predict(sender, args.forward_blocks)
    metrics = frame_statistics(u, bundle.reference, bundle.visible, bundle.gram)
    clean = bundle.tx.clean.received
    signals = {}
    if fixed:
        signals['natural'] = clean+bundle.noise
    audits = {}
    for pct in SCAN_PERCENT:
        label = f'{key}_{pct}'
        signals[label], audits[label] = exact_replay(clean, bundle.noise, u, bundle.reference, pct)
    errors = render_paths(attr, bundle, signals, args.eval_chunk)
    if fixed:
        metrics.update(check_baseline(attr, bundle, errors, args.eval_chunk))
    else:
        baseline = paired_result(out/'baseline.json', bundle)['mse_view_trial_reference']
        errors.update({k: baseline[k] for k in ('natural', 'zero')})
    result = dict(scene=name, step=step, references=['source', 'photo'], **metrics, audit=audits,
                  packet_hash=bundle.packet_hash,
                  fields=bundle.archive['fields'], uses=bundle.archive['uses'],
                  mse_view_trial_reference=errors, **scores(errors))
    write(path, result)
    print(f"{name} step={step} coverage={metrics['validation_coverage']:.4f} "
          f"overlap={metrics['teacher_overlap']:.4f} pairs={metrics['pair_overlap']:.4f} "
          f"source/photo dB " + ' '.join(f"{k} {result['delta'][k][0]:+.4f}/{result['delta'][k][1]:+.4f}"
                                        for k in audits), flush=True)
    return result
