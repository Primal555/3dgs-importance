"""对齐 q2 完成时的完整属性与坐标 JSCC，配对评估空间交互和局部几何实验。"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .allocation import scene_fingerprint
from .budgeted_allocation_evaluation import tier_hash
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, specs_for, start
from .context_keep_experiment import photo
from .data import Geometry
from .displacement_evaluation import restore_context
from .displacement_experiment import base_args
from .online_geometry_scene import receiver_batches, sources
from .online_geometry_training import digest, load, read, write
from .progressive_attribute_channel import state_digest
from .progressive_attribute_experiment import _same_q1_inputs
from .spatial_error_correlation import METRICS, check_layout, validation_layout
from .semantic_attribute_codec import reuse_decoder_geometry
from .spatial_noise_path_experiment import image_response, summarize_paths
from .spatial_noise_paths import Receiver, hop_masks, pack, perturbation_stats, raw, select_queries
from .surface_geometry import surface_errors, surface_features
from .value_experiment import codec


def verify_pair(base, trial):
    a, b = base['plan'], trial['plan']
    variant = b['channel'].get('spatial_variant')
    low = b['channel'].get('low_modulation', False)
    surface_loss = 'surface_consistency' in b
    changed = dict(low_modulation=True) if low else ({} if surface_loss else dict(spatial_variant=variant))
    if (not a['channel'].get('spatial_content') or 'spatial_variant' in a['channel']
            or 'low_modulation' in a['channel'] or 'surface_consistency' in a
            or sum([low, surface_loss, variant in ('own_skip', 'surface')]) != 1
            or (surface_loss and b['surface_consistency'].get('gradient_ratio') != .1)
            or (variant == 'surface') != ('surface' in b.get('spatial_content', {}))
            or b['channel'] != {**a['channel'], **changed} or not _same_q1_inputs(a, b)
            or any(k in p for k in ('noise_render_feedback', 'wire_recalibration') for p in (a, b))
            or b['schedule'] != a['schedule'][:4] or b['total_updates'] != 38244
            or any(a.get(k) != b.get(k) for k in ('wire_repair', 'attribute_context', 'local_response',
                          'render_stability', 'objective', 'bootstrap_objective'))):
        raise ValueError('需要与原版空间交互组前两档严格配对的重构存档')
    frozen = ('semantic.',)
    if low:
        frozen += ('encoders.0.', 'decoders.0.', 'attribute_context.0.', 'wire_repair.layers.0.')
    if len({state_digest({k: v for k, v in p['state'].items() if k.startswith(frozen)})
            for p in (base, trial)}) != 1:
        raise ValueError('冻结权重不一致')
    return 'low_modulation' if low else ('surface_loss' if surface_loss else variant)


def paired(rows):
    def delta(arm, metric):
        return rows['trial']['means'][arm][metric] - rows['base']['means'][arm][metric]

    result = {arm: {m: delta(arm, m) for m in METRICS} for arm in ('natural', 'finite_attribute')}
    result['gap'] = {m: delta('finite_attribute', m)-delta('natural', m)
                     for m in ('source_psnr', 'photo_psnr')}
    result['regroup_gain'] = {m: delta('point', m)-delta('natural', m)
                              for m in ('source_psnr', 'photo_psnr')}
    return result


def surface_stats(actual, exact, code, pred, target, xyz):
    """固定同一份干净属性码字和块增益，只更换 q1 解码器看到的坐标。"""
    a = actual.attention_weights(code)
    b = exact.attention_weights(code)
    graph = actual.graph
    h, _, back, dot, ci, cj, _ = surface_features(graph).unbind(-1)
    surface_features(exact.graph)
    # 阈值只用于分组统计，不参与训练、选边或推理。
    trusted = graph.valid & (ci >= .15) & (cj >= .15)
    aligned = trusted & (dot >= .85) & (h <= .15) & (back <= .15)
    live = actual.q > 0
    left, right = graph.planes, exact.graph.planes
    conf = left.confidence*right.confidence
    similarity = (left.normal*right.normal).sum(-1).abs().clamp_max(1.)
    # 两次收包的邻居可能换序或缺失。按原块内点号对齐后计算总变差距离。
    def dense(g, weights):
        return a.new_zeros(*live.shape, live.size(1)).scatter_add_(2, g.ids, weights)
    shift = (dense(graph, a)-dense(exact.graph, b)).abs().sum(-1)*.5
    coverage, thickness, mass = surface_errors(pred, target, graph, live, xyz)
    return torch.stack([live.sum(), left.confidence.sum(), right.confidence.sum(), conf.sum(),
                        (similarity*conf).sum(), shift.sum(), a.sum(), (a*aligned).sum(),
                        (a*(trusted & ~aligned)).sum(), (a*~trusted).sum(),
                        mass, mass*coverage, mass*thickness]).double()


def summarize_surface(stats):
    if not torch.isfinite(stats).all():
        raise FloatingPointError('局部几何统计出现非有限值')
    n, rx, tx, joint, agreement, shift, total, aligned, cross, weak, w, cov, thick = stats.tolist()
    return dict(rx_confidence=rx/n, tx_confidence=tx/n, normal_agreement=agreement/joint if joint else None,
                attention_tv=shift/n, aligned_mass=aligned/total if total else None,
                cross_mass=cross/total if total else None, uncertain_mass=weak/total if total else None,
                coverage_error=cov/w if w else None, thickness_error=thick/w if w else None)


class PairedPaths:
    """按基线注意力固定受扰点。第二个模型在相同的接收行和噪声试次上回放。"""
    def __init__(self, scene, specs, cross_tier, *, surface_views=None):
        self.scene, self.specs, self.cross_tier = scene, specs, cross_tier
        self.picks = {}
        self.ids = None
        self.surface_views = surface_views
        self.diagnostics = None

    def __call__(self, attr, tx, first, rx):
        reference = self.ids is None
        if reference:
            self.ids = tx.ids.cpu()
            rand = torch.rand(len(tx.ids), 1, generator=torch.Generator().manual_seed(self.specs[0].draw))
            rand = rand.to(tx.ids.device)
            dc = self.scene.raw[self.ids, 11:14].to(tx.ids.device)
        elif not torch.equal(self.ids, tx.ids.cpu()):
            raise ValueError('受检模型的收包顺序发生改变')
        geom = Geometry(rx.frame[:3], rx.frame[3:], 16)
        attr.set_scene_geometry(geom)
        obs = [first.received]+[tx.draw(attr, s.draw).received for s in self.specs[1:]]
        stats = {}
        surface = self.surface_views is not None
        if surface:
            sums = 0
            samples = {k: torch.empty(2, len(tx.ids), 59) for k in ('base', 'popular')}
            masks = dict(popular=torch.empty(len(tx.ids), dtype=torch.bool))
            source = self.scene.raw[self.ids]
            points = torch.as_tensor(first.points, device=rx.unit.device, dtype=rx.unit.dtype)
        for rows, _, live, z, scales, q, xyz in receiver_batches(first, rx, 32, rx.unit):
            if reference or surface:
                r = Receiver(attr, q, xyz, scales, rx.power, 1)
                code = pack(tx.clean.received[rows, :z.size(-1)], live)
            if reference:
                mass = r.attention_mass(code)
                picks = select_queries(q, r.graph, mass, pack(dc[rows], live),
                                       pack(rand[rows], live).squeeze(-1), mixed=self.cross_tier)
                self.picks[rows.start] = {k: v.cpu() for k, v in picks.items()}
            pair = Receiver(attr, q, xyz, scales, rx.power, 2)
            before, after = torch.cat([pack(t[rows, :z.size(-1)], live) for t in obs]).chunk(2)
            with reuse_decoder_geometry(attr.semantic):
                base = pair.trace(before)
                if surface:
                    pred = raw(attr, geom, base['semantic'], live, 2)
                    samples['base'][:, rows].copy_(pred)
                    attr.set_scene_geometry(self.scene.geom)
                    exact = Receiver(attr, q, pack(points[rows], live), scales, rx.power, 1)
                    attr.set_scene_geometry(geom)
                    sums = sums + surface_stats(r, exact, code, pred[0], source[rows].to(q.device),
                                                 xyz*attr.neighbor.scene_span)
                for name, mask in self.picks[rows.start].items():
                    selected = mask.to(q.device).repeat(2, 1)
                    alt = pair.trace(torch.where(selected[..., None], after, before))
                    if surface and name == 'popular':
                        masks[name][rows] = mask[live.cpu()]
                        samples[name][:, rows].copy_(raw(attr, geom, alt['semantic'], live, 2))
                    hops = hop_masks(pair.graph, pair.q > 0, selected)
                    group = stats.setdefault(name, {})
                    for key, value in perturbation_stats(base, alt, pair, hops, geom).items():
                        group[key] = value + group.get(key, 0)
        if surface:
            self.diagnostics = dict(surface=summarize_surface(sums),
                                    perturbation=image_response(samples, masks, self.surface_views,
                                                                self.scene, rx.unit.device))
        return summarize_paths(stats)


@torch.no_grad()
def run(args):
    if not 0 < args.memory_fraction <= 1 or min(args.batch, args.repeats) <= 0:
        raise ValueError('检查显存比例、批量和置换次数')
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.phase = 'check'
    model, _, records, config, _, geometry = codec(args, SCENES)
    base, trial = load(args.baseline), load(args.trial)
    variant = verify_pair(base, trial)
    p = base['plan']
    entry = next(s for s in read(args.manifest)['scenes'] if s['name'] == 'bonsai')
    records['bonsai'] = dict(p['scene_records']['bonsai'], ply_sha256=digest(args.root/entry['ply']))
    attrs = {name: restore_context(saved, records, args.device, through=2)
             for name, saved in (('base', base), ('trial', trial))}
    plan = dict(version='spatial_reconstruction_pair_v1', variant=variant, checkpoints=[digest(args.baseline),
                digest(args.trial)], batch=args.batch, geometry=geometry, snr_db=10., split='test',
                trials=4, repeats=args.repeats, scenes=list(records), layout_seed=p['settings']['seed']+700001,
                cost='complex uses per actual JSCC packet, public tier order and block lengths',
                paths='same points chosen on the baseline, replace attribute draws 0 with 2 and 1 with 3',
                change='trial minus base, gap is finite_attribute minus natural PSNR',
                geometry_scope='same noise seed across codecs, fixed within each codec and layout')
    surface = variant in ('surface', 'surface_loss')
    if surface:
        plan['surface_probe'] = dict(attention='q1 decoder exchange 1, fixed clean attribute symbols',
                                     thresholds=dict(confidence=.15, abs_dot=.85, height=.15),
                                     shape='AWGN draw 0, source PLY, received geometry',
                                     images='popular points, identical baseline picks, two noise pairs')
    start(args, plan)
    progress = {}
    for scene in sources(args.manifest, args.root, records, evaluation=True):
        record = p['scene_records'][scene.name]
        if scene_fingerprint(scene.raw[np.argsort(scene.order)]) != record['fingerprint']:
            raise ValueError('原点云不一致')
        specs = specs_for(scene, 'test', config, 4, scenes=(*SCENES, 'bonsai'))
        lookup, ref = scene.views(selected=specs[0].views)
        views = [(lookup[k], ref.get(lookup[k], args.device), photo(lookup[k], args.device))
                 for k in specs[0].views]
        for tier, mixed in ((1, False), (1, True), (2, False), (2, True)):
            label = f'{scene.name}_q{tier}' + ('_mixed' if mixed else '')
            q = validation_layout(scene, tier, mixed, p['settings']['seed'],
                                  blocks_per_batch=record['blocks_per_batch'])
            fields = AllocationUses(scene, q, 3).fields
            meta = dict(uses=sum(fields.values()), fields=fields, tier_sha256=tier_hash(q),
                        views=list(specs[0].views), draws=[s.draw for s in specs])
            path = args.out/f'{label}.json'
            if path.exists():
                result = read(path)
                if any(result[k] != v for k, v in meta.items()):
                    raise ValueError('检查续测布局、视角和计费')
            else:
                probe = PairedPaths(scene, specs, mixed and tier == 2, surface_views=views if surface else None)
                rows = {}
                for k, attr in attrs.items():
                    rows[k] = check_layout(model, attr, scene, q, config, args, fields, specs, views, probe=probe)
                    if surface:
                        rows[k].update(probe.diagnostics)
                result = dict(**meta, rows=rows, delta=paired(rows))
                write(path, result)
            progress[label] = dict(uses=result['uses'], delta=result['delta'])
            write(args.out/'progress.json', progress)
            print(label, progress[label], flush=True)
        del views, lookup, ref
    write(args.out/'complete.json', progress)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'baseline', 'trial'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--memory-fraction', type=float, default=.5)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
