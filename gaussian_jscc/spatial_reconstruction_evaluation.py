"""对齐 q2 完成时的完整属性与坐标 JSCC，配对评估原版、直连重构或跨档调制。"""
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
from .spatial_noise_path_experiment import summarize_paths
from .spatial_noise_paths import Receiver, hop_masks, pack, perturbation_stats, select_queries
from .value_experiment import codec


def verify_pair(base, trial):
    a, b = base['plan'], trial['plan']
    variant = b['channel'].get('spatial_variant')
    low = b['channel'].get('low_modulation', False)
    changed = dict(low_modulation=True) if low else dict(spatial_variant='own_skip')
    if (not a['channel'].get('spatial_content') or 'spatial_variant' in a['channel']
            or 'low_modulation' in a['channel'] or (not low and variant != 'own_skip')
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
    return 'low_modulation' if low else variant


def paired(rows):
    def delta(arm, metric):
        return rows['trial']['means'][arm][metric] - rows['base']['means'][arm][metric]

    result = {arm: {m: delta(arm, m) for m in METRICS} for arm in ('natural', 'finite_attribute')}
    result['gap'] = {m: delta('finite_attribute', m)-delta('natural', m)
                     for m in ('source_psnr', 'photo_psnr')}
    result['regroup_gain'] = {m: delta('point', m)-delta('natural', m)
                              for m in ('source_psnr', 'photo_psnr')}
    return result


class PairedPaths:
    """按基线注意力固定受扰点。第二个模型在相同的接收行和噪声试次上回放。"""
    def __init__(self, scene, specs, cross_tier):
        self.scene, self.specs, self.cross_tier = scene, specs, cross_tier
        self.picks = {}
        self.ids = None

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
        for rows, _, live, z, scales, q, xyz in receiver_batches(first, rx, 32, rx.unit):
            if reference:
                r = Receiver(attr, q, xyz, scales, rx.power, 1)
                mass = r.attention_mass(pack(tx.clean.received[rows, :z.size(-1)], live))
                picks = select_queries(q, r.graph, mass, pack(dc[rows], live),
                                       pack(rand[rows], live).squeeze(-1), mixed=self.cross_tier)
                self.picks[rows.start] = {k: v.cpu() for k, v in picks.items()}
            pair = Receiver(attr, q, xyz, scales, rx.power, 2)
            before, after = torch.cat([pack(t[rows, :z.size(-1)], live) for t in obs]).chunk(2)
            with reuse_decoder_geometry(attr.semantic):
                base = pair.trace(before)
                for name, mask in self.picks[rows.start].items():
                    selected = mask.to(q.device).repeat(2, 1)
                    alt = pair.trace(torch.where(selected[..., None], after, before))
                    hops = hop_masks(pair.graph, pair.q > 0, selected)
                    group = stats.setdefault(name, {})
                    for key, value in perturbation_stats(base, alt, pair, hops, geom).items():
                        group[key] = value + group.get(key, 0)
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
                probe = PairedPaths(scene, specs, mixed and tier == 2)
                rows = {k: check_layout(model, attr, scene, q, config, args, fields, specs, views, probe=probe)
                        for k, attr in attrs.items()}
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
