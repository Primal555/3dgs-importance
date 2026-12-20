"""固定同一份坐标 JSCC 收包，交叉测量属性噪声、接收条件和收发端空间交互。"""
import argparse
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .allocation import scene_fingerprint
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, specs_for, start
from .context_wire_calibration import Transmission
from .context_wire_experiment import METRICS, receive
from .displacement_evaluation import reference_views, restore_attribute_state
from .displacement_experiment import base_args
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import digest, load, read, write
from .progressive_attribute_channel import THREE_FAMILY, THREE_RATES, LayerConfig
from .value_experiment import codec


def zero_neighbor_difference(module, inputs):
    """原融合层的三段输入依次为自身、邻域差值、条件。保留原图及有效邻居掩码。"""
    own, difference, condition = inputs[0].chunk(3, dim=-1)
    return (torch.cat((own, torch.zeros_like(difference), condition), -1),)


@contextmanager
def exchange(mappings, enabled, *, isolate_neighbors=False):
    """仅干预残差块内部的交互，外围属性消息和码字恢复保持原样。"""
    hooks = []
    try:
        if not enabled:
            for mapping in mappings:
                for layer in mapping.exchange:
                    if isolate_neighbors:
                        hooks.append(layer.fuse.register_forward_pre_hook(zero_neighbor_difference))
                    else:
                        hooks.append(layer.register_forward_hook(lambda module, inputs, output: inputs[:2]))
        yield
    finally:
        for hook in hooks:
            hook.remove()


def stage(saved):
    p, progress = saved['plan'], saved['progress']
    cfg = LayerConfig(**p['channel'])
    index, step = progress['phase_index'], progress['phase_step']
    phase = p['schedule'][index]
    if (p['version'] != THREE_FAMILY or saved['family'] != p['version']
            or not (cfg.spatial_content and cfg.wire_repair and cfg.attribute_context)
            or cfg.rates != THREE_RATES or p['settings']['snr'] != 10.
            or phase['phase'] != 'render' or phase['stage'] not in (1, 2, 3)
            or not 0 < step <= phase['steps']
            or progress['step'] != sum(s['steps'] for s in p['schedule'][:index])+step):
        raise ValueError('需要内部空间交互组在渲染阶段保存的有效进度')
    return dict(tier=phase['stage'], render_step=step, render_total=phase['steps'],
                global_step=progress['step'])


def paired_effects(rows):
    def stat(arm):
        return {k: mean(row['scores'][arm][k] for row in rows) for k in METRICS}
    avg = {arm: stat(arm) for arm in rows[0]['scores']}

    def diff(left, right):
        return {m: avg[left][m]-avg[right][m] for m in METRICS}
    cross = {pair: diff(*pair) for pair in ('BA', 'DC', 'CA', 'DB', 'DA') if all(k in avg for k in pair)}
    split = {}
    for key in ('A', 'D'):
        tx, rx, off = [key+'_'+k for k in ('tx', 'rx', 'off')]
        split[key] = dict(tx_given_rx=diff(key, rx), rx_given_tx=diff(key, tx),
                          tx_alone=diff(tx, off), rx_alone=diff(rx, off), both=diff(key, off),
                          interaction={m: avg[key][m]-avg[tx][m]-avg[rx][m]+avg[off][m] for m in METRICS})
    return dict(means=avg, receiver_changes=cross, spatial_changes=split, trials=len(rows))


def evaluate_packet(attr, tx, packet, rx, batch, measure, *, sender, isolate_neighbors=False):
    clean_mode = replace(rx, power=0.)
    scores = {}
    for receiver in (True, False):
        suffix = ('' if receiver else '_tx') if sender else ('_rx' if receiver else '_off')
        with exchange(attr.decoders, receiver, isolate_neighbors=isolate_neighbors):
            # 同一对观测。条件只切换属性接收端，绝不重算坐标、量程或增益。
            pairs = [('A', tx.clean, clean_mode), ('D', packet, rx)]
            if sender and receiver and not isolate_neighbors:
                pairs += [('B', tx.clean, rx), ('C', packet, clean_mode)]
            for name, observed, mode in pairs:
                scores[name+suffix] = measure(decoded_scene(attr, observed, mode, batch))
    return scores


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.phase = 'check'
    model, _, records, config, objective, geometry = codec(args, SCENES[:2])
    saved = load(args.checkpoint)
    info = stage(saved)
    name = 'bonsai'
    entry = next(s for s in read(args.manifest)['scenes'] if s['name'] == name)
    records[name] = dict(saved['plan']['scene_records'][name], ply_sha256=digest(args.root/entry['ply']))
    attr = restore_attribute_state(saved, records, args.device)
    # 坐标模型的归档只含 PLY 的文件摘要，点云指纹由属性训练归档提供。
    fingerprints = {k: saved['plan']['scene_records'][k]['fingerprint'] for k in records}
    del saved
    plan = dict(version='spatial_cross_v1', stage=info, sha256=digest(args.checkpoint),
                codec=attr.identity(), geometry=geometry, trials=4, batch=args.batch, snr_db=10.,
                scenes=list(records), split='validation', layout='q'+str(info['tier']),
                receiver='A/C zero, B/D estimated variance from the same decoded JSCC gain copies',
                physical='A/B clean attribute, C/D identical 10 dB attribute noise',
                toggles='tx/rx/off retain encoder/decoder/neither exchange. Sender proxy decoder stays intact',
                cost='actual JSCC complex channel uses. Public tier order and block lengths')
    if args.isolate_neighbors:
        plan.update(version='spatial_difference_v1', receiver='A zero, D estimated attribute noise variance',
                    physical='A clean attributes, D 10 dB AWGN, same received coordinates and gains',
                    toggles='tx/rx/off retain neighbor differences on encoder/decoder/neither. '
                            'Own features, condition, valid masks and sender proxy decoder retained.')
    start(args, plan)
    print(info, flush=True)
    results = {}
    for scene in sources(args.manifest, args.root, records):
        if scene_fingerprint(scene.raw[np.argsort(scene.order)]) != fingerprints[scene.name]:
            raise ValueError('场景点云与检查点不匹配')
        q = torch.full((len(scene.raw),), info['tier'], dtype=torch.long)
        specs = specs_for(scene, 'validation', config, plan['trials'], scenes=(*SCENES, name))
        fields = AllocationUses(scene, q, 3).fields
        measure = reference_views(scene, specs[0], args.device, objective=objective, only_spec=True)
        paths = [args.out/f'{scene.name}_{i}.json' for i in range(len(specs))]
        rows = []
        for spec, path in zip(specs, paths):
            meta = dict(draw=spec.draw, fields=fields, uses=sum(fields.values()), views=list(spec.views))
            row = read(path) if path.exists() else dict(meta, scores={}, rx_power={})
            if any(row[k] != value for k, value in meta.items()):
                raise ValueError('续测时成本、视角或噪声不同')
            rows.append(row)
        for sender in (True, False):
            key = 'tx_on' if sender else 'tx_off'
            with exchange(attr.encoders, sender, isolate_neighbors=args.isolate_neighbors):
                tx = Transmission(attr, scene, q, config.attribute_batch, args.batch)
            for i, (row, path) in enumerate(zip(rows, paths)):
                if key in row['rx_power']:
                    continue
                # 更改发送端时重算码字与增益，按原槽位和同一随机种子重建全部噪声。
                packet, rx = receive(model, attr, scene, tx, row['draw'], fields)
                row['scores'].update(evaluate_packet(attr, tx, packet, rx, args.batch, measure, sender=sender,
                                                     isolate_neighbors=args.isolate_neighbors))
                row['rx_power'][key] = float(rx.power)
                write(path, row)
                print(scene.name, key, i, {k: round(v['photo_psnr'], 4) for k, v in row['scores'].items()}, flush=True)
                del packet, rx
            del tx
        results[scene.name] = paired_effects(rows)
        write(args.out/'progress.json', results)
        del measure
    if set(results) != set(records):
        raise ValueError('缺少验证场景')
    write(args.out/'complete.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'checkpoint'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--memory-fraction', type=float, default=.32)
    parser.add_argument('--isolate-neighbors', action='store_true',
                        help='只将内部空间交互的邻域差值清零，保留自身调制')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
