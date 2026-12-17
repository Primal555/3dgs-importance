"""在当前坐标和属性 JSCC 收包上标定三段码字修正，使用独立噪声与测试视角复核。"""
import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch

from .allocation_distortion import _target_stats, ssim_map
from .budgeted_allocation_evaluation import tier_hash
from .context_allocation import stress_layout
from .context_allocation_cost import AllocationUses
from .context_curve_experiment import SCENES, specs_for, start, timer
from .context_keep_experiment import photo
from .context_wire_calibration import GRID, TRIALS, Replay, Transmission, apply_factors, select_factors
from .displacement_evaluation import real_cost, reference_views
from .displacement_experiment import base_args
from .online_geometry_scene import decoded_scene, sources
from .online_geometry_training import read, render, write
from .progressive_allocation_codec import checked_tiers
from .value_experiment import codec, save


TRAIN_LAYOUTS = ('q2', 'q3', 'q1', 'mixed')
TEST_LAYOUTS = ('q2', 'q3', 'q1', 'b80')
METRICS = ('source_psnr', 'photo_psnr', 'source_mse', 'photo_mse', 'structure_error')


class TrainingViews:
    """同次收包的所有方案复用 GPU 上的照片、源渲染和 SSIM 窗口统计。"""
    def __init__(self, scene, names, device, objective):
        lookup, ref = scene.views(selected=names)
        self.degree, self.white = ref.degree, ref.white_background
        self.weight = objective.lambda_s
        self.views = []
        for name in names:
            cam = lookup[name]
            target = ref.get(cam, device)
            self.views.append((cam, target, photo(cam, device), _target_stats(target)))

    def __call__(self, raw):
        observations = []
        for cam, target, pic, stats in self.views:
            image = render(raw, cam, self.degree, self.white)
            src, rgb = image-target, image-pic
            psnr = -10*torch.stack([src.square().mean(), rgb.square().mean()]).clamp_min(1e-12).log10()
            structure = (1-ssim_map(image, target, stats).mean()).clamp_min(0)
            mse = (image.double()-target.double()).square().mean()
            observations.append(torch.stack((psnr[0], psnr[1], mse+self.weight*structure)))
        src, pic, loss = torch.stack(observations).mean(0).tolist()
        return dict(source_psnr=src, photo_psnr=pic, loss=loss)


def tiers(scene, key, reference):
    if key == 'mixed':
        return stress_layout(scene, 3, 17291)
    if key == 'b80':
        split = 'transfer' if scene.name == SCENES[-1] else 'test'
        path = reference/split/scene.name/'b80/frozen/tiers.npy'
        return checked_tiers(np.load(path, allow_pickle=False), len(scene.raw), 3)
    return torch.full((len(scene.raw),), int(key[1]), dtype=torch.long)


def receive(model, attr, scene, tx, seed, expected):
    packet = tx.draw(attr, seed)
    rx = model(packet.points, packet.counts, scene.geom, packet.gains, 10., seed,
               gain_counts=packet.gain_counts())
    if real_cost(packet, rx) != expected:
        raise ValueError('分项复信道使用次数与实际坐标和属性链路不符')
    return packet, rx


def verify_trial(archive, draw, layout_hash, fields, actual):
    if (archive['draw'] != draw or archive['tier_sha256'] != layout_hash
            or archive['fields'] != fields or archive['uses'] != sum(fields.values())
            or archive['snr_db'] != 10.):
        raise ValueError('原链路的噪声、档位或计费不一致')
    saved = archive['scores']['learned6']
    if [r['name'] for r in actual['views']] != [r['name'] for r in saved['views']]:
        raise ValueError('当前接收器和归档的测试视角不同')
    # 不同 GPU 使用同一 CUDA 种子时，大张量的噪声可能不同。收益只在本次收包内作差。
    return {m: actual[m]-saved[m] for m in METRICS[:2]}


def report_train(args, attr, packet, rx, clean, measure, row, path):
    baseline = decoded_scene(attr, packet, rx, args.batch)
    row['original'] = measure(baseline)
    # 仅让属性接收器进入有限符号无噪声模式，沿用真实坐标、块增益和邻居。
    row['finite_attribute'] = measure(decoded_scene(attr, clean, replace(rx, power=0.), args.batch))
    cache = Replay(attr, packet, rx, args.batch)
    row['segments'] = {}
    for tier in range(packet.gains.size(1), 0, -1):
        entry = dict(iq_mse=cache.errors(clean, tier), candidates=[])
        row['segments'][str(tier)] = entry
        for i in range(0, len(TRIALS), args.candidates):
            pairs = TRIALS[i:i+args.candidates]
            outputs = cache.scenarios(tier, pairs)
            if not i:
                torch.testing.assert_close(outputs[0], baseline, atol=3.e-5, rtol=3.e-5)
            for j, pair in enumerate(pairs):
                score = measure(outputs[j])
                entry['candidates'].append(dict(factors=list(pair), **score))
            del outputs
            write(path.with_suffix('.progress.json'), row)
        preview = [(v['factors'], round(v['source_psnr'], 4), round(v['photo_psnr'], 4))
                   for v in entry['candidates'][:4]]
        print('train', row['scene'], row['layout'], 'draw', row['draw'], 'segment', tier,
              'own/peer source/photo', preview, flush=True)


def report_test(args, attr, tuned, packet, rx, clean, measure, row, index):
    archive = read(args.archive/row['scene']/row['layout']/f'{index}.json')
    original = measure(decoded_scene(attr, packet, rx, args.batch))
    row['original_minus_archive'] = verify_trial(
        archive, row['draw'], row['tier_sha256'], row['fields'], original)
    finite = measure(decoded_scene(attr, clean, replace(rx, power=0.), args.batch))
    calibrated = measure(decoded_scene(tuned, packet, rx, args.batch))
    row.update(original=original, finite_attribute=finite, calibrated=calibrated)
    print('test', row['scene'], row['layout'], 'draw', row['draw'], 'finite/original/calibrated',
          [[round(s[k], 5) for k in METRICS[:2]] for s in (finite, original, calibrated)], flush=True)


def train_specs(scene, trials):
    names = scene.record['train_view_names']
    if set(names) & set(scene.record['validation_view_names']+scene.record['test_view_names']):
        raise ValueError('训练和评估视角重叠')
    for index in range(trials):
        draw = 1460000000 + SCENES.index(scene.name)*1000000 + index*8192
        yield draw, random.Random(draw).sample(names, 32)


def run_layout(args, models, scene, key, split, tuned=None):
    model, attr, _, config, objective, _ = models
    device = attr.attr_mean.device
    q = tiers(scene, key, args.reference)
    fields = AllocationUses(scene, q, 3).fields
    digest = tier_hash(q)
    folder = args.out/split/scene.name/key
    folder.mkdir(parents=True, exist_ok=True)
    training = split == 'train'
    if training:
        visits = list(train_specs(scene, args.train_trials))
    else:
        specs = specs_for(scene, 'test', config, 3)
        visits = [(s.draw, list(s.views)) for s in specs]
    tx, rows, measure = None, [], None
    for index, (seed, names) in enumerate(visits):
        path = folder/f'{index}.json'
        meta = dict(scene=scene.name, layout=key, split=split, draw=seed, views=names, fields=fields,
                    uses=sum(fields.values()), tier_sha256=digest)
        if path.exists():
            row = read(path)
            if any(row[k] != v for k, v in meta.items()):
                raise ValueError('恢复时发现布局、预算或视角改变')
        else:
            torch.cuda.reset_peak_memory_stats()
            begin = timer(device)
            if tx is None:
                tx = Transmission(attr, scene, q, config.attribute_batch, args.batch)
            packet, rx = receive(model, attr, scene, tx, seed, fields)
            row = dict(**meta, estimated_power=rx.power, delivery_seconds=timer(device)-begin)
            print('received', split, scene.name, key, seed, 'uses', row['uses'], flush=True)
            if training:
                report_train(args, attr, packet, rx, tx.clean, TrainingViews(scene, names, device, objective),
                             row, path)
            else:
                if measure is None:
                    measure = reference_views(scene, specs[0], device, objective=objective, only_spec=True)
                report_test(args, attr, tuned, packet, rx, tx.clean, measure, row, index)
            del packet, rx
            row.update(seconds=timer(device)-begin, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                       reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            write(path, row)
            print('saved', path, 'seconds', round(row['seconds'], 1), 'peak MiB', round(row['peak_mib']), flush=True)
        rows.append(row)
    return rows


def summarize(rows):
    keys = ('original', 'calibrated', 'finite_attribute')
    result = {k: {m: mean(r[k][m] for r in rows) for m in METRICS} for k in keys}
    result.update(uses=rows[0]['uses'], fields=rows[0]['fields'], tier_sha256=rows[0]['tier_sha256'],
                  views=len(rows[0]['views']), trials=len(rows))
    for key in keys[1:]:
        result[key+'_minus_original'] = {m: [r[key][m]-r['original'][m] for r in rows] for m in METRICS}
    return result


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    args.phase = 'check'
    models = codec(args, SCENES)
    _, attr, records, _, _, identity = models
    archive = read(args.archive/'plan.json')
    ply = {k: v['ply_sha256'] for k, v in records.items()}
    if (archive['version'] != 'context_center_transfer_v1' or archive['split'] != 'test'
            or archive['trials'] != 3 or archive['ply_sha256'] != ply
            or archive['test_views'] != {k: r['test_view_names'] for k, r in records.items()}
            or identity['snapshot_step'] != 8000
            or any(archive[k] != v for k, v in identity.items() if k != 'snapshot_step')):
        raise ValueError('需要与当前联合链路相符的中心精修测试归档')
    plan = dict(version='context_wire_calibration_v1', identity=identity, ply=ply, batch=args.batch,
                candidates=args.candidates, grid=list(GRID), train_scenes=list(SCENES[:2]),
                train_layouts=list(TRAIN_LAYOUTS), train_trials=args.train_trials, train_views=32,
                test_layouts=list(TEST_LAYOUTS), test_scenes=list(SCENES), test_trials=3,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                selection='mean of (source MSE + structure error / 3) / original loss on train views',
                finite_attribute='noiseless attribute symbols, measured geometry and gains')
    start(args, plan)
    print('ready', identity['endpoint'], args.batch, args.candidates, flush=True)
    train = []
    scenes = list(sources(args.manifest, args.root, {k: records[k] for k in SCENES[:2]}))
    for key in TRAIN_LAYOUTS:
        for scene in scenes:
            train.extend(run_layout(args, models, scene, key, 'train'))
    del scenes
    choice = select_factors(train)
    write(args.out/'selection.json', choice)
    tuned = deepcopy(attr)
    apply_factors(tuned, choice['factors'])
    save(args.out/'receiver.pt', dict(identity=identity, factors=choice['factors'],
                                      wire_repair=tuned.wire_repair.state_dict()))
    print('shared factors', choice['factors'], flush=True)
    results = {}
    for scene in sources(args.manifest, args.root, records, evaluation=True):
        results[scene.name] = {}
        for key in TEST_LAYOUTS:
            rows = run_layout(args, models, scene, key, 'test', tuned)
            results[scene.name][key] = summarize(rows)
            write(args.out/'progress.json', results)
    write(args.out/'complete.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    base_args(parser)
    for key in ('attribute', 'snapshot', 'gain-checkpoint', 'center-run', 'reference', 'archive'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--batch', type=int, default=192)
    parser.add_argument('--candidates', type=int, default=8)
    parser.add_argument('--memory-fraction', type=float, default=.82)
    parser.add_argument('--train-trials', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.device != 'cuda' or min(args.batch, args.candidates, args.train_trials) < 1:
        parser.error('需要 CUDA，块数、并行方案数和试次数须为正')
    run(args)
