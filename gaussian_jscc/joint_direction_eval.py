"""用实际坐标、量程及块增益收包验证一体化三档模型。"""
from dataclasses import replace
from pathlib import Path
import time

import torch

from .direction_distill_replay import real_views
from .execution_chunks import profile_chunks
from .joint_direction import protocol
from .online_geometry_scene import _decode_batches, decoded_scene
from .online_geometry_training import read, write
from .progressive_power_cache import arguments, delivery, freeze
from .progressive_power_eval import difference, scores
from .spatial_protection import render_errors
from .stable_raster import stable_rasterization


def comparison(archive, plan, measured):
    old = archive['plan']
    keys = ('stage', 'scene', 'ply', 'snr_db', 'split', 'views', 'draws', 'layout', 'tier_hash',
            'uses', 'fields', 'segments', 'geometry_draw', 'checkpoint_step')
    changed = [key for key in keys if old.get(key) != plan.get(key)]
    if changed:
        return dict(unmatched=changed)
    return {path: {name: difference(measured[path], archive[path][name]) for name in ('base', 'protected')}
            for path in ('finite', 'awgn')}


@torch.no_grad()
def evaluate(args):
    started = time.monotonic()
    folder = args.out/f'q{args.stage}'/'eval'/args.scene/args.layout
    folder.mkdir(parents=True, exist_ok=True)
    geo, attr, scene, config, specs, _, plan = freeze(args, False, integrated=True)
    tx, rx, _ = delivery(args, geo, attr, scene, config, specs, plan)
    plan.update(version=protocol()['version'], protection=protocol(),
                comparison='同布局、相机和噪声种子。各模型独立发包及恢复增益。finite 仅关闭属性噪声。')
    views = real_views(scene, plan['views'], args.device)
    packet = tx.draw(attr, plan['draws'][0])
    device = packet.received.device
    def profile(size):
        next(_decode_batches(attr, packet, rx, size, rx.unit))

    chunk = (profile_chunks(device, 'JSCC decode', profile, first=args.chunk,
                            total=len(packet.counts), full_batch=False, repeats=2)
             if args.profile_chunks else args.chunk)
    del packet
    plan['decode_chunk'] = chunk
    write(folder/'plan.json', plan)

    def errors(packet, link):
        points = decoded_scene(attr, packet, link, chunk)
        parts = []
        for j in range(0, len(views), 8):
            subset = [(cam, src.to(device), photo.to(device)) for cam, src, photo in views[j:j+8]]
            parts.append(render_errors([points], scene, subset))
        return torch.cat(parts)

    finite = scores(errors(tx.clean, replace(rx, power=0.)))
    awgn = scores(torch.cat([errors(tx.draw(attr, draw), rx) for draw in plan['draws']], dim=1))
    result = dict(plan=plan, finite=finite, awgn=awgn, gap=difference(finite, awgn))
    if args.archive is not None:
        path = args.archive/f'q{args.stage}'/'eval'/args.scene/args.layout/'complete.json'
        if path.is_file():
            result.update(archive=str(path), delta=comparison(read(path), plan, result))
    result.update(seconds=time.monotonic()-started, peak_mib=torch.cuda.max_memory_allocated()//2**20)
    write(folder/'complete.json', result)
    print(args.scene, args.stage, args.layout, 'AWGN', awgn['mean'], 'finite', finite['mean'],
          'gain', result.get('delta'), flush=True)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--layout', choices=('uniform', 'b80'), required=True)
    parser.add_argument('--archive', type=Path)
    with stable_rasterization(512*2**20):
        evaluate(parser.parse_args())
