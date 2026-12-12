"""Export the installed JSCC weights for a server without the old experiment directories."""
import argparse
from pathlib import Path

import torch

from .center_detail import detail_network
from .center_full_render import digest
from .center_screen_experiment import load, read
from .data import Geometry, read_ply
from .geometry_rounds_render import upper_models
from .modular_config import ModularCodecConfig
from .online_geometry import OnlineGeometry
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec
from .range_experiment import ENDPOINT, TEACHER, TRAIN
from .receiver_risk_experiment import CONTEXT, LOWER, PARENT, TREE, frozen_models
from .semantic_attribute_codec import SemanticAttributeCodec
from .shared_split_experiment import POINT, load_split
from .sibling_geometry_audit import endpoint


REFRESH = Path('output/receiver_noise_pairs_truck_playroom_20261213/runs/refresh')
VERSION = 'online_geometry_v1'


def export(root, split, out):
    tree, context, point = root/TREE, root/CONTEXT, root/POINT
    fixed, local, scales, prior, frame = frozen_models(root, root/PARENT, root/LOWER, context, tree)
    (ranges, scale, third, moments), net, heads = fixed
    central, other, head, fine = upper_models(root, root/'output/center_screen_stages_20261212')
    if fine.joint or any(not torch.equal(t, other.state_dict()[k]) for k, t in ranges.state_dict().items()):
        raise ValueError('expected matching upper and lower range models and the budget center model')
    ranker, _, gate = load_split(split, tree, context, point)
    gain = detail_network()
    gain.load_state_dict(load(root/'output/center_full_render_truck_20261212/details/final.pt'))
    geo = OnlineGeometry()
    for dest, src in ((geo.center, central), (geo.ranges, ranges), (geo.head, head), (geo.fine, fine),
                      (geo.net, net), (geo.scale, scale), (geo.third, third), (geo.heads, heads),
                      (geo.local, local), (geo.tree, prior), (geo.scale_context, scales),
                      (geo.ranker, ranker), (geo.gate, gate), (geo.frame_curve, frame),
                      (geo.gain_curve, gain[0])):
        dest.load_state_dict(src.state_dict())
    geo.gain_prior.load_state_dict(load(root/PARENT/'gains/prior.pt'))
    geo.mean.copy_(moments['mean'])
    geo.std.copy_(moments['std'])
    attr, plan, code = endpoint(root/'output'/ENDPOINT, root/'output'/TEACHER)
    slot = plan['semantic_slot']
    fields = ('geometry', 'source_gaussians', 'sh_degree', 'train_view_names',
              'validation_view_names', 'test_view_names', 'resolution', 'images', 'white_background')
    records = {name: {k: plan['scene_records'][name][k] for k in fields} for name in TRAIN}
    scenes = read(root/'configs/attribute_context_three_scenes.json')['scenes']
    for name, rec in records.items():
        ply = root/next(s['ply'] for s in scenes if s['name'] == name)
        raw, degree = read_ply(ply)
        if (len(raw) != rec['source_gaussians'] or degree != rec['sh_degree']
                or Geometry.fit(raw[:, :3], 16).to_dict() != rec['geometry']):
            raise ValueError(f'{name} differs from the archived source geometry')
        # Compare source bytes across platforms, before floating point quaternion normalization.
        rec['ply_sha256'] = digest(ply)
    package = dict(version=VERSION, geometry=geo.state_dict(), attribute=attr.state_dict(),
                   arm=slot['arm'], config=slot['config'], channel=plan['channel'],
                   attribute_id=code, split_sha256=digest(split/'split.pt'), scenes=records)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open('xb') as stream:
        torch.save(package, stream)
    print(out, out.stat().st_size, digest(out))


def restore(path, device):
    payload = load(path)
    if payload['version'] != VERSION:
        raise ValueError('unrecognized geometry bundle')
    codec = OnlineGeometry()
    codec.load_state_dict(payload['geometry'])
    cfg = ModularCodecConfig.from_dict(payload['config'])
    attr = LayeredAttributeCodec(SemanticAttributeCodec(payload['arm'], cfg), LayerConfig(**payload['channel']))
    attr.load_state_dict(payload['attribute'])
    if attr.identity() != payload['attribute_id'] or tuple(attr.layer_config.rates) != (0, 8, 24, 48):
        raise ValueError('attribute endpoint changed')
    return codec.to(device), attr.eval().requires_grad_(False).to(device), payload['scenes']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--split', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    export(args.root, args.split or args.root/REFRESH, args.out)
    restore(args.out, 'cpu')
