"""Evaluate neighborhood boundaries from a saved channel checkpoint without optimizer updates."""
import argparse
from pathlib import Path

import torch

from .cli import device_for, seed_all
from .modular_config import ModularCodecConfig
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec
from .progressive_attribute_evaluation import assess
from .progressive_attribute_experiment import cache_scene
from .progressive_attribute_snr_check import endpoint_scene
from .semantic_attribute_codec import SemanticAttributeCodec


@torch.no_grad()
def replay(checkpoint, out, scope, device):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    plan = saved['plan']
    if not plan['channel'].get('attribute_context'):
        raise ValueError('expected an attribute-context channel checkpoint')
    step = saved['progress']['step']
    if step <= 0:
        raise ValueError('checkpoint has no completed channel updates')
    end = 0
    for phase in plan['schedule']:
        end += phase['steps']
        if step <= end:
            tier = phase['stage']
            break
    else:
        raise ValueError('checkpoint step exceeds its schedule')
    args = argparse.Namespace(**plan['settings'])
    args.grouped_attribute_supervision = False
    args.record_symbol_diagnostics = False
    seed_all(args.seed)
    torch.set_num_threads(args.cpu_threads)
    slot = plan['semantic_slot']
    model = LayeredAttributeCodec(SemanticAttributeCodec(slot['arm'], ModularCodecConfig.from_dict(slot['config'])),
                                  LayerConfig(**plan['channel']))
    model.load_state_dict(saved['state'])
    model.to(device_for(device)).eval().requires_grad_(False)
    folder = out / f'step_{step:06d}_{model.identity()[:12]}' / scope
    for spec in plan['selected_scenes']:
        if scope == 'validation' and spec['role'] != 'train':
            continue
        scene = endpoint_scene(spec, plan, model, folder)
        cached = cache_scene(model, scene)['batches']
        assess(model, scene, cached, args, folder/scene.name, scope=scope,
               layers=[*range(1, tier+1), 'mixed'], mixed_cap=tier)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scope', choices=('validation', 'test'), default='validation')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    replay(args.checkpoint, args.out, args.scope, args.device)
