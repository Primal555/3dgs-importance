"""Paired CPU benchmark on real Morton blocks. Run as python -m scripts.benchmark_private128_reuse."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._pytree import tree_flatten

from gaussian_jscc import progressive_attribute_joint as joint
from gaussian_jscc import semantic_attribute_experiment as semantic
from gaussian_jscc.data import Geometry, morton_order, read_ply, to_features
from gaussian_jscc.multiscene import Scene
from gaussian_jscc.progressive_attribute_channel import load_semantic_slot, state_digest
from gaussian_jscc.progressive_attribute_evaluation import decode_cached, layout_for
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.progressive_attribute_snr_check import load_endpoint
from gaussian_jscc.progressive_multisnr_training import activate
from gaussian_jscc.rendering import RenderReference


def small_image(raw, camera, *args):
    rgb = (raw[:, 11:14].mean(0) + .01*raw[:, 4:7].square().mean(0)).sigmoid()
    return (rgb + camera.bias)[:, None, None].expand(3, 12, 12)


def scene_sample(ply, model, count):
    raw, degree = read_ply(ply)
    geometry = Geometry.fit(raw[:, :3], model.cfg.morton_bits)
    order = morton_order(geometry.quantize(raw[:, :3]).numpy())
    width = model.cfg.block_size
    if not 1 <= count <= len(raw)//width:
        raise ValueError('sample size must fit the number of complete scene blocks')
    blocks = torch.linspace(0, len(raw)//width-1, count).round().long()
    ids = blocks[:, None]*width + torch.arange(width)
    raw = raw[order[ids.numpy()].reshape(-1)]
    features, _ = to_features(raw, geometry, model)
    cameras = [SimpleNamespace(camera_center=geometry.lower+geometry.span*(2+i/32),
                               bias=i/3200, original_image=torch.full((3, 12, 12), .5)) for i in range(32)]
    return SimpleNamespace(groups=[features.reshape(count, width, -1)], raw=raw, geometry=geometry,
        group_ids=[torch.arange(len(raw)).reshape(count, width)], degree=degree, white_background=False,
        cameras=cameras, reference=RenderReference(raw, degree))


def uncached_geometry(model, scene, forward, batch_contexts=None):
    return dict(batch_forward=forward, batch_contexts=batch_contexts)


def paired(call, repeats):
    times = [[], []]
    cold = []
    for i in range(repeats+1):
        results = {}
        for enabled in ((False, True) if i % 2 == 0 else (True, False)):
            seconds, result = call(enabled, 100+i)
            (times[enabled] if i else cold).append(seconds)
            results[enabled] = result
        assert results[False] == results[True], 'paired outputs, gradients or random states differ'
    old, new = map(median, times)
    return dict(old_s=old, new_s=new, saved_pct=100*(old-new)/old, first_pair_s=cold, samples_s=times)


def full_scene_preparation(ply, channel, repeats):
    with TemporaryDirectory() as temp:
        spec = dict(name=ply.parents[2].name, ply=str(ply), prior='none')
        settings = SimpleNamespace(blocks_per_batch=16, net_bits_per_use=2.)
        scene = Scene(spec, *read_ply(ply), channel, settings, temp, with_mask=False, cameras=False)
        channel.eval()
        fixed = joint.cache_frozen_inputs(channel, scene, None)

        def prepare(enabled, seed):
            start = perf_counter()
            batches = joint.validation_batches(channel, scene, fixed if enabled else None)
            seconds = perf_counter()-start
            return seconds, state_digest({str(i): b for i, b in enumerate(batches)})

        report = paired(prepare, repeats)
        print(scene.name, len(scene.raw), 'full_validation_prepare', json.dumps(report), flush=True)


def main(args):
    torch.set_num_threads(args.threads)
    channel, _, _, _ = load_endpoint(args.channel_run)
    if args.full_validation_inputs:
        for ply in args.ply:
            full_scene_preparation(ply, channel, args.repeats)
        return
    teacher, _ = load_semantic_slot(args.semantic_checkpoint)
    pure, _ = load_semantic_slot(args.semantic_checkpoint)
    pure.requires_grad_(True)
    scales_path = args.semantic_checkpoint.parents[2]/'attribute_statistics.json'
    scales = json.loads(scales_path.read_text())['loss_scales']
    weights = dict(latent_weight=1., ssim_weight=1/3)
    settings = SimpleNamespace(snr=10., seed=42, ssim_weight=1/3, attribute_weight=.01)
    for ply in args.ply:
        scene = scene_sample(ply, channel, args.blocks)
        activate(channel, 2)
        fixed = joint.cache_frozen_inputs(channel, scene, teacher)
        for stage, module, model in [('semantic', semantic, pure), ('q2', joint, channel)]:
            def training(enabled, seed):
                torch.manual_seed(seed)
                model.zero_grad(set_to_none=True)
                wrapper = module.render_geometry_batches if enabled else uncached_geometry
                with patch.object(module, 'render_geometry_batches', wrapper):
                    start = perf_counter()
                    if stage == 'semantic':
                        loss, _ = semantic.render_update(pure, scene, scene.cameras, scales, settings)
                    else:
                        loss, _ = joint.update(channel, scene, 2, 1, scene.cameras, settings, frozen_inputs=fixed,
                            teacher=teacher, supervision=dict(attribute_weight=.02, scales=scales),
                            render_weights=weights, response_weight=.1, response_seed=seed)
                    seconds = perf_counter()-start
                grads = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
                return seconds, (float(loss), state_digest(grads), torch.get_rng_state().numpy().tobytes())

            with patch('gaussian_jscc.rendering.render', small_image):
                report = paired(training, args.repeats)
            stores = scene._semantic_render_geometry[1]
            tensors, _ = tree_flatten([store.saved for batch in stores for store in batch if store.saved])
            report['resident_geometry_bytes'] = sum(t.numel()*t.element_size() for t in tensors)
            print(ply.parts[-4], stage, json.dumps(report), flush=True)

        layouts = layout_for(scene, 2, 42, layers=3)
        for packet in (False, True):
            def validation(enabled, seed):
                start = perf_counter()
                batches = joint.validation_batches(channel, scene, fixed if enabled else None)
                if packet:
                    raw, diagnostics = decode_cached(channel, scene, batches, layouts, 10, seed)
                    with TemporaryDirectory() as temp:
                        target = Path(temp)/'packet'
                        files, cost = export_packet(channel, scene, batches, layouts, 10, seed, target)
                        received = receive_packet(channel, target)
                    seconds = perf_counter()-start
                    result = (state_digest({'decoded': raw, 'received': received}), files, cost, diagnostics)
                else:
                    seconds = perf_counter()-start
                    result = state_digest({str(i): b for i, b in enumerate(batches)})
                return seconds, result
            print(ply.parts[-4], 'validation_packet' if packet else 'validation_prepare',
                  json.dumps(paired(validation, args.repeats)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic-checkpoint', required=True, type=Path)
    parser.add_argument('--channel-run', required=True, type=Path)
    parser.add_argument('--ply', required=True, nargs='+', type=Path)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--blocks', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--full-validation-inputs', action='store_true',
                        help='time validation input preparation on all Gaussians, with 16 blocks per batch')
    main(parser.parse_args())
