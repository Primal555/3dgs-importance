"""空间交互整场合批仅改变并行粒度。"""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, configure_stage
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_spatial_content import activate, content
from test_wire_prefix_repair import pair


@pytest.mark.parametrize('variant,tier', [('surface_loss', 2), ('split', 3), ('split_g2', 3)])
@pytest.mark.parametrize('mixed,finite', [(False, False), (True, False), (True, True)])
def test_spatial_render_matches_batches(content, variant, tier, mixed, finite):
    base, geom, f, _ = content
    surface = variant in ('surface_loss', 'split_g2')
    model = base if variant == 'surface_loss' else LayeredAttributeCodec(
        base.semantic, replace(base.layer_config, spatial_variant='split'))
    model.set_scene_geometry(geom)
    activate(model)
    model.wire_weight = .2
    model.surface_weight = .1
    groups = [f, f[:1], f.flip(1)]
    raw = to_raw(torch.cat(groups).flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(geometry=geom, groups=groups,
        group_ids=[torch.arange(a.shape[0]*a.shape[1]).reshape(a.shape[:2]) for a in groups],
        raw=raw, cameras=views, reference=Reference(raw), degree=3, white_background=False)
    args = entry.parser().parse_args(['--out', 'unused', '--local-response-weight', '.1',
                                       '--spatial-content', '--views-per-step', '2'])
    args.surface_consistency = surface
    args.spatial_variant = model.layer_config.spatial_variant
    opt = configure_stage(model, tier, 1.e-5)
    cache = entry.cache_scene(model, scene, local_response=True)
    scales = entry.fit_loss_scales([raw])

    def run(count):
        torch.manual_seed(456)
        opt.zero_grad(set_to_none=True)
        args.spatial_render_groups = count
        with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
            loss, stats = entry.train_update(model, scene, cache, dict(phase='render', stage=tier),
                6, views, scales, args, 0, global_step=321, mixed=mixed, noiseless=finite)
        grad = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        return torch.get_rng_state(), loss, grad, stats

    baseline, grouped = run(1), run(2)
    assert torch.equal(baseline[0], grouped[0])
    assert grouped[3]['codec_batches'] == 2 and baseline[3]['codec_batches'] == 3
    assert grouped[3]['retained_gaussians'] == baseline[3]['retained_gaussians']
    for k in baseline[3]:
        if k.endswith('_loss'):
            assert grouped[3][k] == pytest.approx(baseline[3][k], abs=2e-6, rel=2e-5), k
    for a, b in zip(baseline[1:3], grouped[1:3]):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)


def test_spatial_groups_are_runtime_only():
    cli = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
           '--stable-context-render --spatial-content --train-scenes truck playroom bonsai '
           '--bootstrap-steps 12000 --bootstrap-finite-steps 2400 --render-steps 750 '
           '--render-finite-steps 150 --neighbor-steps 0').split()

    def plan(*extra):
        return entry.prepare(entry.parser().parse_args([*cli, *extra]))[-1]

    for variant in (['--surface-consistency', '--through-tier', '2'], ['--spatial-variant', 'split'],
                    ['--spatial-variant', 'split', '--surface-consistency']):
        assert plan(*variant) == plan(*variant, '--spatial-render-groups', '6', '--memory-fraction', '.9',
                                      '--spatial-eval-groups', '16')
    with pytest.raises(ValueError):
        plan('--spatial-render-groups', '0')
    with pytest.raises(ValueError):
        plan('--spatial-render-groups', '6', '--noise-render-feedback')


@pytest.mark.parametrize('finite', [True, False])
def test_merged_packet_preserves_frames_noise_and_short_tail(content, tmp_path, finite):
    model, geom, f, q = content
    activate(model)
    groups = [f, f.flip(1), f, f[:1, :5]]
    labels = [q, q.flip(1), q.clamp_max(2), q[:1, :5].clamp_max(2)]
    scene = SimpleNamespace(geometry=geom, groups=groups,
        group_ids=[torch.arange(t.numel()).reshape_as(t) for t in labels],
        raw=torch.cat([a.flatten(0, 1) for a in groups]))
    data = [masked_batch(model, a, t) for a, t in zip(groups, labels)]

    def run(count):
        model.spatial_eval_groups = count
        out = tmp_path/str(count)
        expected, _ = entry.decode_cached(model, scene, data, labels, 10., 1042, noiseless=finite)
        stats = export_packet(model, scene, data, labels, 10., 1042, out, noiseless=finite)
        reconstructed = receive_packet(model, out)
        torch.testing.assert_close(reconstructed, expected)
        return stats, reconstructed, receive_packet(model, out, context_mode='self')

    base, grouped = run(1), run(4)
    assert base[0] == grouped[0]
    for file in ('scales.bin', 'metadata.bin', 'xyz.bin'):
        assert (tmp_path/'1'/file).read_bytes() == (tmp_path/'4'/file).read_bytes()
    for a, b in zip(base[1:], grouped[1:]):
        torch.testing.assert_close(a, b)
