from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc.data import to_raw
from gaussian_jscc.joint_direction import Layout, packet_order, transform, layers
from gaussian_jscc.pair_frame import source_order
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, configure_stage, frozen_digest
from gaussian_jscc.progressive_attribute_preflight import verify_execution
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_wire_prefix_repair import pair
from test_spatial_content import content, activate


def test_order_and_inverse():
    torch.set_num_threads(1)
    torch.manual_seed(77)
    q = torch.randint(0, 4, (17, 256))
    q[0] = 0
    q[1, 1:] = 0
    q[1, 0] = 3
    q[2, 33:] = 0
    q[3, :] = 1
    order, labels = packet_order(q)
    ids = torch.from_numpy(source_order(q.flatten().numpy())[0])
    rows = (order + 256*torch.arange(len(q))[:, None])[labels > 0]
    assert torch.equal(rows, ids)
    bank = layers()
    segments = []
    for tier, layer in enumerate(bank, 1):
        l = Layout.for_stage(order, labels, tier, 256)
        assert torch.equal((l.ids+256*torch.arange(len(q))[:, None])[l.live], ids[q.flatten()[ids] >= tier])
        segments.append(torch.randn(*q.shape, layer.width).masked_fill((q < tier)[..., None], 0.))
    sent = transform(bank, segments, q)
    packed = [s.gather(1, order[..., None].expand_as(s)) for s in sent]
    received = transform(bank, packed, labels, 0.)
    for code, tx, restored in zip(segments, sent, received):
        torch.testing.assert_close(tx.square().sum((1, 2)), code.square().sum((1, 2)), atol=1e-5, rtol=2e-6)
        torch.testing.assert_close(restored, code.gather(1, order[..., None].expand_as(code)),
                                   atol=3e-6, rtol=1e-6)


@pytest.fixture
def setup(content):
    base, geom, f, _ = content
    model = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split',
                                                         joint_direction=True))
    model.set_scene_geometry(geom)
    activate(model)
    model.wire_weight = .2
    model.surface_weight = .1
    groups = [f, f[:1], f.flip(1)]
    raw = to_raw(torch.cat(groups).flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:4]
    scene = SimpleNamespace(geometry=geom, groups=groups, name='fixture', record=dict(white_background=False,
        blocks_per_batch=2), group_ids=[torch.arange(a.shape[0]*a.shape[1]).reshape(a.shape[:2]) for a in groups],
        raw=raw, cameras=views, reference=Reference(raw), degree=3, white_background=False)
    args = entry.parser().parse_args(('--out unused --local-response-weight .1 --spatial-content '
        '--spatial-variant split --surface-consistency --joint-direction --views-per-step 4').split())
    cache = entry.cache_scene(model, scene, local_response=True)
    return model, scene, cache, args, entry.fit_loss_scales([raw])


@pytest.mark.parametrize('tier', [1, 2, 3])
@pytest.mark.parametrize('phase', ['bootstrap', 'render'])
def test_joint_direction(setup, tier, phase):
    model, scene, cache, args, scales = setup
    opt = configure_stage(model, tier, 1.e-4)
    frozen = frozen_digest(model)
    def run(groups, online):
        torch.manual_seed(457)
        opt.zero_grad(set_to_none=True)
        args.spatial_render_groups = groups
        args.joint_direction = online
        with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render) as draw:
            loss, stats = entry.train_update(model, scene, cache, dict(phase=phase, stage=tier),
                6, scene.cameras, scales, args, 0, global_step=321, mixed=True)
            assert draw.call_count == (len(scene.cameras) if phase == 'render' else 0)
        grad = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return torch.get_rng_state(), loss, grad, stats
    ref = run(1, False)
    first, batched = run(1, True), run(2, True)
    for result in (first, batched):
        assert torch.equal(result[0], ref[0])
        torch.testing.assert_close(result[1], ref[1])
        assert result[3]['directional']['ratio'] == pytest.approx(.2, abs=1.e-5)
        for k, g in result[2].items():
            expected = first[2][k] if k.startswith('protection.') else ref[2][k]
            torch.testing.assert_close(g, expected, atol=2.e-6, rtol=2.e-4)
        for name in ('encoders', 'decoders', 'protection', 'wire_repair.layers', 'attribute_context'):
            assert any(g.abs().sum() for k, g in result[2].items() if k.startswith(f'{name}.{tier-1}.'))
    opt.step()
    assert frozen == frozen_digest(model)


def test_packet_roundtrip(setup, tmp_path):
    model, scene, cache, args, _ = setup
    assert verify_execution(model, scene, cache['batches'], args, tmp_path)['status'] == 'passed'


def test_schedule_and_resume():
    cli = ('--out unused --dry-run --three-tier-scratch --attribute-context --stable-context-render '
           '--wire-repair --spatial-content --spatial-variant split --surface-consistency --joint-direction '
           '--local-response-weight .1 --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
           '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150 --views-per-step 32').split()
    def plan(*extra):
        return entry.prepare(entry.parser().parse_args(cli+list(extra)))[2]
    original = plan()
    assert original == plan('--stop-after-tier', '1', '--joint-profile', 'x')
    assert original['total_updates'] == 57366
    assert [s['steps'] for s in original['schedule']] == [18000, 1122]*3
    assert original['joint_direction']['difference_gain'] == 1.45
    assert original['joint_direction']['ranks'] == [4, 8, 12]
    with pytest.raises(ValueError):
        plan('--directional-protection')


def test_resident_samples_keep_layout(setup):
    from gaussian_jscc.joint_direction_profile import resident_data
    _, _, cache, _, _ = setup
    resident_data({'sample': cache}, 'cpu')
    a = entry.sample_blocks(cache['blocks'], 4, 2, 42)
    b = entry.sample_blocks(cache['blocks'], 4, 2, 42, resident=cache['resident'])
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_archive_rejects_mismatched_budget():
    from gaussian_jscc.joint_direction_eval import comparison
    archive = dict(plan=dict(views=['v'], uses=1000))
    assert comparison(archive, dict(views=['v'], uses=1001), {}) == {'unmatched': ['uses']}
