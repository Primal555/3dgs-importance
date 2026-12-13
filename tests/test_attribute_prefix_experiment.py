from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc.attribute_center_probe import prepare, batches
from gaussian_jscc.attribute_prefix_experiment import compare_batch, training_step, visit_at
from gaussian_jscc.attribute_prefix_gate import PrefixGate, apply_prefixes
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import THREE_RATES, LayerConfig, LayeredAttributeCodec
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY, fit_loss_scales
from test_semantic_attribute_controls import Reference, cameras, model_data, synthetic_render


@pytest.fixture
def experiment():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    sem, raw, geom, f, active = model_data(PRIVATE_ONLY)
    model = LayeredAttributeCodec(sem, LayerConfig(rates=THREE_RATES, hidden=16, neighbors=8,
                                 wire_repair=True, attribute_context=True)).eval().requires_grad_(False)
    model.set_scene_geometry(geom)
    for layer in model.attribute_context:
        for head in layer.receiver.groups:
            head.output.weight.normal_(std=.12)
    scene = SimpleNamespace(groups=[f], group_ids=[torch.arange(16).view_as(active)], raw=raw,
            geometry=geom, cameras=cameras('', split='train'), reference=Reference(raw), blocks=list(f),
            record={'blocks_per_batch': 2}, degree=3, white_background=False)
    gates = torch.nn.ModuleDict({str(i): PrefixGate() for i in (2, 3)})
    return model, scene, gates


@torch.no_grad()
def test_receiver_repeats_real_prefix_and_leaves_uniform_unchanged(experiment):
    model, scene, gates = experiment
    f = scene.groups[0]
    q = torch.tensor([[1, 2, 1, 1, 3, 3, 2, 0], [1, 0, 0, 0, 0, 0, 0, 0]])
    for layout in [q, *[torch.full_like(q, k) for k in (1, 2, 3)]]:
        xyz = delivered_positions(f[..., :3], layout, model.cfg)
        y = model.semantic.encode(f, layout > 0)
        z, scale = model.encode(y, layout, 10., xyz=xyz)
        r = model.transmit(z, 10.)
        trace = []
        original = model.receive(r, scale, layout, xyz, 10., prefix_trace=trace)[0]
        assert torch.equal(original, model.receive(r, scale, layout, xyz, 10.)[0])
        for i, event in enumerate(trace, 1):
            prefix = model.receive(r[..., :model.prefix_widths[i]], scale[:, :i], layout.clamp_max(i),
                                   xyz, 10.)[0]
            assert torch.equal(event[0], prefix)
        hold, result = apply_prefixes(trace, gates)
        assert torch.equal(hold, torch.stack([e[0] for e in trace]).gather(0,
            (layout-1).clamp_min(0)[None, ..., None].expand(1, 2, 8, 128))[0])
        assert torch.equal(result[layout == layout.max()], original[layout == layout.max()])
        assert torch.equal(result[1], original[1])
        if layout is q:
            assert not torch.equal(result[0], original[0])
        else:
            assert torch.equal(result, original)
        for gate in gates.values():
            for head in gate.heads:
                head[-1].bias.fill_(-100.)
        assert torch.equal(apply_prefixes(trace, gates)[1], hold)
        for gate in gates.values():
            for head in gate.heads:
                head[-1].bias.fill_(-1.)


@pytest.mark.parametrize('level', (2, 3))
@pytest.mark.parametrize('phase', ('bootstrap', 'render'))
def test_only_requested_gate_receives_gradients(experiment, level, phase):
    model, scene, gates = experiment
    identity = model.identity()
    gates.eval().requires_grad_(False)
    gates[str(level)].train().requires_grad_(True)
    args = SimpleNamespace(snr=10., ssim_weight=1/3, local_response_weight=.1,
                           latent_weight=1., attribute_weight=.02)
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        result = training_step(model, gates, scene, dict(level=level, phase=phase),
            1, phase == 'render', 1, scene.cameras, fit_loss_scales([scene.raw]), args, 131, 11)
    assert result['eligible'] > 0 and result['loss'] > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in gates[str(level)].parameters())
    assert all(p.grad is None for p in gates[str(5-level)].parameters())
    assert model.identity() == identity and all(p.grad is None for p in model.parameters())


def test_pairing_and_schedule(experiment):
    model, scene, gates = experiment
    entries, _ = prepare(model, scene, 10.)
    batch = next(batches(entries))
    for layout in ('31', '32', '21'):
        results, stats = compare_batch(model, gates, scene, batch, layout, 10., False, torch.Generator())
        assert set(results) == {'original', 'gate', 'hold'}
        assert all(x.shape == scene.raw.shape for x in results.values())
        assert any(v[0] > 0 for v in stats.values())
    for total, clean in [(3600, 600), (186, 30)]:
        visits = [visit_at(dict(steps=total, clean=clean), i, 3) for i in range(total)]
        for scene_id in range(3):
            assert sum(is_clean for i, _, is_clean, _ in visits if i == scene_id) == clean // 3
