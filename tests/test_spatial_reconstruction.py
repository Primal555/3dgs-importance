from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc.attribute_neighborhood import neighborhood, received_context
from gaussian_jscc.context_wire_calibration import Transmission
from gaussian_jscc.online_geometry_scene import decoded_scene
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, configure_stage, frozen_digest
from gaussian_jscc.spatial_reconstruction_evaluation import PairedPaths, verify_pair
from test_cooperative_link import build
from test_spatial_content import content, activate
from test_wire_prefix_repair import pair, forward
from test_wire_recalibration import plan


def modulation_model(content):
    old, geom, *rest = content
    model = LayeredAttributeCodec(old.semantic, replace(old.layer_config, low_modulation=True))
    model.eval()
    model.set_scene_geometry(geom)
    missing, unexpected = model.load_state_dict(old.state_dict(), strict=False)
    assert missing and all('.low_modulation.' in k for k in missing) and not unexpected
    return model


def test_fork_loads_every_original_parameter_and_only_skips_new_paths(content, tmp_path):
    old, *_ = content
    activate(old)
    path = tmp_path/'layer_01.pt'
    source = plan()
    trial = plan('--low-modulation-from', str(path), '--through-tier', '2')
    assert 'low_modulation' not in source['channel']
    assert trial['total_updates'] == 38244 and trial['initialization']['remaining_steps'] == 19122
    progress = dict(phase_index=1, phase_step=1122, step=19122, cycles={}, wire_calibration={'1': {'weight': .2}})
    entry.save(path, old, None, progress, source, {})
    model = modulation_model(content)
    activate(model)
    saved = entry.fork_q1(model, path, trial)
    for k, v in old.state_dict().items():
        assert torch.equal(v, model.state_dict()[k])
    assert saved['progress']['phase_index'] == 2 and saved['progress']['phase_step'] == 0
    assert saved['progress']['wire_calibration'] == progress['wire_calibration']
    with pytest.raises(ValueError):
        entry.fork_q1(model, path, dict(trial, objective='incompatible'))
    for option in (['--through-tier', '1'], ['--noise-render-feedback'], ['--spatial-variant', 'split']):
        with pytest.raises(ValueError):
            plan('--low-modulation-from', str(path), *option)


@torch.no_grad()
def test_low_edges_only_modulate_an_existing_increment(content):
    old, geom, f, *_ = content
    for layer in old.attribute_context:
        for group in layer.receiver.groups:
            group.output.weight.normal_(std=.1)
    model = modulation_model(content)
    for g in model.attribute_context[1].receiver.groups:
        g.low_modulation.output.weight.normal_(std=.1)
    xyz = f[:1, :4, :3]
    q = torch.tensor([[2, 1, 2, 0]])
    graph = neighborhood(model.neighbor, xyz, q > 0)
    base = torch.randn(1, 4, 128)
    donor = base.clone()
    donor[:, 1] *= -2.
    increment = torch.randn_like(base)*(q == 2)[..., None]
    def run(m, y, d):
        return received_context(m.attribute_context, [y, y+d], q, graph, .2)
    # 当前点没有新增信息时，低档邻居既不能写入内容，也不能改变同档的归一化。
    torch.testing.assert_close(run(model, base, 0)[:, 0], run(model, donor, 0)[:, 0], atol=0, rtol=0)
    assert not torch.allclose(run(model, base, increment)[:, 0], run(model, donor, increment)[:, 0])
    assert torch.equal(run(model, base, increment)[:, 1], run(old, base, increment)[:, 1])
    q[:, 1] = 2
    assert torch.equal(run(model, base, increment), run(old, base, increment))


def test_low_modulation_trains_in_mixed_and_preserves_q1(content):
    old, geom, f, q = content
    model = modulation_model(content)
    q = q.clamp_max(2)
    opt = configure_stage(model, 2, 1.e-4)
    before = frozen_digest(model)
    mods = [g.low_modulation for g in model.attribute_context[1].receiver.groups]
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        _, y, _ = forward(model, f, q)
        y.square().mean().backward()
        for layer in mods:
            assert layer.output.weight.grad.norm() > 0
        opt.step()
    assert all(layer.increment.weight.grad.norm() > 0 for layer in mods)
    assert frozen_digest(model) == before
    model.eval()
    for clean in (True, False):
        for tier in (1, 2):
            whole = torch.where(q > 0, tier, 0)
            expected = forward(old, f, whole, clean)
            actual = forward(model, f, whole, clean)
            if tier == 1:
                assert torch.equal(expected[0], actual[0])
            assert actual[2]['received'].shape == expected[2]['received'].shape


def test_first_q1_skip_carries_own_feature_while_residual_still_reads_peers(content):
    old, geom, f, q = content
    changed = LayeredAttributeCodec(old.semantic, replace(old.layer_config, spatial_variant='own_skip'))
    changed.set_scene_geometry(geom)
    changed.load_state_dict(old.state_dict())
    assert [m.own_skip for m in changed.decoders] == [True, False, False]
    assert not any(m.own_skip for m in changed.encoders)
    changed.eval()
    for clean in (False, True):
        # 零初始化时与原版逐位一致，含发送端模拟的高档前缀。
        assert torch.equal(forward(changed, f, q, clean)[0], forward(old, f, q, clean)[0])
    activate(changed)
    decoder = changed.decoders[0]
    graph = neighborhood(changed.neighbor, f[..., :3], q > 0)
    h = torch.randn(*q.shape, decoder.input.out_features, requires_grad=True)
    c = torch.randn_like(h)
    feature, local, shortcut = decoder.exchange[0](h, c, graph, q > 0, None, own_skip=True)
    direct = torch.autograd.grad(shortcut[0, 0].sum(), h, retain_graph=True)[0]
    assert direct[0, 0].norm() > 0 and not direct[0, 1:].any()
    full = decoder.blocks[1](feature, local, shortcut)
    peer = torch.autograd.grad(full[0, 0].sum(), h)[0]
    assert peer[0, 1:].norm() > 0 and not peer[q == 0].any()
    opt = configure_stage(changed, 1, 1.e-4)
    opt.zero_grad(set_to_none=True)
    forward(changed, f, q.clamp_max(1))[1].square().mean().backward()
    assert decoder.exchange[0].value.weight.grad.norm() > 0
    assert torch.isfinite(decoder.exchange[0].fuse[-1].weight.grad).all()


@pytest.mark.parametrize('arm', ['own_skip', 'low_modulation'])
def test_pairing_q2_with_original_and_rejecting_drift(content, arm):
    old, *_ = content
    options = ['--spatial-variant', arm] if arm == 'own_skip' else ['--low-modulation-from', 'old.pt']
    variant = plan(*options, '--through-tier', '2')
    a = dict(plan=plan(), state=old.state_dict())
    b = dict(plan=variant, state=dict(a['state']))
    assert verify_pair(a, b) == arm
    key = next(k for k in a['state'] if k.startswith('decoders.0.'))
    b['state'][key] = b['state'][key]+1
    if arm == 'low_modulation':
        with pytest.raises(ValueError):
            verify_pair(a, b)
    else:
        assert verify_pair(a, b) == arm
    with pytest.raises(ValueError):
        verify_pair(a, dict(b, plan=dict(variant, objective='different')))


@torch.no_grad()
def test_replay_tracks_the_same_donors_with_equal_cost():
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.order = np.random.default_rng(31).permutation(len(scene.raw))
    orig = endpoints['native']
    q = torch.randint(0, 3, (len(scene.raw),))
    cfg = replace(orig.layer_config, spatial_content=True)
    specs = [SimpleNamespace(draw=k*8192) for k in range(4)]
    probe = PairedPaths(scene, specs, True)
    base = LayeredAttributeCodec(orig.semantic, cfg).eval()
    activate(base)
    for config in (cfg, replace(cfg, spatial_variant='own_skip'), replace(cfg, low_modulation=True)):
        model = LayeredAttributeCodec(orig.semantic, config).eval()
        model.load_state_dict(base.state_dict(), strict=not config.low_modulation)
        tx = Transmission(model, scene, q, 1, 2)
        obs = tx.draw(model, specs[0].draw)
        rx = SimpleNamespace(frame=torch.cat([scene.geom.lower, scene.geom.span]), power=.098,
                             unit=torch.tensor(obs.points, dtype=torch.float32), gains=obs.gains)
        assert obs.attribute_uses == int(torch.tensor([0, 8, 24])[q].sum())
        assert torch.isfinite(decoded_scene(model, obs, rx, 2)).all()
        stats = probe(model, tx, obs, rx)
        if config == cfg:
            reference = stats
        for group, path in stats.items():
            assert path['semantic']['self']['eligible'] == reference[group]['semantic']['self']['eligible']
            assert path['observed']['self']['share'] == 1.
