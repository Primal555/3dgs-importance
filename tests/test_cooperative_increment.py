import copy
from dataclasses import replace

import pytest
import torch

from gaussian_jscc.attribute_sharing_refinement import configure
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, configure_stage, frozen_digest
from gaussian_jscc.progressive_attribute_experiment import fork_cooperation, parser, prepare
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from test_attribute_residual_sharing import case
from test_attribute_sharing_trials import batch


def codec(m, scene, level):
    cfg = replace(m.layer_config, cooperative_through=level)
    net = LayeredAttributeCodec(copy.deepcopy(m.semantic), cfg)
    old = {k: v for k, v in m.state_dict().items() if not k.startswith(('tx.', 'rx.'))}
    missing, extra = net.load_state_dict(old, strict=False)
    assert not extra and all('.cooperation.' in k for k in missing)
    net.set_scene_geometry(scene.geometry)
    return net.eval()


@pytest.mark.parametrize('clean', [False, True])
@torch.no_grad()
def test_q2_equivalent_to_agreement_including_missing_neighbors(case, clean):
    m, f, y, q, xyz = batch(case)
    old = configure(m, 'agreement', joint=True)
    new = codec(m, case[1], 2)
    share = new.attribute_context[1].cooperation
    share.tx.load_state_dict(old.tx.state_dict())
    share.rx.load_state_dict(old.rx.state_dict())
    z, g = new.encode(y, q, 10., xyz=xyz)
    zo, go = old.encode(y, q, 10., xyz=xyz)
    assert torch.equal(z, zo) and torch.equal(g, go)
    rx = new.transmit(z, 10., noiseless=clean)
    kwargs = dict(noise_variance=0. if clean else .05)
    ref = old.receive(rx, g, q, xyz, 10., **kwargs)[0]
    actual = new.receive(rx, g, q, xyz, 10., **kwargs)[0]
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    hidden = torch.where(new.symbol_mask(q, rx.shape[-1]), rx, torch.nan)
    assert torch.equal(actual, new.receive(hidden, g, q, xyz, 10., **kwargs)[0])
    # 只有一条高档边。屏蔽它后，低档点的结果与只接收前缀时完全一致。
    mask = torch.zeros_like(q)
    mask[:, :2] = torch.tensor([1, 2])
    z, g = new.encode(y, mask, 10., xyz=xyz)
    off = new.receive(z, g, mask, xyz, 10., context_mode='high_base', context_focus=1, **kwargs)[0]
    base = new.receive(z[..., :16], g[:, :1], mask.clamp_max(1), xyz, 10., **kwargs)[0]
    assert torch.equal(off[:, 0], base[:, 0])


@pytest.mark.parametrize('level', [2, 3])
def test_joint_stage_freezes_prefix_and_preserves_budget(case, level, tmp_path):
    m, f, y, q, xyz = batch(case)
    scene = case[1]
    model = codec(m, scene, level)
    if level == 3:
        q[:, 1] = 3
    prev = q.clamp_max(level-1)
    with torch.no_grad():
        z0, g0 = model.encode(y, prev, 10., xyz=xyz)
    opt = configure_stage(model, level, 1e-3)
    snap = frozen_digest(model)
    model.train()
    for clean in [False, True]:
        opt.zero_grad(set_to_none=True)
        _, latent, details = model.forward_cached(f, y, q, 10., noiseless=clean)
        assert ('wire_loss' in details) == (not clean)
        loss = (latent[q > 0]-y[q > 0]).square().mean() + details.get('wire_loss', 0.)
        loss.backward()
        share = model.attribute_context[level-1].cooperation
        for end in (share.tx, share.rx, model.encoders[level-1], model.decoders[level-1]):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in end.parameters())
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()
        assert snap == frozen_digest(model)
    model.eval()
    with torch.no_grad():
        z, g = model.encode(y, q, 10., xyz=xyz)
        assert torch.equal(z[..., :z0.shape[-1]], z0)
        assert torch.equal(g[:, :level-1], g0)
        assert z.square().sum() <= model.symbol_mask(q, z.shape[-1]).sum()/2
        clone = codec(m, scene, level)
        clone.load_state_dict(model.state_dict())
        pkt = tmp_path/'packet'
        size, _ = export_packet(model, scene, [torch.cat((f, y), -1)], [q], 10., 42, pkt)
        assert size['payload_complex_symbols'] == torch.tensor([0, 8, 24, 48])[q].sum()
        assert torch.equal(receive_packet(model, pkt), receive_packet(clone, pkt))


def test_q1_fork_and_q2_fork_match_only_completed_layers(case, tmp_path):
    m = case[0]['hold']
    for level in (2, 3):
        model = codec(m, case[1], level)
        cfg = model.layer_config
        parent = codec(m, case[1], level-1 if level == 3 else 0)
        schedule = [dict(stage=i//2+1, steps=7) for i in range(2*level)]
        plan = dict(channel=cfg.to_dict(), version=cfg.family, schedule=schedule)
        state = dict(plan=dict(plan, channel=parent.layer_config.to_dict()), family=cfg.family,
                     state=parent.state_dict(), progress=dict(phase_index=2*level-3, phase_step=7,
                                                            step=7*(2*level-2)))
        path = tmp_path/'layer.pt'
        torch.save(state, path)
        fork = fork_cooperation(model, path, plan)
        assert fork['progress']['phase_index'] == 2*level-2
        assert all(torch.equal(model.state_dict()[k], v) for k, v in parent.state_dict().items())
        state['progress']['phase_step'] -= 1
        torch.save(state, path)
        with pytest.raises(ValueError):
            fork_cooperation(model, path, plan)


def test_training_budget_keeps_noisy_clean_and_mixed():
    args = parser().parse_args(('--dry-run --out placeholder --three-tier-scratch --through-tier 2 '
                                '--cooperative-from q1.pt --attribute-context --wire-repair '
                                '--train-scenes truck playroom bonsai --bootstrap-steps 12000 '
                                '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150').split())
    plan = prepare(args)[-1]
    assert plan['total_updates'] == 38244 and plan['initialization']['inherited_steps'] == 19122
    assert [(p['mixed_awgn_steps'], p['mixed_finite_steps']) for p in plan['schedule'][2:]] == [
        (3000, 600), (186, 36)]
    assert 'cooperative_from' not in plan['settings']
