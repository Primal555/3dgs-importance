from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry, render_contrast as dual
from gaussian_jscc import spatial_prefix_evaluation as paired
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import configure_stage, frozen_digest
from test_semantic_attribute_controls import cameras, raw_points, Reference
from test_spatial_content import activate, content
from test_wire_prefix_repair import pair


def test_proposals_change_one_field_with_rotation_and_scale_bounds():
    x = raw_points(11, 5)
    y = raw_points(29, 5)
    y[1, 4:7] += 5
    b = dual.perturb(x, x, y, torch.arange(5), torch.ones(5))
    for i, col in enumerate(dual.FIELDS.values()):
        mask = torch.ones(59, dtype=torch.bool)
        mask[col] = False
        assert torch.equal(b[i, mask], x[i, mask])
        assert not torch.equal(b[i, col], x[i, col])
    torch.testing.assert_close(b[:, 7:11].norm(dim=1), torch.ones(5))
    assert (b[1, 4:7]-x[1, 4:7]).abs().max() < .694
    y[:, 7:11] *= -1
    torch.testing.assert_close(dual.perturb(x, x, y, torch.arange(5), torch.ones(5)), b)


def test_select_physical_scale_and_keep_prefix_distance():
    d = torch.tensor([[.6, .05, 2.4], [1., .08, 3.], [1.2, .2, 4.], [3., .4, 6.]])
    assert dual.physical_choice(d*2*dual.SIGMA).tolist() == [2, 3, 0]
    z = torch.tensor([[[.4, .2]]]*4, requires_grad=True)
    effect = torch.tensor([.01, .04, 100., 0.], requires_grad=True)
    loss, dist, weight = dual.distance_loss(z, torch.zeros_like(z), effect)
    torch.testing.assert_close(dist.square(), torch.full((4,), .2))
    torch.testing.assert_close(weight/weight[0], torch.tensor([1., 2., 6., 0.]))
    assert loss.item() == pytest.approx(.15865525, abs=1.e-6)
    loss.backward()
    assert effect.grad is None and (z.grad[:3] < 0).all() and not z.grad[3].any()


def test_detail_preserves_signal_even_if_receiver_rejects_all_noise():
    a = torch.zeros(3, 2, 2)
    diff = a.clone()
    diff[:, 0, 0] = 2.
    terms, n = dual.receiver_terms(a, a, a, diff)
    assert n == 3 and terms.tolist() == [0., 12.]
    terms, _ = dual.receiver_terms(a, diff, diff, diff)
    assert terms.tolist() == [6., 0.]


def test_receiver_render_replay_matches_direct_derivatives():
    source = torch.rand(12, 4)
    rows, slots = torch.tensor([1, 4, 6]), torch.tensor([4])
    blocks = torch.rand(3, len(rows), 4, requires_grad=True)
    pair = SimpleNamespace(targets=source[slots]+.1, cameras=[.2, 1.])
    def paint(raw, cam, scene=None):
        return (raw.square().sum(0)*cam).view(1, 2, 2)
    with patch.object(dual, 'image', paint), patch.object(dual, 'receive_variants', return_value=blocks), \
            patch.object(dual, 'source_rows', return_value=(source, rows, slots)):
        got = dual.receiver(None, None, pair, [], {})
    direct = []
    for c in pair.cameras:
        target = paint(source.index_copy(0, slots, pair.targets), c)-paint(source, c)
        imgs = [paint(source.index_copy(0, rows, b), c) for b in blocks]
        terms, n = dual.receiver_terms(*imgs, target)
        direct.append(terms/n)
    for a, b in zip(got.values(), torch.stack(direct).mean(0)):
        torch.testing.assert_close(a, b)
        grad = lambda x: torch.autograd.grad(x, blocks, retain_graph=True)[0]
        torch.testing.assert_close(grad(a), grad(b))


def test_matched_resident_reference_and_protocol(monkeypatch, tmp_path):
    ref = tmp_path/'ref'
    ref.write_bytes(b'fake')
    args = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
            '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
            '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150 --spatial-content').split()

    def make(opts):
        p = entry.prepare(entry.parser().parse_args(args+opts))[-1]
        p.update(selected_scenes=[], scene_records={})
        return dict(plan=p, state={'semantic.x': torch.ones(1)})

    base = make([])
    monkeypatch.setattr(paired, 'load', lambda x: x)
    monkeypatch.setattr(paired, 'restore_context', lambda x, *a, **kw: x)
    for side in ('tx', 'rx', 'tx_multi'):
        new = make(['--render-contrast', side, '--contrast-reference', str(ref)])
        p = new['plan']
        assert p['total_updates'] == 57366 and p['render_contrast']['side'] == side
        if side == 'tx_multi':
            assert p['render_contrast']['gradient_scope'].startswith('current tx')
            assert len(p['render_contrast']['candidates']) == 5
        assert base['plan'] == {k: v for k, v in p.items() if k != 'render_contrast'}
        assert paired.channel_pair(base, new, {}, 'cpu')['spatial'] is new
        with pytest.raises(ValueError):
            paired.channel_pair(new, new, {}, 'cpu')
        with pytest.raises(ValueError):
            make(['--render-contrast', side, '--contrast-reference', str(ref), '--noise-render-feedback'])


@pytest.mark.parametrize('tier', [1, 2, 3])
@pytest.mark.parametrize('side,phase', [('tx', 'bootstrap'), ('tx', 'render'), ('rx', 'render'),
                                        ('tx_multi', 'bootstrap'), ('tx_multi', 'render')])
def test_one_sided_update_real_channel_same_rng_mixed_layout(content, tier, side, phase):
    model, geom, f, q = content
    activate(model)
    raw = to_raw(f.flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:4]
    scene = SimpleNamespace(name='fixture', geometry=geom, groups=[f],
        group_ids=[torch.arange(q.numel()).reshape_as(q)], raw=raw, degree=3,
        white_background=False, cameras=views, reference=Reference(raw), record={'blocks_per_batch': 2})
    args = entry.parser().parse_args(['--out', 'unused', '--views-per-step', '4', '--spatial-content',
                                      '--render-contrast', side, '--local-response-weight', '.1'])
    scales = entry.fit_loss_scales([raw])
    cache = entry.cache_scene(model, scene, local_response=True)
    opt = configure_stage(model, tier, 1e-4)
    model.wire_weight = .001
    reference = deepcopy(model).eval().requires_grad_(False)
    frozen = frozen_digest(model)
    rng = torch.get_rng_state()

    def paint(value, cam, *args):
        return (value[:, 3:].mean().sigmoid()+cam.bias).expand(3, 12, 12)

    def update(ref):
        torch.set_rng_state(rng)
        opt.zero_grad(set_to_none=True)
        with patch('gaussian_jscc.rendering.render', side_effect=paint):
            loss, row = entry.train_update(model, scene, cache, dict(phase=phase, stage=tier), 1, views,
                                           scales, args, 0, global_step=19, mixed=True, contrast=ref)
        return loss, row, {p: p.grad.clone() for p in model.parameters() if p.grad is not None}
    loss0, _, baseline = update(None)
    state = torch.get_rng_state()
    loss, metrics, grads = update(reference)
    assert torch.equal(loss, loss0) and torch.equal(state, torch.get_rng_state())
    assert baseline.keys() == grads.keys()
    active = set(dual.side_parameters(model, side))
    if side == 'tx_multi':
        assert active == set(dual.side_parameters(model, 'tx'))
        assert metrics['render_contrast']['observations'] > 0
        assert 0. <= metrics['render_contrast']['nearest_error'] <= 1.
    assert any(not torch.equal(grads[p], baseline[p]) for p in active)
    assert all(torch.equal(grads[p], baseline[p]) for p in grads if p not in active)
    assert 0 < metrics['render_contrast']['gradient_ratio'] <= .10001
    opt.step()
    assert frozen_digest(model) == frozen
