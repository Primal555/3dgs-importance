from unittest.mock import patch

import torch

from gaussian_jscc import render_candidates as multi, render_contrast as dual
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import configure_stage
from test_semantic_attribute_controls import cameras
from test_spatial_content import content
from test_wire_prefix_repair import pair


def test_streamed_sender_gradients_match_full_scene_with_inactive_points():
    torch.manual_seed(4)
    source = torch.rand(8, 3, dtype=torch.float64)
    rows = [torch.tensor([0, 3]), torch.tensor([2, 4, 6])]
    slots = torch.tensor([3, 4])
    targets = torch.rand(2, 4, 3, dtype=source.dtype)
    targets[0, 1] = source[3]  # 该候选与原态等价
    tiers = torch.tensor([[1, 0, 2], [2, 2, 1]])
    blocks = torch.rand(2, 5, 3, 3, dtype=source.dtype, requires_grad=True)
    cams = [.5, 1.]

    def paint(raw, cam, scene):
        # 额外的背景像素只随块中其他点变化。所有候选的源图在这些像素上相同。
        return torch.stack([cam*raw.square().sum(0), raw[0]+raw[6]])

    with patch.object(dual, 'image', paint):
        value, stats = multi.render_gradients(None, source, rows, slots, targets, tiers, cams, blocks)
    direct, misses = [], []
    for v, cam in enumerate(cams):
        refs = torch.stack([paint(source, cam, None)] + [
            paint(source.index_copy(0, slots[v:v+1], t[None]), cam, None) for t in targets[v]])
        energy = (refs[None]-refs[:, None]).square().sum((2, 3))
        tau = energy[energy > 0].median()
        for i in range(5):
            obs = paint(source.index_copy(0, rows[v], blocks[v, i, tiers[v] > 0]), cam, None)
            d = (obs-refs).square().sum((1, 2))
            w = (energy[i]/tau).sqrt().clamp_max(3.)
            w[i] = 1.
            direct.append(tau * (w * ((d[i]-d)/tau).exp()).sum().log())
            misses.append(d.min() < d[i])
    expected = torch.stack(direct).mean()
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(stats[:, 0].bool(), torch.stack(misses))
    grad = torch.autograd.grad(value, blocks)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, blocks)[0])
    assert not grad[0, :, 1].any()


def test_wrong_state_severity_and_no_penalty_for_identical_templates():
    refs = torch.tensor([[0.], [0.], [1.], [3.]])
    e = (refs-refs.T).square()
    cost = e.sqrt().clamp_max(3.)
    def score(y):
        return multi.competition(torch.tensor([y]), 0, refs, e, torch.tensor(1.), cost)
    correct, a = score(0.)
    near, b = score(1.)
    far, c = score(3.)
    assert correct < near < far
    assert a.tolist() == [0., 0.] and b.tolist() == [1., 1.] and c.tolist() == [1., 3.]
    torch.testing.assert_close(correct, (1+torch.exp(torch.tensor(-1.))+3*torch.exp(torch.tensor(-9.))).log())
    with patch.object(dual, 'image', return_value=torch.zeros(3, 2, 2)):
        assert multi.templates(None, None, torch.zeros(3, 1), torch.tensor([1]), refs) is None


def test_group_identity_changes_and_independent_awgn(content):
    model, geom, f, q = content
    configure_stage(model, 3, 1.e-4)
    original = to_raw(f.flatten(0, 1), geom, model)
    scene = type('Scene', (), dict(geometry=geom, raw=original))()
    cams = cameras('fixture', split='train')[:4]
    cams, blocks, slots = multi.choose_points(scene, f, q, cams, 3)
    assert cams and (q[blocks, slots] == 3).all()
    indices = torch.arange(q.numel()).reshape_as(q)[blocks]
    states, targets, columns, _ = multi.candidates(
        model, scene, f[blocks], q[blocks], indices, slots, cams)
    assert states.shape == (len(cams), 5, *f.shape[1:])
    torch.testing.assert_close(states[:, 0], f[blocks])
    for i, row in enumerate(slots):
        assert columns[i].tolist()[:3] == [0, 1, 2] and columns[i, 3] in (3, 4)
        changed = (states[i, 1:] != states[i, :1]).any(-1)
        assert changed[:, row].all() and changed.sum() == 4
        for target, col in zip(targets[i], columns[i]):
            mask = torch.ones(59, dtype=torch.bool)
            mask[list(dual.FIELDS.values())[int(col)]] = False
            torch.testing.assert_close(target[mask], original[indices[i, row], mask])
    noise = []
    transmit = model.transmit
    def observe(z, snr, **kwargs):
        noisy = transmit(z, snr, **kwargs)
        noise.append(noisy-z)
        return noisy
    with patch.object(model, 'transmit', side_effect=observe):
        decoded = multi.decode_states(model, scene, states, q[blocks])
    assert decoded.requires_grad and decoded.shape == states.shape
    assert len(noise) == 1
    assert all(len(torch.unique(n, dim=0)) == 5 for n in noise[0].reshape(len(cams), 5, -1))
    assert not multi.choose_points(scene, f, q.clamp_max(2), cams, 3)[0]
