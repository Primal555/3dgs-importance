import pytest
import torch

from gaussian_jscc.attribute_neighborhood import Neighborhood
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.spatial_error_correlation import regroup
from gaussian_jscc.spatial_exchange_attribution import ARMS, attribute_batch, contribution
from gaussian_jscc.spatial_noise_path_experiment import summarize_paths, trace_batch
from gaussian_jscc.spatial_noise_paths import Receiver, hop_masks, perturbation_stats, select_queries
from test_spatial_content import content, activate
from test_wire_prefix_repair import pair, forward


def test_directed_paths_ignore_padding_and_loops():
    ids = torch.tensor([[[3], [0], [1], [2], [0]]])
    live = torch.tensor([[True, True, True, True, False]])
    g = Neighborhood(ids, live[..., None], None)
    masks = hop_masks(g, live, torch.tensor([[True, False, False, False, False]]))
    assert torch.equal(masks[0, :4], torch.eye(4, dtype=torch.bool))
    assert not masks[0, 4].any()
    assert not hop_masks(g, live, torch.zeros_like(live)).any()


def test_selection_respects_availability_and_joint_support():
    q = torch.tensor([[2, 1, 0], [1, 1, 0], [1, 0, 0]])
    g = Neighborhood(torch.tensor([[[1], [0], [0]]]).expand(3, -1, -1),
                     torch.tensor([[[1], [1], [0]], [[1], [1], [0]], [[0], [0], [0]]]).bool(), None)
    mass = torch.tensor([[1., 2., 4.], [1., 2., 4.], [0., 0., 0.]])
    picks = select_queries(q, g, mass, mass[..., None], mass, mixed=True)
    for pick in picks.values():
        assert not (pick & (q == 0)).any()
        assert (pick.sum(1) <= 1).all()
    assert picks['low'].sum() == picks['high'].sum() == 1
    assert picks['low'][0, 1] and picks['high'][0, 0]
    assert picks['popular'][:, 1].sum() == 2 and not picks['boundary'][2].any()


@pytest.mark.parametrize('tier', [1, 2])
@torch.no_grad()
def test_every_cut_reproduces_identity_and_whole_trial_permutations(content, tier):
    model, geom, f, q = content
    activate(model)
    q = q.clamp_max(tier)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    packet = forward(model, f, q)[2]
    z = packet['received'][..., :model.prefix_widths[tier]]
    z = torch.cat((z, z + torch.randn_like(z)*.2))
    r = Receiver(model, q, xyz, packet['scales'][:, :tier], .1, 2)
    z = z.masked_fill(~model.symbol_mask(r.q, z.size(-1)), 0.)
    features = r.trace(z)
    y = model.receive(z, r.scales, r.q, r.xyz, 10., noise_variance=.05)[0]
    assert torch.equal(y, features['context'])
    target = model.semantic.decode(y, r.q > 0, r.xyz)
    ids = torch.arange(2).repeat_interleave(len(q))[:, None].expand_as(r.q)
    for cut in r.cuts():
        torch.testing.assert_close(r.replay(features, cut, ids), target, rtol=0, atol=0)
        # 调换两批样本后，浮点矩阵乘法有末位舍入差异。
        torch.testing.assert_close(r.replay(features, cut, 1-ids), target.roll(len(q), 0), rtol=1e-5, atol=1e-6)
    flip = torch.where(torch.arange(q.size(1)) % 2 == 1, 1-ids, ids)
    swapped = torch.where((ids != flip)[..., None], z.roll(len(q), 0), z)
    torch.testing.assert_close(r.replay(features, 'observed', flip), r.trace(swapped)['semantic'])
    expected = torch.where((ids != flip)[..., None], target.roll(len(q), 0), target)
    torch.testing.assert_close(r.replay(features, 'semantic', flip), expected)
    mass = r.attention_mass(z)
    torch.testing.assert_close(mass.sum(1), r.graph.valid.any(-1).sum(1).float())
    selected = torch.zeros_like(r.q, dtype=torch.bool)
    selected[0, 0] = True
    other = r.trace(torch.where(selected[..., None], swapped.roll(len(q), 0), z))
    hops = hop_masks(r.graph, r.q > 0, selected)
    stats = perturbation_stats(features, other, r, hops, geom)
    assert stats['observed'][0, 0, 0] > 0 and not stats['observed'][:, 1:, 0].any()
    assert not stats['wire'][:, 2:4, 0].any()
    assert not stats['semantic'][1].any()
    assert torch.equal(other['semantic'][1:], target[1:])


@torch.no_grad()
def test_packed_mixed_batch_uses_the_same_permutations_as_scene_replay(content):
    model, geom, f, q = content
    activate(model)
    q = q.clamp_max(2)
    live = q > 0
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    packet = forward(model, f, q, clean=True)[2]
    clean = packet['received'][live][:, :model.prefix_widths[2]]
    mask = model.symbol_mask(q[live], clean.size(-1))
    noisy = [(clean + torch.randn_like(clean)*.1).masked_fill(~mask, 0.) for _ in range(4)]
    counts = live.sum(1).numpy()
    labels = torch.arange(4)[:, None, None].expand(-1, len(clean), 1)
    orders = [regroup(labels, counts, 'point', i).squeeze(-1) for i in (1, 3)]
    samples, masks, stats = {}, {}, {}
    cuts = trace_batch(model, geom, .1, q, xyz, packet['scales'][:, :2], live, noisy, clean,
                       f[live][:, 11:14], torch.rand(len(clean), 1), True, orders,
                       slice(0, len(clean)), samples, masks, stats)
    assert len(cuts) == 8
    eligible = (q == 1).any(1) & (q == 2).any(1)
    assert masks['low'].sum() == masks['high'].sum() == eligible.sum()
    for i, seed in enumerate((1, 3)):
        target = regroup(samples['natural'], counts, 'point', seed)
        torch.testing.assert_close(samples['semantic', i], target)
    for path in summarize_paths(stats).values():
        assert path['observed']['self']['share'] == 1.
        assert path['wire']['two_hop']['energy'] == 0.
        groups = path['semantic']
        peers = sum(groups[k]['energy'] for k in ('direct', 'two_hop', 'further'))
        assert groups['to_q1']['energy'] + groups['to_q2']['energy'] == pytest.approx(peers)
    replay = {}
    attribute_batch(model, geom, .1, q, xyz, packet['scales'][:, :2], live, noisy, orders,
                    slice(0, len(clean)), replay)
    for i in range(2):
        torch.testing.assert_close(replay['path_000', i], samples['wire', i])
        torch.testing.assert_close(replay['path_111', i], samples['q1_exchange1', i])
        assert all(torch.isfinite(replay[arm, i]).all() for arm in ARMS)


def test_two_factorizations_add_up_including_interactions():
    v = {name: 0. for name in ARMS}
    v.update(path_111=3., keys=1., values=2.)
    assert contribution(v) == dict(gap=3., keys=1., values=2., skip=1., feature=1., modulation=1.)
