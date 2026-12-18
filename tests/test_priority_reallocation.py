from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import priority_interventions as sampling
from gaussian_jscc import priority_reallocation_fit as evaluation
from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_keep import Inputs, blocks, original_order
from gaussian_jscc.priority_cache import SenderCache
from gaussian_jscc.priority_interventions import explore, intervene
from gaussian_jscc.priority_reallocation import (AllocationDelta, allocate, fit, project, sender_inputs,
                                                 shadow_pairs, supervision)
from gaussian_jscc.priority_reallocation_fit import changes
from gaussian_jscc.progressive_allocation_codec import allocated_packet
from test_cooperative_link import build


def fixture():
    count = 256*11-139
    valid = blocks(torch.ones(count, dtype=torch.bool))
    score = torch.randn(valid.shape, generator=torch.Generator().manual_seed(44))
    base = torch.bucketize(score, torch.tensor([-.6, 0., .8]))*valid
    bids = score[..., None]-torch.tensor([0., .6, 1.4])
    scene = SimpleNamespace(order=np.random.default_rng(41).permutation(count), raw=range(count))
    return scene, valid, base, bids


def test_transfers_and_reentry_preserve_probe_costs_and_cover_both_blocks():
    scene, valid, base, bids = fixture()
    def fields(q):
        return AllocationUses(scene, original_order(scene, q), 3).fields
    options = list(explore(base, valid, bids, 3))
    assert len(options) == 12
    seen = set()
    for opt in options:
        a, b, h = opt.pairs.T
        k = h[0]
        assert fields(opt.layout) == fields(base)
        assert (opt.layout != base).sum() == 2*len(a)
        assert (opt.layout.flatten()[a] == k+1).all() and (opt.layout.flatten()[b] == k).all()
        assert ((a//256 == b//256) == (k == 0)).all()
        touched = torch.bincount(opt.groups[opt.groups >= 0])
        assert (touched == (1 if k == 0 else 2)).all()
        assert torch.equal(opt.groups[a//256], opt.groups[b//256])
        assert torch.equal(opt.membership(base), torch.cat([opt.groups[:, None].expand_as(q)[q > 0]
                                                            for q in (base, opt.layout)]))
        for key in opt.pairs.tolist():
            assert tuple(key) not in seen
            seen.add(tuple(key))
    with pytest.raises(ValueError):
        intervene(base, valid, torch.tensor([base.numel()-1]), torch.tensor([base.numel()-2]), 0)


@torch.no_grad()
def test_cache_reencodes_semantic_branch_and_noise_after_reopening():
    scene, endpoints = build()
    attr = endpoints['native']
    scene.order = np.random.default_rng(190).permutation(len(scene.raw))
    q = blocks(torch.ones(len(scene.raw), dtype=torch.long))
    q[0, :4] = torch.tensor([0, 1, 2, 3])
    other = q.clone()
    other[0, :2] = torch.tensor([1, 0])
    fields = AllocationUses(scene, original_order(scene, q), 3).fields
    cache = SenderCache(scene, attr, 16, SimpleNamespace(attribute_batch=1), fields, q, 2**30)
    cache.start_draw(87)
    for j, v in enumerate([q, other]):
        clean = cache.append(v, clean=True)
        cache.check_packet(v, j)
        _, target = allocated_packet(scene, attr, original_order(scene, v), 3, 10., 87, 1,
                                     clean=True, encode_batch=16)
        torch.testing.assert_close(clean, target)


def cost(scene, q):
    return sum(AllocationUses(scene, original_order(scene, q), 3).fields.values())


def test_prefix_ledger_matches_exhaustive_nonmonotonic_costs():
    # 含空块、非整齐尾块、层间平分和非单调的上层树开销。
    scene = SimpleNamespace(raw=range(519), order=np.random.default_rng(712).permutation(519))
    valid = blocks(torch.ones(519, dtype=torch.bool))
    bids = torch.randint(-4, 5, (3, 256, 3), generator=torch.Generator().manual_seed(411)).double()
    fixed = torch.zeros_like(valid)
    fixed[0, :8] = True
    fixed[2, :5] = True
    for mask in (None, fixed):
        # 窄分数集合里逐步添加事件，以完整账本作为独立参照。
        allowed = valid if mask is None else mask
        positions = allowed.flatten().nonzero().flatten().tolist()
        first = int(mask is not None)
        events = sorted(((k, i) for k in range(first, 3) for i in positions),
                        key=lambda z: -float(bids.view(-1, 3)[z[1], first:z[0]+1].min()))
        q = torch.zeros_like(valid).long() if mask is None else mask.long()
        caps = (990, 1100, 1600, 1700, 3400, 8900, 27112, 50000)
        expected = {}
        if first:
            expected.update({c: q.clone() for c in caps if cost(scene, q) <= c})
        for _, i in events:
            q.flatten()[i] += 1
            charge = cost(scene, q)
            for cap in caps:
                if charge <= cap:
                    expected[cap] = q.clone()
        for cap in caps:
            if cap in expected:
                q, used = project(bids, valid, cap, mask)
                assert torch.equal(q, expected[cap])
                assert used == cost(scene, q) <= cap
            else:
                with pytest.raises(ValueError):
                    project(bids, valid, cap, mask)


def test_cross_block_transfer_and_reopening_with_no_source_cost_increase():
    scene, valid, base, bids = fixture()
    cap = cost(scene, base)
    # 一个低档密集区提高两档报价，另一片区域释放名额。
    bids[0, :, 1:] += 9
    bids[1, :, 1:] -= 9
    bids[2, :, 0] = 10
    bids[3, :, 0] = -10
    zero = AllocationDelta(5, .18)
    x = torch.randn(*base.shape, 5)
    models = allocate(zero, x, bids, valid, base, cap, (.6, .8))
    shifted = allocate(zero, x, bids+torch.tensor([0., 5., -6.]), valid, base, cap, (.6, .8))
    assert all(torch.equal(models[k][0], shifted[k][0]) for k in models)
    across, joint = [models[k][0] for k in ('across', 'joint')]
    assert torch.equal(across > 0, base > 0)
    assert (across[0] >= 2).sum() > (base[0] >= 2).sum()
    assert (across[1] >= 2).sum() < (base[1] >= 2).sum()
    stats = changes(base, joint, valid)
    assert stats['dropped'] > 0 and stats['reopened'] > 0
    assert (joint[2] > 0).all() and not joint[3].any()
    assert all(cost(scene, q) == used <= cap and not q[~valid].any() for q, used in models.values())


def test_shadow_for_each_real_q0_and_newly_available_readers():
    _, valid, base, bids = fixture()
    base[0] = 0
    shadow = torch.zeros(*base.shape, 3, 7)
    shadow[0, :, :, 1] = 3
    shadow[0, :, :, 5] = 9
    shadow[0, :, :, 6] = 2
    pairs, gains = shadow_pairs(base, valid, bids, shadow)
    assert torch.equal(pairs[:, 0], (valid & (base == 0)).flatten().nonzero().flatten())
    assert (base.flatten()[pairs[:, 1]] > 0).all()
    assert (gains[:256] == 4).all()
    q = torch.zeros(1, 256, dtype=torch.long)
    q[0, 1:3] = 1
    ids = torch.zeros(1, 256, 2, dtype=torch.long)
    ids[0, 1, 1] = 2
    edges = torch.zeros_like(ids).float()
    edges[0, 1] = 1
    data = Inputs(torch.rand(1, 256, 187), torch.ones_like(q).bool(), torch.tensor([2]), ids, edges)
    x = sender_inputs(data, q, 'cpu')
    assert x.shape[-1] == 199 and torch.isclose(x[0, 0, 189], torch.tensor(1.5).log())


def test_real_supervision_combines_both_branches_and_learns_three_actions():
    _, valid, base, bids = fixture()
    opts = list(explore(base, valid, bids, 173))
    pairs = torch.cat([o.pairs for o in opts])
    n = len(pairs)
    keep = pairs[:, 2] == 0
    feedback = dict(pairs=pairs, channel=-torch.ones(n, 12), direct=keep[:, None].float().expand(n, 3)*2,
                    shadow=torch.randn(*base.shape, 3, 7))
    samples, stats = supervision(base, valid, bids, feedback, .18)
    assert stats['shadow'] == int((valid & ~base.bool()).sum())
    assert (samples[2][:keep.sum()] == 1.).all()
    assert (samples[2][samples[0][:, 2] > 0] == 0.).all()
    x = torch.randn(*base.shape, 6)
    net = fit([(x, valid, samples)]*2, .18, 22, 'cpu', 2)
    z = net(x)
    assert z.isfinite().all() and (z.std((0, 1)) > 0).all()
    feedback['direct'][~keep] = 1.
    with pytest.raises(ValueError):
        supervision(base, valid, bids, feedback, .18)


@pytest.mark.parametrize('offload', [False, True])
def test_complete_collection_branches_and_resume(tmp_path, monkeypatch, offload):
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: 1)
    monkeypatch.setattr(torch.Tensor, 'pin_memory', lambda *_: pytest.fail('直解点云不能长期锁页'))
    scene, valid, base, bids = fixture()
    scene.name = 'truck'
    scene.record = dict(train_view_names=list(range(128)), validation_view_names=[130], test_view_names=[135])
    scene.views = lambda selected: ({x: x for x in selected}, None)
    seen, direct_calls = set(), []

    class Sender:
        host = 0
        device = torch.device('cpu')

        def __init__(self, *args):
            self.packets = []

        def start_draw(self, draw):
            self.draw = draw

        def append(self, q, clean=False):
            self.packets.append(q)
            if clean:
                return q

        def check_packet(self, q, index):
            assert torch.equal(self.packets[index], q)

        def receive(self, model, index):
            assert (index, self.draw) not in seen
            seen.add((index, self.draw))
            return self.packets[index]

    def directional(original, altered, groups, size, *args, clean):
        assert torch.equal(original, base)
        assert len(groups) == 2*int((base > 0).sum())
        if clean:
            assert not torch.equal(original > 0, altered > 0)
            direct_calls.append(size)
        return torch.full((size,), -2. if clean else 1.)

    monkeypatch.setattr(sampling, 'SenderCache', Sender)
    monkeypatch.setattr(sampling, 'resident_limit', lambda _: 2**30)
    monkeypatch.setattr(sampling, 'RenderTargets', lambda *a: SimpleNamespace(host=0))
    monkeypatch.setattr(sampling, 'directional', directional)
    monkeypatch.setattr(sampling, 'Predictions', lambda *a: None)
    monkeypatch.setattr(sampling, 'dense_labels', lambda *a: torch.ones(*base.shape, 7))
    args = (scene, None, None, SimpleNamespace(attribute_batch=16), None, base, valid, bids,
            {}, tmp_path, 2, 192, .5)
    result = sampling.collect(*args, offload=offload)
    k = result['pairs'][:, 2]
    assert len(seen) == 12*13+3 and len(direct_calls) == 3*4
    assert (result['direct'][k == 0] == 2).all() and not result['direct'][k > 0].any()
    assert result['channel'].shape == (len(k), 12) and (result['channel'] == -1).all()
    assert result['shadow'].shape == (*base.shape, 3, 7)
    monkeypatch.setattr(sampling, 'SenderCache', None)
    again = sampling.collect(*args)
    assert torch.equal(result['channel'], again['channel'])
    with pytest.raises(ValueError):
        sampling.record(tmp_path/'shadow_0.pt', {}, (*base.shape, 7), None)


def test_train_and_compare_uses_identical_validation_and_reloads_model(tmp_path, monkeypatch):
    scene, valid, base, bids = fixture()
    name = 'truck'
    scene.name = name
    inputs = Inputs(torch.randn(*base.shape, 187), valid, valid.sum(1),
                    torch.randint(256, (*base.shape, 3)), torch.rand(*base.shape, 3))
    pairs = torch.cat([o.pairs for o in explore(base, valid, bids, 147)])
    evidence = dict(pairs=pairs, channel=torch.randn(len(pairs), 12), direct=torch.zeros(len(pairs), 3),
                    shadow=torch.randn(*base.shape, 3, 7), views=[[1], [2], [3]])
    out = tmp_path/'new'
    (out/name).mkdir(parents=True)
    sampling.save(out/name/'feedback.pt', evidence)
    args = SimpleNamespace(out=out, previous=tmp_path/'previous')
    plan = dict(epochs=1, trials=3, radius=.18, gaps=[.6, .8], seed=710)
    specs = [SimpleNamespace(views=('valid',), draw=i) for i in range(3)]
    monkeypatch.setattr(evaluation, 'specs_for', lambda *_: specs)
    monkeypatch.setattr(evaluation, 'reference_views', lambda *args, **kw: None)

    def assess(folder, model, attr, source, q, trials, *args):
        folder.mkdir(exist_ok=True, parents=True)
        fields = AllocationUses(source, original_order(source, q), 3).fields
        total = sum(fields.values())
        point = dict(source_psnr=28., photo_psnr=25.)
        for i, spec in enumerate(trials):
            row = dict(draw=spec.draw, snr_db=10., fields=fields, measured_uses=total,
                       received=dict(views=[dict(name='valid', **point)]))
            evaluation.write(folder/f'{i}.json', row)
        return dict(**point, uses=total, trials=len(trials), clean_source_psnr=32., clean_photo_psnr=27.,
                    distortion=.02, attributes=fields['attributes'], gain=fields['gain'],
                    geometry=total-fields['attributes']-fields['gain'])
    monkeypatch.setattr(evaluation, 'assess', assess)
    reference = assess(args.previous/name/'adjusted', None, None, scene, base, specs)
    scenes = {name: (scene, inputs, base, bids, cost(scene, base)*5//4+2, reference, evidence)}
    call = args, None, SimpleNamespace(attr_mean=torch.zeros(())), None, None, plan, scenes
    evaluation.train_and_compare(*call)
    expected = evaluation.read(out/'complete.json')
    assert 'vs_across' in expected['results'][name]['joint']
    monkeypatch.setattr(evaluation, 'fit', None)
    evaluation.train_and_compare(*call)
    assert evaluation.read(out/'complete.json') == expected
