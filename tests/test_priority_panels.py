from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import priority_cache as cache, priority_residual_experiment as experiment
from gaussian_jscc.allocation_distortion import ImageDistortion
from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_exchange import verify
from gaussian_jscc.context_keep import blocks, original_order
from gaussian_jscc.priority_cache import RenderTargets, SenderCache, add_noise, check_repeat
from gaussian_jscc.priority_panels import camera_panels, consistency, expanded_candidates, halves, panel_targets
from gaussian_jscc.priority_residual import candidates, fit
from gaussian_jscc.progressive_allocation_codec import allocated_packet
from test_cooperative_link import build


def test_scene_transition_recovers_allocator_reservations_within_process_cap(monkeypatch):
    mib = 2**20
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (5000*mib, 24000*mib))
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: 6000*mib)
    assert cache.resident_limit(.34) == (8160-3300)*mib
    assert cache.resident_limit(.5) == (11000-3300)*mib


def test_coverage_keeps_first_four_and_deduplicates_sparse_blocks():
    s = torch.linspace(-1., 1., 256).expand(5, 256)
    base = torch.bucketize(s.contiguous(), torch.tensor([-.8, -.4, .4]))
    base[1:] = 0
    base[1, :3] = torch.tensor([1, 2, 3])
    base[2].fill_(1)
    base[3, :17] = 2
    base[3, 17:21] = 3
    first = list(candidates(base, s, 42))
    options = list(expanded_candidates(base, s, 42, .18))
    assert len(options) == 12
    seen = set()
    for i, (alt, pairs) in enumerate(options):
        if i < len(first):
            assert torch.equal(pairs, first[i][1]) and torch.equal(alt, first[i][0])
        verify(base, alt)
        assert (base != alt).sum() == 2*len(pairs)
        assert len(pairs[:, 0].unique()) == len(pairs)
        for r, a, b, k in pairs.tolist():
            assert base[r, a] == k+1 and base[r, b] == k+2
            assert (r, a, b) not in seen
            seen.add((r, a, b))
            if i >= len(first):
                assert s[r, b]-s[r, a] < .36


def test_camera_panels_share_no_view_and_preserve_first_group():
    rec = dict(train_view_names=list(range(150)), validation_view_names=[151], test_view_names=[152])
    scene = SimpleNamespace(record=rec)
    first = list(range(32))
    views = camera_panels(scene, 11, first)
    assert views[0] == first and len(set(sum(views, []))) == 96
    rec['test_view_names'].append(44)
    with pytest.raises(ValueError):
        camera_panels(scene, 11, first)


def test_soft_targets_only_change_prior_when_both_halves_agree():
    g = torch.tensor([[1., 1., 1., 1.], [-1., -1., -1., -1.], [2., 2., -1., -1.],
                      [0., 0., 0., 0.], [2., 2., 1., 1.]]).repeat(1, 3)
    head = torch.tensor([0, 1, 0, 1, 1])
    gap = torch.tensor([-.03, -.06, -.08, -.07, -.8])
    y, w = panel_targets(gap, head, g, .18)
    assert torch.equal(y[:2], torch.tensor([1., 0.]))
    torch.testing.assert_close(y[2:4], (gap[2:4]/.18).sigmoid())
    assert w[2] > 0 and w[3] == w[4] == 0
    torch.testing.assert_close(w[head == 0].sum(), w[head == 1].sum())
    assert consistency(g, head, gap, .18)['q12']['half_flip'] == .5
    # 两半的相机构成相同，交换相机组顺序不会改变结果。
    a, b = halves(torch.arange(12.).view(1, -1))
    assert a.item() == 4.5 and b.item() == 6.5
    net = fit(torch.randn(5, 2, 4), gap, head, g, .18, 3, 'cpu', epochs=2, replicated=True)
    assert torch.isfinite(net(torch.randn(5, 4))).all()


@pytest.mark.parametrize('offload', [False, True])
@torch.no_grad()
def test_shared_noise_and_clean_packet_match_original_delivery(monkeypatch, offload):
    # 强制走主存缓存，跨越多段和不完整的最后一段。
    monkeypatch.setattr(cache, 'REPLAY_CHUNK_BYTES', 17*96*4)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: 1)
    monkeypatch.setattr(torch.Tensor, 'pin_memory', lambda *_: pytest.fail('整份布局不能长期锁页'))
    scene, endpoints = build()
    attr = endpoints['native']
    scene.order = np.random.default_rng(11).permutation(len(scene.raw))
    q = blocks(torch.randint(1, 4, (len(scene.raw),)))
    q[1] = 0
    q[0, :3] = torch.tensor([1, 2, 3])
    other = q.clone()
    other[0, :3] = torch.tensor([3, 2, 1])
    fields = AllocationUses(scene, original_order(scene, q), 3).fields
    sender = SenderCache(scene, attr, 2, SimpleNamespace(attribute_batch=1), fields, q, 0 if offload else 2**30)
    for plan in (q, other):
        sender.append(plan)
    assert sender.host == (2 if offload else 0)
    for draw in (17, 29):
        sender.start_draw(draw)
        for (tx, ids, _), plan in zip(sender.packets, (q, other)):
            actual = add_noise(tx, ids, sender.noise.flatten(0, 1), attr)
            assert actual.received.data_ptr() != tx.received.data_ptr()
            original, _ = allocated_packet(scene, attr, original_order(scene, plan), 3, 10., draw, 1, encode_batch=2)
            torch.testing.assert_close(actual.received, original.received, atol=0., rtol=0.)
            torch.testing.assert_close(actual.gains, original.gains)
            assert np.array_equal(actual.points, original.points)
            assert actual.attribute_uses == fields['attributes']
        sender.check_packet(q, 0)
        sender.check_packet(other, 1)
        with pytest.raises(ValueError, match='缓存收包'):
            sender.check_packet(q, 1)
    assert check_repeat(torch.ones(10), torch.ones(10)) == 0
    with pytest.raises(ValueError):
        check_repeat(torch.ones(10), torch.zeros(10))


@pytest.mark.parametrize('host', [False, True])
def test_cached_ssim_matches_value_and_gradient(monkeypatch, host):
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: 1)
    monkeypatch.setattr(torch.Tensor, 'pin_memory', lambda *_: pytest.fail('相机缓存不能长期锁页'))
    cam = object()
    target = torch.rand(3, 32, 32)
    ref = SimpleNamespace(degree=3, white_background=False, get=lambda *_: target)
    obj = ImageDistortion('mse_ssim', 1/3)
    cached = RenderTargets([cam], ref, 'cpu', obj, 0 if host else 2**30)
    assert cached.host == int(host)
    x = torch.rand_like(target, requires_grad=True)
    a = obj.combine(obj.components(x, target))
    b = cached.combine(cached.components(x, cached.get(cam, 'cpu')))
    torch.testing.assert_close(a, b, atol=0., rtol=0.)
    torch.testing.assert_close(torch.autograd.grad(a, x)[0], torch.autograd.grad(b, x)[0], atol=0., rtol=0.)


@pytest.mark.parametrize('drift', [False, True])
def test_collect_panels_resumes_and_reuses_only_matching_first_draws(monkeypatch, tmp_path, drift):
    score = torch.linspace(-1., 1., 256).expand(3, 256)
    base = torch.bucketize(score.contiguous(), torch.tensor([-.85, -.3, .4]))
    rec = dict(train_view_names=list(range(120)), validation_view_names=[122], test_view_names=[123])
    scene = SimpleNamespace(name='truck', record=rec, views=lambda selected: ({n: n for n in selected}, None))
    config = SimpleNamespace(attribute_batch=2)
    old = tmp_path/'prev'/'truck'
    new = tmp_path/'new'
    old.mkdir(parents=True)
    new.mkdir()
    calls = []
    verified = []

    def direction(before, after, ids, n, *args, **kwargs):
        return -torch.bincount(ids[ids >= 0], minlength=n).double()

    class Sender:
        device = torch.device('cpu')
        host = 0

        def __init__(self, *args):
            self.packets = []

        def append(self, q):
            self.packets.append(q)

        def start_draw(self, draw):
            self.draw = draw

        def check_packet(self, q, index):
            assert torch.equal(q, self.packets[index])
            verified.append(index)

        def receive(self, model, index):
            if index > 0:
                calls.append((self.draw, index))
                if len(calls) == 2:
                    raise RuntimeError('模拟采集中断')
            return self.packets[index]

    for module in (experiment, cache):
        monkeypatch.setattr(module, 'directional', direction)
    monkeypatch.setattr(experiment, 'original_order', lambda scene, q: q)
    monkeypatch.setattr(experiment, 'AllocationUses', lambda *a: SimpleNamespace(fields={}))
    monkeypatch.setattr(experiment, 'deliver', lambda *a, **k: (0, None))
    monkeypatch.setattr(cache, 'SenderCache', Sender)
    monkeypatch.setattr(cache, 'RenderTargets', lambda *a: SimpleNamespace(host=0))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (8*2**30, 8*2**30))
    inputs = scene, None, None, config, None, base, score, {}
    pair0, _, _, gain0 = experiment.collect(*inputs, old, 17, 192, .15)
    if drift:
        path = old/'draw_0_option_0.pt'
        row = cache.load(path)
        row['gain'] *= 2
        cache.save(path, row)
    initial = experiment.training_specs(scene, 17)
    args = *inputs, new, 17, 192, .15, initial, old.parent, .34
    with pytest.raises(RuntimeError, match='模拟采集中断'):
        cache.collect_panels(*args)
    assert calls == [(initial[1][0], 1), (initial[1][0], 2 if drift else 5)]
    assert verified == ([0, 1] if drift else [])
    pair, _, _, gain = cache.collect_panels(*args)
    assert gain.shape == (len(pair), 12) and torch.equal(pair[:len(pair0)], pair0)
    assert torch.equal(gain[:len(pair0), :3], gain0)
    expected = 12*12 if drift else 12*12-11
    assert len(list(new.glob('panel_*.pt'))) == len(set(calls)) == expected
    assert len(calls) == expected+1
    monkeypatch.setattr(cache, 'SenderCache', None)
    assert torch.equal(cache.collect_panels(*args)[-1], gain)
    with pytest.raises(ValueError, match='缓存'):
        cache.collect_panels(*inputs, new, 17, 192, .15, (initial[0][::-1], initial[1]), old.parent, .34)
