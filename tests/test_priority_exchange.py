from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import mask_checks, priority_exchange_experiment as experiment
from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_keep import Inputs, blocks, original_order
from gaussian_jscc.online_geometry_scene import decoded_scene
from gaussian_jscc.priority_cache import SenderCache, add_noise
from gaussian_jscc.priority_exchange import ExchangePolicy, SeparatedExchange, decisions, describe, quote
from gaussian_jscc.priority_exchange_replay import Replay, calibrate, effects
from gaussian_jscc.priority_exchange_experiment import (scope, select_schedule, validation_score,
                                                        with_memory_retry)
from gaussian_jscc.priority_exchange_fit import (TrainingPool, audit, choice_loss, compact, losses,
                                                 portfolio_logit, portfolio_rows, update)
from gaussian_jscc.priority_large import HELDOUT, TRAINING, PERCENTS, assignment
from gaussian_jscc.priority_portfolios import candidates, evidence, increments
from gaussian_jscc.priority_protected import PacketProtection
from gaussian_jscc.priority_reallocation import AllocationDelta
from gaussian_jscc.priority_second_pass import two_passes
from gaussian_jscc.progressive_allocation_codec import allocated_packet
from gaussian_jscc.progressive_power import network, transform
from test_cooperative_link import build


@pytest.fixture
def case():
    torch.manual_seed(176)
    torch.set_num_threads(1)
    n = 64*256-33
    valid = blocks(torch.ones(n, dtype=torch.bool))
    scene = SimpleNamespace(raw=range(n), order=np.random.default_rng(42).permutation(n))
    q = torch.zeros_like(valid, dtype=torch.long)
    q[:, :209] = torch.arange(209) % 3+1
    q[1::2, 209] = 2
    data = Inputs(torch.randn(*q.shape, 187), valid, valid.sum(1),
                  torch.zeros(*q.shape, 1, dtype=torch.long), torch.ones(*q.shape, 1))
    bids = torch.randn(*q.shape, 3)*.1
    shadow = torch.randn(*q.shape, 3, 7)
    options = list(candidates(q, valid, data, bids, shadow))
    return scene, data, q, bids, options


def test_cost_neutral_and_linked(case):
    scene, data, q, bids, options = case
    assert [o.name for o in options] == ['keep_forward', 'keep_reverse', 'upgrade_forward',
                                         'upgrade_reverse', 'linked']
    initial = AllocationUses(scene, original_order(scene, q), 3).fields
    for o in options:
        other = o.fields(scene, initial)
        assert sum(other.values()) == sum(initial.values()) and other['gain'] == initial['gain']
        assert not o.layout[~data.valid].any()
        assert (o.layout != q).sum() == o.edits.shape[0]*o.edits.shape[1]
        if o.name.startswith('keep'):
            sign = 1 if o.name.endswith('forward') else -1
            assert int((o.layout > 0).sum()-(q > 0).sum()) == sign*2*len(o.edits)
            assert other['attributes']-initial['attributes'] == -sign*24*len(o.edits)
        if o.name == 'linked':
            target, neighbor = o.edits[:, :2, 0].T
            assert torch.equal(target//256, neighbor//256)
            assert (data.ids.flatten(0, 1)[target] == neighbor[:, None] % 256).any(1).all()
        with pytest.raises(ValueError):
            o.fields(scene, dict(initial, gain=initial['gain']+6))


def test_scene_price_is_identifiable_only_across_increments(case):
    scene, data, q, bids, options = case
    shift = torch.zeros(3, requires_grad=True)
    point = shift.expand(q.numel(), 3)
    gradients = []
    for option in options:
        z = portfolio_logit(point, portfolio_rows(option.edits, bids, 1.))
        gradients.append(torch.autograd.grad(z, shift)[0])
    jac = torch.stack(gradients)
    torch.testing.assert_close(jac.sum(1), torch.zeros(5), atol=1e-6, rtol=0.)
    assert torch.linalg.matrix_rank(jac[:, 1:]) == 2
    torch.testing.assert_close(jac[0], -jac[1])
    torch.testing.assert_close(jac[2], -jac[3])
    torch.testing.assert_close(jac[4], torch.zeros(3))
    assert jac[0, 0] > 0 and jac[2, 1] > 0


def test_zero_start_matches_prior_then_shifts_budget(case):
    scene, data, q, bids, _ = case
    prior = AllocationDelta(199, .25)
    net = ExchangePolicy(199, .25)
    cap = sum(AllocationUses(scene, original_order(scene, q), 3).fields.values())
    args = data, q, bids, cap, [.13, .1]
    reference = two_passes(prior, *args, 'cpu')
    initial, x, frozen, adjusted = decisions(net, prior, *args, 80, 10., 19)
    for k in initial:
        assert torch.equal(initial[k][0], reference[k][0])
        assert initial[k][1] == reference[k][1]
    torch.testing.assert_close(frozen, adjusted)
    with torch.no_grad():
        net.scene.bias[1] = 1.5
    tuned, _, before, after = decisions(net, prior, *args, 80, 10., 11)
    assert (after[..., 2] > before[..., 2]).all()
    assert (tuned['second'][0] == 3).sum() > (initial['second'][0] == 3).sum()
    assert tuned['second'][1] <= cap
    torch.testing.assert_close(quote(net, x, 19), quote(net, x, 64))


def test_gradient_diagnostics_and_real_group_target(case):
    scene, data, q, bids, options = case
    x = describe(data.points, data.valid, q, bids, AllocationDelta(187, .5), 80, 10.)
    net = ExchangePolicy(187, .5)
    labels = (torch.tensor([[220, 0, 0], [3, 1, 1], [1, 2, 2], [219, 0, 0]]),
              torch.zeros(4), torch.ones(4), torch.tensor([1., 1., 1., .25]))
    truth = []
    for i, option in enumerate(options):
        before = torch.ones(3, 4, 3)
        after = before.clone()
        after[..., 0] += .2 if i % 2 else -.2
        truth.append(evidence(option, before, after))
    sample = compact(x, data.valid, labels, torch.arange(4), options, truth, bids, .5, 'truck')
    tasks = losses(net, sample)
    stats, _ = audit(net, tasks)
    assert all(p.grad is None for p in net.parameters())
    assert stats['heads']['keep']['scene'] > .01 and stats['heads']['upgrade']['scene'] > .01
    for k in ('reopen', 'q2', 'q3', 'shadow', 'linked'):
        assert stats['heads'][k]['scene'] < 1.e-6
    flipped = dict(sample, name='room', summary=sample['summary']+torch.randn_like(sample['summary']),
                   portfolios=[dict(p, gain=-p['gain']) for p in sample['portfolios']])
    opt = torch.optim.AdamW(net.parameters(), lr=2.e-4)
    info = update(net, opt, [sample, flipped], 42, 2)
    assert len(info['gradients']) == 2 and info['gradients'][0]['across_scenes']
    assert info['gradients'][1]['scene']['truck']['heads']['keep']['pool'] > 0
    assert quote(net, x, 32).abs().max() > 0
    pool = TrainingPool([sample, flipped], net.radius.device)
    for i, current in enumerate([sample, flipped]):
        index = torch.arange(pool.starts[i], pool.starts[i+1])
        one = losses(net, current)
        together = losses(net, pool.batch(index, i, diagnostic=True))
        for task in one:
            if task != 'anchor':
                torch.testing.assert_close(one[task], together[task], rtol=2.e-5, atol=1.e-6)


def test_choice_retains_sizes_of_two_negative_changes(case):
    _, _, q, bids, options = case
    items = [portfolio_rows(o.edits, torch.zeros_like(bids), 1.) for o in options[:2]]
    for i, p in enumerate(items):
        p.update(gain=-.0001/(i+1), confidence=1.)
    shift = torch.zeros(3, requires_grad=True)
    loss = choice_loss(shift.expand(q.numel(), 3), items)
    grad, = torch.autograd.grad(loss, shift)
    assert grad[0] > 0 and grad[1] < 0 and grad[2] < 0


@torch.no_grad()
def test_mask_preflight_checks_gradient_without_consuming_rng(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (8, 6))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: None)
    stats = dict(ordinary_vs_masked_max_abs=0., zero_mask_gradient_norm=.04, zero_mask_nonzero_count=1)

    def probe(raw, camera, degree):
        assert torch.is_grad_enabled() and degree == 0
        assert raw.shape == (1, 14) and camera.original_image.shape == (3, 32, 32)
        return stats

    monkeypatch.setattr(mask_checks, 'check_masked_renderer', probe)
    rng = torch.get_rng_state()
    result = mask_checks.check_mask_backend('cpu')
    assert result == dict(stats, architecture='sm_86')
    assert torch.equal(rng, torch.get_rng_state()) and not torch.is_grad_enabled()
    for bad in (0., float('nan'), float('inf')):
        stats['zero_mask_gradient_norm'] = bad
        with pytest.raises(RuntimeError, match='梯度'):
            mask_checks.check_mask_backend('cpu')


def test_mask_backend_failure_does_not_retry_full_scene(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda device: (8, 6))

    def fail(*args):
        raise torch.cuda.OutOfMemoryError('invalid bin buffer size')

    monkeypatch.setattr(mask_checks, 'check_masked_renderer', fail)
    trace = []
    with pytest.raises(RuntimeError, match='sm_86.*invalid bin buffer') as caught:
        with_memory_retry(lambda *_: mask_checks.check_mask_backend('cpu'), 384, 16, trace=trace)
    assert len(trace) == 1 and isinstance(caught.value.__cause__, torch.cuda.OutOfMemoryError)


def test_memory_retry_keeps_noise_batch():
    executed = []
    geometry = SimpleNamespace(detail_nodes=16384)

    def run(blocks, host):
        if blocks > 48:
            raise torch.cuda.OutOfMemoryError('test allocation')
        assert geometry.detail_nodes == 4096
        return blocks, host

    assert with_memory_retry(run, 192, 16, trace=executed, geometry=geometry) == (48, True)
    assert [r['blocks'] for r in executed] == [192, 192, 96, 48]
    assert [r['detail_nodes'] for r in executed] == [16384, 16384, 8192, 4096]
    assert geometry.detail_nodes == 16384
    assert all(r['error'] == 'CUDA OOM' for r in executed[:-1])
    assert all(r['message'] == 'test allocation' for r in executed[:-1])


def test_training_cycle_reuses_only_matched_labels(case, monkeypatch, tmp_path):
    from gaussian_jscc import priority_exchange_experiment as run, priority_exchange_render as renderer
    from gaussian_jscc.priority_interventions import explore

    scene, data, q, _, _ = case
    scene.name = 'truck'
    cap = sum(AllocationUses(scene, original_order(scene, q), 3).fields.values())
    ref = (cap*100+79)//80
    prior = AllocationDelta(199, 1.)
    net = ExchangePolicy(199, 1.)
    bids = q[..., None]-torch.tensor([.5, 1.5, 2.5])
    task = dict(name='truck', percent=80, seed=10, first_draw=100,
                panels=[[str(i*32+j) for j in range(32)] for i in range(3)])
    monkeypatch.setattr(run, 'make_policy', lambda *args: (SimpleNamespace(data=data), ref, {}))
    monkeypatch.setattr(run, 'anchor', lambda *args, **kwargs: (q, bids))
    monkeypatch.setattr(run, 'resident_limit', lambda _: 10**8)
    calls = []

    def collect(*args, **kwargs):
        assert torch.equal(args[5], q)
        pairs = torch.cat([opt.pairs for opt in explore(q, data.valid, bids, 12)])
        return dict(pairs=pairs, direct=torch.zeros(len(pairs), 3), channel=torch.rand(len(pairs), 12),
                    shadow=torch.randn(*q.shape, 3, 7), views=task['panels'], first_draw=100)

    class Packets:
        def __init__(self, *args):
            self.cache = SimpleNamespace(start_draw=lambda draw: calls.append(draw))

        def targets(self, names):
            self.ref, self.cams = None, names

        def append(self, layout, fields):
            assert sum(fields.values()) == cap

        def measure(self, i):
            return torch.tensor([.01+.0001*i, .03, .002], dtype=torch.double)

    monkeypatch.setattr(run, 'collect', collect)
    monkeypatch.setattr(renderer, 'PairedPackets', Packets)
    args = SimpleNamespace(device='cpu', blocks=32, policy_blocks=16, memory_fraction=1.)
    plan = dict(ply={'truck': 'sha'}, protection={'step': 57366}, snr_db=10., radius=1.)
    bundle = None, None, SimpleNamespace(attribute_batch=16), None, dict(gaps=[1., 1.]), None, None
    inputs = args, plan, bundle, prior, net, scene, task, tmp_path
    sample = run.training_sample(*inputs, 'model')
    assert calls == [100+i*8192 for i in range(12)]
    assert len(sample['portfolios']) == 5
    assert run.training_sample(*inputs, 'model')['x'].equal(sample['x'])
    with pytest.raises(ValueError):
        run.training_sample(*inputs, 'different')
    info = update(net, torch.optim.AdamW(net.parameters()), [sample], 7, 1)
    assert info['steps'] == (len(sample['pairs'])+2047)//2048
    assert len(calls) == 12


def test_photo_only_affects_reentry_and_one_label_per_group(case):
    o = case[-1][0]
    x = torch.zeros(4, 3, 7)
    x[..., 6] = 1.
    inc = increments(x)
    assert (inc[..., 0] == 1).all() and not inc[..., 1:].any()
    a = torch.ones(3, 4, 3, dtype=torch.double)
    b = a.clone()
    b[..., 1] -= .3
    b[..., 2] -= .02
    result = evidence(o, a, b)
    assert result['gain'] == pytest.approx(.12)
    b[0, 1, 2] += .2
    with pytest.raises(ValueError):
        evidence(o, a, b)


@pytest.mark.parametrize('highest', [1, 2, 3])
@torch.no_grad()
def test_true_protection_front_and_back(highest):
    torch.set_num_threads(1)
    scene, endpoints = build()
    attr = endpoints['native']
    scene.order = np.random.default_rng(13).permutation(len(scene.raw))
    q = blocks(torch.ones(len(scene.raw), dtype=torch.long))
    q[0] = 0
    q[1, :32] = 0
    q[2, :3] = highest
    original = original_order(scene, q)
    raw, direct = allocated_packet(scene, attr, original, 3, 10., 122, 1,
                                    clean=True, attribute_noiseless=True, encode_batch=3)
    bank = tuple(network(k).eval() for k in range(1, 4))
    attr.allocation_protection = PacketProtection(bank, 8)
    fields = AllocationUses(scene, original, 3).fields
    cache = SenderCache(scene, attr, 3, SimpleNamespace(attribute_batch=1), fields, q, 2**30)
    actual = cache.append(q, clean=True)
    cache.start_draw(122)
    cache.check_packet(q, 0)
    torch.testing.assert_close(actual, direct)
    tx, ids, _ = cache.packets[0]
    target = transform(raw.received, raw.tiers, raw.counts, bank[:highest], None, 8)
    torch.testing.assert_close(tx.received, target)
    assert tx.protected and tx.attribute_uses == fields['attributes']
    observed = add_noise(tx, ids, cache.noise.flatten(0, 1), attr)
    frame = torch.cat((scene.geom.lower, scene.geom.span))
    rx = SimpleNamespace(frame=frame, unit=torch.tensor(tx.points).float(), gains=tx.gains, power=.1)
    result = decoded_scene(attr, observed, rx, 2)
    inverse = transform(observed.received, raw.tiers, raw.counts, bank[:highest], .05, 8)
    with pytest.raises(ValueError):
        decoded_scene(attr, raw, rx, 2)
    del attr.allocation_protection
    reference = decoded_scene(attr, replace(raw, received=inverse), rx, 2)
    torch.testing.assert_close(result, reference)


def test_selection_includes_all_budgets():
    rows = {name: {f'b{k}': dict(relative=1.) for k in PERCENTS} for name in TRAINING}
    rows['room']['b60']['relative'] = 1.4
    rows['drjohnson'] = {'b80': dict(relative=12.)}
    assert validation_score(rows) == pytest.approx(1.01)


@torch.no_grad()
def test_separated_quotes_center_only_valid_points_and_reproduce_measured_axes(case):
    scene, data, q, bids, options = case
    prior = AllocationDelta(199, .25)
    net = SeparatedExchange(199, .25)
    cap = sum(AllocationUses(scene, original_order(scene, q), 3).fields.values())
    args = data, q, bids, cap, [.13, .1]
    reference = two_passes(prior, *args, 'cpu')
    layouts, x, _, _ = decisions(net, prior, *args, 80, 10., 19)
    for k in layouts:
        assert torch.equal(layouts[k][0], reference[k][0])
        assert layouts[k][1] == reference[k][1]
    net.point[-1].weight.normal_()
    net.region.weight.normal_()
    net.scene[0][-1].bias.fill_(.32)
    net.scene[1][-1].bias.fill_(-.25)
    a = quote(net, x, 19)
    torch.testing.assert_close(a, quote(net, x, 64), rtol=2.e-5, atol=1.e-5)
    assert not a[~data.valid].any()
    price = a[data.valid].mean(0)
    expected = net.controls(x['summary'][-1]).double()
    torch.testing.assert_close(price, net.prices(expected))
    for o, v in zip(options, [expected[0], -expected[0], expected[1], -expected[1], expected[0]*0], strict=True):
        item = portfolio_rows(o.edits, torch.zeros_like(bids), 1.)
        torch.testing.assert_close(portfolio_logit(price.expand(q.numel(), 3), item), v)
    result = decisions(net, prior, *args, 80, 10., 19)[0]
    for layout, spent in result.values():
        assert spent == sum(AllocationUses(scene, original_order(scene, layout), 3).fields.values()) <= cap


def replay_sample(case, changes):
    scene, data, q, bids, options = case
    x = describe(data.points, data.valid, q, bids, AllocationDelta(187, .5), 80, 10.)
    labels = (torch.tensor([[220, 0, 0], [3, 1, 1], [1, 2, 2], [219, 0, 0]]),
              torch.zeros(4), torch.ones(4), torch.tensor([1., 1., 1., .25]))
    fields = AllocationUses(scene, original_order(scene, q), 3).fields
    probes = []
    for opt, benefit in zip(options, changes, strict=True):
        a = torch.ones(3, 4, 3, dtype=torch.double)
        b = a.clone()
        b[..., 0] -= benefit
        probes.append(dict(evidence(opt, a, b), groups=len(opt.edits), fields=opt.fields(scene, fields)))
    sample = compact(x, data.valid, labels, torch.arange(4), options, probes, bids, .5, 'truck')
    check = dict(task=dict(name='truck', percent=80), parent='prior', ply='ply', protection=dict(prior='prior'))
    layout = dict(check, mean_price_change=[0.]*3, uses=sum(fields.values()), cap=sum(fields.values()),
                  tiers=torch.bincount(q[data.valid]).tolist())
    return dict(sample=sample, check=check), layout, probes


def test_real_gain_magnitude_confidence_and_no_move(case):
    def targets(change, confidence=1.):
        raw, meta, probes = replay_sample(case, [-.1, -.2, change, change*.5, -change])
        for item, row in zip(raw['sample']['portfolios'], probes, strict=True):
            item['confidence'] = row['confidence'] = confidence
        return calibrate(raw, meta, probes, [1.]*3, None)['feedback']['target']
    a, b = targets(.001), targets(.01)
    assert a[0] == b[0] == 0
    assert 0 < a[1] < b[1] and b[2] < a[2] < 0
    assert targets(.01, 0.) == [0., 0., 0.]
    raw, meta, probes = replay_sample(case, [.01]*5)
    probes[0]['gain'] *= -1
    with pytest.raises(ValueError):
        effects(probes, meta['uses'])
    with pytest.raises(ValueError):
        effects(probes, meta['uses']+1)


def test_replay_isolation_and_gradients(case, tmp_path):
    raw, meta, probes = replay_sample(case, [.01, -.02, .03, -.01, .01])
    path = tmp_path/'round_01'/'truck'
    path.mkdir(parents=True)
    experiment.write(path/'layout.json', meta)
    experiment.write(path/'probes.json', probes)
    torch.save(raw, path/'samples.pt')
    plan = dict(schedule=[[meta['task']]], protection=meta['protection'], ply=dict(truck='ply'),
                train=['truck'], heldout=['drjohnson'], budgets=[80], replay=dict(scale=[1.]*3))
    bank = Replay(tmp_path, None, plan, 187, 'cpu')
    sample, = bank.refresh(1)
    assert sample['name'] == 'truck_b80'
    assert bank.refresh(1)[0] is sample
    net = SeparatedExchange(187, .5)
    samples = [sample, dict(sample, name='truck_b90')]
    opt = torch.optim.AdamW(net.parameters(), lr=.0002)
    info = update(net, opt, samples, 7, 1)
    check = info['gradients'][0]
    assert set(check['branch']) == {'local', 'keep', 'upgrade'}
    for row in check['scene'].values():
        assert row['cosines']['keep__upgrade'] == pytest.approx(0.)
        assert row['heads']['linked']['point'] > 0.
        for t in ('keep', 'upgrade'):
            assert row['heads'][t]['scene'] > 0.
            assert not any(row['heads'][t][h] for h in ('point', 'pool', 'region'))
        assert not any(row['heads'][t]['scene'] for t in ('reopen', 'q2', 'q3', 'shadow', 'linked', 'anchor'))


def test_four_scenes_reuses_original_assignments_and_excludes_heldout():
    record = dict(train_view_names=list(range(300)), validation_view_names=[301], test_view_names=[302])
    schedule = [[assignment(n, i, 42, record) for n in TRAINING] for i in range(1, 6)]
    assert scope(False) == (TRAINING, HELDOUT)
    assert select_schedule(schedule, TRAINING) == schedule
    train, held = scope(True)
    assert train == ('truck', 'playroom', 'bonsai') and held == ('drjohnson',)
    small = select_schedule(schedule, train)
    assert small == [tasks[:3] for tasks in schedule]
    with pytest.raises(ValueError):
        select_schedule(schedule[:-1], train)
    rows = {name: {f'b{k}': dict(relative=1.) for k in PERCENTS} for name in train}
    rows['bonsai']['b60']['relative'] = 1.15
    rows['drjohnson'] = {'b80': dict(relative=10.)}
    assert validation_score(rows, train) == pytest.approx(1.01)
    with pytest.raises(ValueError):
        validation_score(rows, train+held)


def test_fresh_prior_evaluation_omits_second_pass_timing(case, tmp_path, monkeypatch):
    scene, data, base, bids, _ = case
    scene.name = 'truck'
    args = SimpleNamespace(device='cpu', out=tmp_path, blocks=16, policy_blocks=16)
    config = SimpleNamespace(attribute_batch=1)
    bundle = None, SimpleNamespace(attr_mean=torch.zeros(1)), config, None, dict(gaps=[.13, .1]), None, None
    prior, net = AllocationDelta(199, .25), ExchangePolicy(199, .25)
    ref = sum(AllocationUses(scene, original_order(scene, base), 3).fields.values())
    monkeypatch.setattr(experiment, 'make_policy', lambda *a: (SimpleNamespace(data=data), ref, None))
    monkeypatch.setattr(experiment, 'anchor', lambda *a, **k: (base, bids))
    monkeypatch.setattr(experiment, 'specs_for', lambda *a, **k: [None])
    monkeypatch.setattr(experiment, 'reference_views', lambda *a, **k: None)
    monkeypatch.setattr(experiment, 'compare', lambda *a: {})
    calls = []

    def measure(scene, bundle, specs, measure, q, uses, cap, ref, folder, blocks, host):
        assert uses <= cap == ref and blocks == args.blocks
        calls.append((q, uses))
        return dict(distortion=1., uses=uses)

    monkeypatch.setattr(experiment, 'measured', measure)
    plan = dict(trials=3, budgets=[100], snr_db=10.)
    experiment.evaluate(args, plan, bundle, prior, net, scene, tmp_path, False)
    assert len(calls) == 2 and torch.equal(calls[0][0], calls[1][0]) and calls[0][1] == calls[1][1]


@torch.no_grad()
def test_tier_only_reorder_also_pairs_changed_xyz_slots():
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.order = np.arange(len(scene.raw))
    attr = endpoints['native']
    attr.allocation_protection = PacketProtection(tuple(network(k).eval() for k in range(1, 4)), 8)
    q = blocks(torch.ones(len(scene.raw), dtype=torch.long))
    q[0, :4] = torch.tensor([2, 2, 3, 3])
    edit = q.clone()
    edit[0, :4] = torch.tensor([3, 3, 2, 2])
    cost = AllocationUses(scene, original_order(scene, q), 3).fields
    replay = SenderCache(scene, attr, 3, SimpleNamespace(attribute_batch=1), cost, q, 2**30)
    replay.append(q)
    replay.append(edit)
    assert not torch.equal(replay.packets[0][1], replay.packets[1][1])
    assert replay.align[0] is None
    assert any(mapping is not None for mapping in replay.align[1].index.values())
