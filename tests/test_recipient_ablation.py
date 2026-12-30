from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import recipient_ablation as audit
from gaussian_jscc import prefix_feedback_experiment as reference
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.attribute_neighborhood import diagnostic_edge, neighborhood
from gaussian_jscc.conditional_delivery_experiment import upgrade
from gaussian_jscc.data import to_raw
from gaussian_jscc.pointnet_context import gather
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, THREE_RATES
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_supervision import assess_attributes
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_semantic_attribute_controls import Reference, cameras, model_data, synthetic_render
from test_spatial_content import activate


@pytest.fixture
def mixed():
    torch.set_num_threads(1)
    torch.manual_seed(337)
    semantic, raw, geom, f, _ = model_data(PRIVATE_ONLY)
    cfg = LayerConfig(rates=THREE_RATES, hidden=16, neighbors=8, wire_repair=True,
                      attribute_context=True, spatial_content=True, spatial_variant='split')
    model = LayeredAttributeCodec(semantic, cfg).eval()
    activate(model)
    with torch.no_grad():
        for layer in model.attribute_context:
            for group in layer.receiver.groups:
                group.output.weight.normal_(std=.2)
        for head in model.wire_repair.layers:
            head.context.readout[-1].weight.normal_(std=.04)
    new = upgrade(model)
    with torch.no_grad():
        new.delivery_decoder.coverage.network[-1].bias.fill_(.2)
        new.delivery_decoder.branches['dc'].readout[1].bias.fill_(.1)
    for arm in (model, new):
        arm.set_scene_geometry(geom)
    # 第一块中两档均有多位供给者，第二块中 q1 只有一位 q2 邻居。
    q = torch.tensor([[1, 3, 2, 0, 1, 2, 3, 1], [1, 2, 0, 0, 0, 0, 0, 0]])
    return model, new, geom, f, q


@pytest.mark.parametrize('which', [0, 1])
@torch.no_grad()
def test_same_packet_matches_explicit_edge_caps(mixed, which):
    model = mixed[which]
    geom, f, q = mixed[2:]
    data = masked_batch(model, f, q)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    graph = neighborhood(model.neighbor, xyz, q > 0)
    recipients = audit.beneficiaries(q, graph)
    assert recipients.tolist() == [[1, 0, 2, 0, 1, 2, 0, 1], [1, 0, 0, 0, 0, 0, 0, 0]]
    signal, scales = model.encode(data[..., 59:], q, 10., xyz=xyz)
    received = model.transmit(signal, 10.)
    original = [x.clone() for x in (q, xyz, received, scales)]
    with patch.object(model.wire_repair, 'forward', wraps=model.wire_repair.forward) as repair:
        rows = {k: (value, mask) for k, value, mask in
                audit.message_variants(model, received, scales, q, xyz, graph, 10., recipients)}
        assert repair.call_count == 1
    full, active = rows['full']
    assert torch.equal(active, q > 0)
    assert torch.equal(full, model.receive(received, scales, q, xyz, 10.)[0])
    donors = gather(q, graph.ids)
    for tier in (1, 2):
        eligible = graph.valid & (q == tier)[..., None] & (donors > tier)
        one = diagnostic_edge(q, graph.ids, graph.valid, tier, lower=False)
        for mode, edge in (('high_base', one), ('high_all', eligible)):
            trace = []
            direct, _ = model.receive(received, scales, q, xyz, 10., context_mode=mode,
                                      context_focus=tier, prefix_trace=trace)
            for level, (_, own, visible, _, _) in enumerate(trace, 1):
                assert torch.equal(own, q.clamp_max(level))
                assert torch.equal(visible, donors.masked_fill(edge, tier).clamp_max(level))
            y, mask = rows[f'q{tier}_{mode}']
            assert torch.equal(mask, eligible.any(-1))
            torch.testing.assert_close(y, direct, atol=0, rtol=0)
            assert torch.equal(y[~mask], full[~mask])
            assert not torch.equal(y[mask], full[mask])
        assert not torch.equal(rows[f'q{tier}_high_all'][0][0], rows[f'q{tier}_high_base'][0][0])
    assert torch.equal(rows['q1_high_base'][0][1], rows['q1_high_all'][0][1])
    for actual, expected in zip((q, xyz, received, scales), original):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize('which', [0, 1])
def test_original_trials_and_grouping_match_normal_decode(mixed, which):
    model = mixed[which]
    geom, f, q = mixed[2:]
    data = [f, f[:1], f.flip(1)]
    layouts = [q, q[:1], q.flip(1)]
    seeds = [1042, 1043, 1044, 1045]
    state = torch.get_rng_state()
    with patch.object(model, 'encode', wraps=model.encode) as encode:
        labels, trials, batches = audit.reconstruct(model, geom, data, layouts, 10., seeds, 3)
        assert encode.call_count == 1 and batches == [3]
    separate, original, sizes = audit.reconstruct(model, geom, data, layouts, 10., seeds, 1)
    assert sizes == [1, 1, 1] and torch.equal(separate, labels)
    assert torch.equal(state, torch.get_rng_state())
    cached = [masked_batch(model, batch, layout) for batch, layout in zip(data, layouts)]
    for seed, actual, expected in zip(seeds, trials, original, strict=True):
        for key in expected:
            torch.testing.assert_close(torch.cat(actual[key], 1), torch.cat(expected[key], 1))
        normal, _ = decode_cached(model, SimpleNamespace(geometry=geom), cached, layouts, 10., seed)
        torch.testing.assert_close(torch.cat(actual['full'], 1)[-1], normal)


def test_every_recipient_and_only_recipients_are_rendered(mixed, monkeypatch):
    _, model, geom, f, q = mixed
    source = to_raw(f.flatten(0, 1), geom, model)
    target = source[q.flatten() > 0]
    scene = SimpleNamespace(geometry=geom, test_cameras=cameras('fixture'), reference=Reference(source),
                            degree=3, white_background=False)
    labels, (buffers,), _ = audit.reconstruct(model, geom, [f], [q], 10., [1042], 1)
    raw = {key: torch.cat(parts, 1) for key, parts in buffers.items()}
    assert not torch.equal(raw['full'][0], raw['full'][1])
    rendered = []

    def observe(rows, *args):
        rendered.append(rows.clone())
        return synthetic_render(rows, *args)

    monkeypatch.setattr(audit, 'render', observe)
    metrics = audit.score_trial(scene, target, labels, buffers, 'cpu', 2)
    expected = []
    for stage in range(2):
        normal = raw['full'][stage]
        for key, rows in raw.items():
            patched = normal.clone()
            if key != 'full':
                tier, mode = key.split('_', 1)
                mask = labels == int(tier[1])
                patched[mask] = rows[stage]
                if stage == 0:
                    for label, pred in (('full', normal[mask]), (mode, rows[stage])):
                        mse = assess_attributes(pred, target[mask], scene.test_cameras, 'cpu')['mse']
                        assert metrics['attribute_mse_before_coverage'][tier][label] == pytest.approx(mse)
            expected.append(patched)
    for actual, reference in zip(rendered, expected*len(scene.test_cameras), strict=True):
        assert torch.equal(actual, reference)
    quality = metrics['quality']
    for k in audit.PSNR:
        assert metrics['gains']['coverage'][k+'_gain_db'] == pytest.approx(
            quality['after_coverage']['full'][k] - quality['before_coverage']['full'][k])
        for stage, scores in quality.items():
            key = 'q1_high_all'
            assert metrics['gains'][key][stage][k+'_gain_db'] == scores['full'][k] - scores[key][k]
    mean = audit.mean_metrics([metrics, metrics])
    assert mean['gains'] == metrics['gains']
    assert 'per_view_source_photo' not in mean['quality']['after_coverage']['full']


def test_archived_test_and_trial_summary(mixed, tmp_path, monkeypatch):
    base, model, geom, f, q = mixed
    raw = to_raw(f.flatten(0, 1), geom, base)
    scene = SimpleNamespace(geometry=geom, name='fixture', test_cameras=cameras('fixture'), raw=raw,
                            groups=[f], group_ids=[torch.arange(q.numel()).view_as(q)],
                            reference=Reference(raw), degree=3, white_background=False)
    settings = SimpleNamespace(snr=10., seed=42, trials=4)
    cache = dict(batches=[f])
    host = SimpleNamespace(headroom=lambda *args, **kwargs: None)
    source = dict(semantic_slot={'state_sha256': audit.state_digest(base.semantic.state_dict())},
                  scene_records={scene.name: {}})
    rt = SimpleNamespace(device=torch.device('cpu'), model=base, settings=settings, hash='fixture_sha',
                         source=source, host=host, scenes={scene.name: scene}, caches={scene.name: cache},
                         out=tmp_path/'audit', load=lambda name: (scene, cache))
    run = tmp_path/'paired'
    (run/'checkpoints').mkdir(parents=True)
    plan = dict(**source, channel=model.layer_config.to_dict(), version=audit.VERSION,
                source_sha256=rt.hash, total_updates=1800, settings=vars(settings), reference_noise_sha256={})
    torch.save(dict(plan=plan, family=audit.VERSION, progress=dict(step=1800), state=model.state_dict()),
               run/'checkpoints/step_001800.pt')
    identity = model.identity()
    audit.json_write(run/'complete.json', dict(codec_id=identity, version=audit.VERSION, step=1800))
    monkeypatch.setattr(reference, 'render', synthetic_render)
    monkeypatch.setattr(audit, 'render', synthetic_render)
    cached = [masked_batch(model, f, q)]
    rows = []
    for trial in range(4):
        decoded, _ = decode_cached(model, scene, cached, [q], 10., 1042+trial)
        quality = reference.score(decoded, scene.test_cameras, scene, 'cpu')
        rows.append(dict(trial=trial, seed=1042+trial, path='awgn', layer='mixed', **quality))
    views = [c.image_name for c in scene.test_cameras]
    audit.json_write(run/'evaluation/test/fixture/summary.json',
                     dict(scope='test', views=views, rows=rows, codec_id=identity))
    with pytest.raises(ValueError):
        audit.archive(run, scene.name, identity, views, [1042, 1043])
    monkeypatch.setattr(audit, 'SCENES', (scene.name,))
    monkeypatch.setattr(audit, 'verify_noise', lambda device: {})
    monkeypatch.setattr(audit, 'scene_layout', lambda *args: [q])
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'cpu')
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (16*2**30, 16*2**30))
    for func in ('synchronize', 'reset_peak_memory_stats', 'max_memory_allocated', 'memory_reserved'):
        monkeypatch.setattr(torch.cuda, func, lambda: 0)
    audit.run_experiment(rt, run)
    scene_row = audit.read(rt.out/'summary.json')['scenes'][scene.name]
    assert scene_row == audit.read(rt.out/scene.name/'summary.json')
    assert scene_row['attribute_complex_symbols'] == int(torch.tensor(THREE_RATES)[q].sum())
    for label, record in scene_row['models'].items():
        assert record['recipients'] == {'q1': 4, 'q2': 2}
        assert ('coverage' in record['mean']['gains']) == (label == 'conditional_1800')
        assert [r['seed'] for r in record['trials']] == list(range(1042, 1046))
        if label == 'conditional_1800':
            for trial in record['trials']:
                assert trial['normal_minus_archive_db'] == dict.fromkeys(audit.PSNR, 0.)
