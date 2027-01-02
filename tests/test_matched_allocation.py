import csv
from types import SimpleNamespace

import pytest

from comparison_baselines import raw_digital as digital
from gaussian_jscc import raw_allocation_evaluation as evaluation


def paired_inputs(root):
    source = digital.source_dir(root, 'truck')
    for subdir in ('images', 'sparse'):
        (source / subdir).mkdir(parents=True)
    original = root / 'data/pretrained_3dgs/truck/point_cloud/iteration_30000/point_cloud.ply'
    original.parent.mkdir(parents=True)
    pruned = root / 'pruned.ply'
    for path, count in ((original, 100), (pruned, 30)):
        path.write_bytes(f'ply\nelement vertex {count}\nend_header\n'.encode())
    args = SimpleNamespace(root=root, matched_root=root, matched_run=root/'allocator',
                           matched_method='mesongs', camera_plan=root/'cameras.json',
                           train_scene=root/'train.json')
    entry = dict(name='truck', ply=pruned.name, source=str(source.relative_to(root)))
    cameras = dict(test_view_names=['v0', 'v1'], resolution=2, images='images', white_background=False)
    digital._json(args.camera_plan, dict(scene_records=dict(truck=cameras)))
    digital._json(args.train_scene, {})
    digital._json(args.matched_run/'plan.json', dict(train=['truck'], entries=dict(truck=entry),
                                                    ply=dict(truck=digital.sha256_file(pruned))))
    digital._json(args.matched_run/'test/truck/q2/0.json',
                  dict(received=dict(views=[dict(name='v0'), dict(name='v1')])))
    return args, original, pruned


def test_paired_protocol_checks_source_and_camera_order(tmp_path):
    args, original, pruned = paired_inputs(tmp_path)
    plan = digital.matched_plan(args, digital.FIXED)
    assert plan['methods'] == ['mesongs_c1', 'mesongs_c3']
    record = plan['scenes']['truck']
    assert record['original_ply_sha256'] == digital.sha256_file(original)
    assert record['ply'] == str(pruned) and record['original_gaussians'] == 100
    args.matched_method = 'fcgs'
    assert len(digital.matched_plan(args, digital.FIXED)['methods']) == 5
    pruned.write_bytes(pruned.read_bytes() + b'x')
    with pytest.raises(ValueError, match='剪枝点云'):
        digital.matched_plan(args, digital.FIXED)
    digital._json(args.matched_run/'test/truck/q2/0.json',
                  dict(received=dict(views=[dict(name='v1'), dict(name='v0')])))
    with pytest.raises(ValueError, match='测试相机'):
        digital.matched_plan(args, digital.FIXED)


def test_accounting_uses_original_count_on_failed_delivery(tmp_path):
    args, _, _ = paired_inputs(tmp_path)
    plan = digital.matched_plan(args, digital.FIXED)
    digital._json(tmp_path/'plan.json', plan)
    sender = dict(source_gaussians=30, point_count=26, source_bytes=509, payload_sha256='abc',
                  evaluation_key=dict(original_gaussians=plan['scenes']['truck']['original_gaussians']))
    cost = digital.file_channel_cost(sender['source_bytes'], digital.LINK)['total_channel_uses']
    row = dict(method='mesongs_c1', snr_db=10, status='failed', metrics=None, total_channel_uses=cost)
    status = digital.export(tmp_path, {('truck', 'mesongs_c1'): (sender, [row])})
    assert status['successes'] == 0 and status['planned_trials'] == 2*len(digital.FIXED)*len(digital.SEEDS)
    with (tmp_path/'comparison.csv').open() as stream:
        result, = csv.DictReader(stream)
    assert int(result['total_channel_uses']) == cost
    assert float(result['cbr']) == cost/(59*100)


def test_10db_first_then_fill_remaining_trials_without_retransmitting(tmp_path, monkeypatch):
    from dataclasses import asdict

    args = SimpleNamespace(out=tmp_path)
    links = {snr: digital.FIXED[snr] for snr in (5, 10)}
    scene = dict(source_sha256='pruned', original_gaussians=100, original_ply_sha256='raw',
                 camera_names=['v0', 'v1'])
    sender = dict(source_gaussians=30, point_count=26, source_bytes=509, payload_sha256='abc')
    calls = []

    def deliver(folder, snr, seed, config, **kwargs):
        calls.append((snr, seed))
        return dict(source_sha256='abc', snr_db=snr, seed=seed, config=asdict(config),
                    noise_batch_size=32, noiseless=False, status='success', failure_reasons=[],
                    received_sha256='abc', received_header_sha256='abc', received_bytes=509,
                    bit_errors=0, coded_bit_errors=8, crc_error_blocks=0, error_blocks=0,
                    ber=0., block_error_rate=0., elapsed_seconds=1., peak_mib=2.,
                    codewords_per_second=2., **digital.file_channel_cost(509, config))

    monkeypatch.setattr(digital, 'deliver', deliver)
    monkeypatch.setattr(digital, 'payload_for', lambda *args: sender)
    monkeypatch.setattr(digital, 'quality_for', lambda *args: dict(photo_psnr=25., source_psnr=31.))
    for first_snr in (10, None):
        digital.run_method(args, {}, scene, 'truck', 'mesongs_c1', links, first_snr=first_snr)
    assert calls == [(snr, seed) for snr in (10, 5) for seed in digital.SEEDS]
    with (tmp_path/'comparison.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and all(r['original_gaussians'] == '100' for r in rows)


def test_raw_caps_use_actual_integer_cost_and_check_tier_ledger():
    archived = {f'b{p}': dict(second=dict(uses=p*17+1)) for p in (60, 80, 100)}
    settings = list(evaluation.budgets(archived, 4007))
    assert settings[0] == ('matched_80', 1361, 100*1361/4007)
    assert settings[-1] == ('q2', 4007, None)
    assert [s[1] for s in settings[3:8]] == [4007*p//100 for p in (60, 70, 80, 90, 100)]
    row = dict(tiers=[70, 10, 10, 10], geometry=520, gain=40, attributes=800, uses=1360, cap=1361)
    packed = evaluation.pack(row, 100, settings[0][2])
    assert packed['kept'] == 30 and packed['below_training_range']
    assert packed['cbr_accounted'] == 1360/(59*100)
    for update in (dict(tiers=[0, 10, 10, 10]), dict(cap=1359), dict(gain=0)):
        with pytest.raises(ValueError):
            evaluation.pack(dict(row, **update), 100, 60)
