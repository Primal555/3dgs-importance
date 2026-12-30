from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gaussian_jscc import phase_rotation_audit as audit
from gaussian_jscc.prefix_feedback import schedule


def test_window_schedule_and_routing_hash():
    visits = schedule()[:1800]
    ids = [[0] for _ in visits]
    scenes = {name: SimpleNamespace(name=name, cameras=[SimpleNamespace(image_name=i) for i in ('a', 'b')])
              for name in audit.SCENES[:3]}
    cfg = SimpleNamespace(seed=42)
    rows, digest = audit.audit_schedule(visits, ids, scenes, cfg)
    assert len(rows) == 300 and rows[0]['step'] == 1501 and rows[-1]['step'] == 1800
    assert rows[-1]['visit']['finite'] and rows[-1]['scene'] == 'bonsai'
    assert rows[0]['noise_seed'] == 42+1000003*1501
    ids[1513] = [1]
    assert audit.audit_schedule(visits, ids, scenes, cfg)[1] != digest
    visits[-2] = replace(visits[-2], finite=False)
    with pytest.raises(ValueError):
        audit.audit_schedule(visits, ids, scenes, cfg)


def test_window_summary_accounts_for_other_updates_and_partial_runs():
    series = {}
    for step in audit.NODES:
        series[step] = dict(metric=step/100.)
        row = audit.summarize(series)['metric']
        assert row['net'] == pytest.approx((step-1500)/100.)
    for name in audit.TRANSITIONS:
        assert row['deltas'][name] == pytest.approx([.03]*5)
    assert row['deltas']['between_windows_60_steps'] == pytest.approx([.6]*4)
    assert row['net'] == pytest.approx(3.)


def test_camera_trial_and_checkpoint_matching():
    doc = dict(scope='validation', views=['v'], codec_id='initial', rows=[
        dict(layer=tier, path=path, seed=1042+i, trial=i, source_psnr=31.+i, photo_psnr=27.,
             per_view_source_photo=[[31.+i, 27.]])
        for tier in (2, 3) for path in ('finite_noiseless', 'awgn')
        for i in range(4 if path == 'awgn' else 1)])
    ref = deepcopy(doc)
    ref['rows'].append(dict(layer='mixed'))
    assert audit.validation_means(doc, ref, 1500)['q2_awgn_source_psnr'] == 32.5
    doc['rows'].reverse()
    doc['rows'][0]['per_view_source_photo'][0][1] += .2
    with pytest.raises(ValueError):
        audit.validation_means(doc, ref, 1500)
    doc['codec_id'] = 'updated'
    audit.validation_means(doc, ref, 1800)
    doc['rows'][0]['seed'] += 10
    with pytest.raises(ValueError):
        audit.validation_means(doc, ref, 1800)


def test_monitor_validates_before_publication_and_keeps_drift_separate(tmp_path, monkeypatch):
    from gaussian_jscc import phase_prefix_validation as phase
    result = dict(scope='validation', views=['v'], codec_id='initial', rows=[
        dict(layer=tier, path=path, seed=1042+i, trial=i, source_psnr=31., photo_psnr=27.,
             per_view_source_photo=[[31., 27.]])
        for tier in (2, 3) for path in ('finite_noiseless', 'awgn')
        for i in range(4 if path == 'awgn' else 1)])
    original = deepcopy(result)
    model = SimpleNamespace(zero_grad=lambda **kw: None, eval=lambda: None,
                            identity=lambda: result['codec_id'])
    rt = SimpleNamespace(model=model, out=tmp_path, scenes={},
                         host=SimpleNamespace(headroom=lambda *args: None))
    monkeypatch.setattr(phase, 'evaluate_phase', lambda *args: result)
    monkeypatch.setattr(audit, 'retry_smaller', lambda rt, sizes, keys, fn: fn())
    monkeypatch.setattr(audit, 'archive', lambda *args: original)
    result['rows'][0]['per_view_source_photo'][0][0] += .2
    with pytest.raises(ValueError):
        audit.monitor(rt, None, 1500, dict(phase=3))
    assert not list(tmp_path.rglob('summary.json'))
    result = deepcopy(original)
    for step in audit.NODES:
        result['codec_id'] = 'initial' if step == 1500 else str(step)
        for r in result['rows']:
            r['source_psnr'] = 31.+(step-1500)/1000.
        audit.monitor(rt, None, step, dict(phase=3))
    report = audit.read(tmp_path/'summary.json')
    key = 'q2_awgn_source_psnr'
    assert report['three_scene_mean'][key]['net'] == pytest.approx(.3)
    assert report['replay_minus_archived_1800']['truck'][key] == pytest.approx(.3)
