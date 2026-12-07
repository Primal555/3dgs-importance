"""Sequential semantic adaptation, frozen channel prefixes and paired photo endpoints."""
import json
import shutil
import sys
from argparse import Namespace
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from comparison_baselines.digital_link import file_channel_cost
from gaussian_jscc import progressive_attribute_joint as joint
from gaussian_jscc.progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, THREE_RATES
from gaussian_jscc.progressive_attribute_supervision import assess_attributes, summarize_attribute_recovery
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_semantic_attribute_controls import build_fixture, cameras, model_data, synthetic_render


def copy_sides(sender, receiver, reports, config, snr, seed, runner):
    receiver.mkdir()
    uses = 0
    for file in ('metadata.bin', 'xyz.bin', 'scales.bin'):
        shutil.copyfile(sender/file, receiver/file)
        uses += file_channel_cost((sender/file).stat().st_size, config)['total_channel_uses']
    return dict(status='success', streams={}, side_channel_uses=uses)


@pytest.fixture
def joint_source(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(101)
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render), \
         patch('gaussian_jscc.rendering.load_cameras', side_effect=cameras), \
         patch('gaussian_jscc.progressive_attribute_evaluation.transmit_sides', side_effect=copy_sides):
        run, held = build_fixture(tmp_path)
        inputs = json.loads((run/'training.json').read_text())
        scenes = inputs['selected_scenes']+json.loads(held.read_text())['scenes']
        semantic, *_ = model_data(PRIVATE_ONLY)
        model = LayeredAttributeCodec(semantic, LayerConfig(rates=THREE_RATES, hidden=16, neighbor_hidden=8))
        settings = dict(snr=10., seed=42, trials=1, lpips=False, digital_device='cpu', cpu_threads=1,
                        views_per_step=2, digital_python=sys.executable)
        plan = dict(semantic_slot=dict(arm=PRIVATE_ONLY, config=semantic.cfg.to_dict()),
                    selected_scenes=scenes, scene_records=inputs['scene_records'], total_updates=12,
                    channel=model.layer_config.to_dict(), settings=settings, cost_protocol='digital_side_file_v1')
        identity = model.identity()
        (run/'checkpoints').mkdir()
        scales = dict.fromkeys(('shape', 'opacity', 'dc', 'sh', 'direction_rgb'), 1.)
        torch.save(dict(family=joint.THREE_FAMILY, plan=plan, state=model.state_dict(),
                        progress=dict(step=12), loss_scales=scales),
                   run/'checkpoints/final.pt')
        joint.json_write(run/'complete.json', dict(step=12, status='complete', rates=list(THREE_RATES), codec_id=identity))
        for spec in scenes:
            record = plan['scene_records'][spec['name']]
            scene = joint.make_scene(spec, *joint.read_ply(spec['ply']), model, Namespace(**inputs['settings']),
                                     run, old=record)
            cached = joint.cache_scene(model, scene)['batches']
            evaluation = Namespace(**settings, grouped_attribute_supervision=False)
            out = run/'evaluation/final'/scene.name
            original_rows = joint.assess(model, scene, cached, evaluation, out, scope='test',
                                         layers=joint.LAYOUTS, actual=True)
            if scene.name == 'truck':
                with patch('gaussian_jscc.progressive_attribute_evaluation.transmit_sides',
                           side_effect=AssertionError('a completed delivery was repeated')):
                    updated = joint.assess(model, scene, cached, evaluation, out, scope='test',
                                           layers=joint.LAYOUTS, actual=True, detailed_attributes=True)
                for before, after in zip(original_rows, updated):
                    assert 'details' in after.pop('attribute_errors')
                    assert after == before

        yield run, model


def test_clean_photo_supervision_reaches_only_semantic_decoder(tmp_path, joint_source):
    run, model = joint_source
    plan = torch.load(run/'checkpoints/final.pt', weights_only=True)['plan']
    spec = plan['selected_scenes'][0]
    inputs = json.loads((run/'training.json').read_text())
    scene = joint.make_scene(spec, *joint.read_ply(spec['ply']), model, Namespace(**inputs['settings']),
                             tmp_path, old=plan['scene_records'][spec['name']])
    joint.set_rotation_layout(model, 1)
    gradients = []
    losses = []
    for enabled in (False, True):
        torch.manual_seed(42)
        model.zero_grad(set_to_none=True)
        loss, terms = joint.update(model, scene, 1, 1, scene.cameras[:2], Namespace(**plan['settings']),
                                   clean_photo=enabled)
        losses.append(loss)
        gradients.append({k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None})
    assert losses[1] - losses[0] == pytest.approx(terms['clean_photo_mse'], abs=1e-6)
    assert gradients[0].keys() == gradients[1].keys()
    changed = {k for k in gradients[0] if not torch.equal(gradients[0][k], gradients[1][k])}
    assert changed and all(k.startswith('semantic.semantic_decoder.') for k in changed)


def test_snr_check_pairs_conditions_and_reuses_archived_endpoint(tmp_path, joint_source):
    from gaussian_jscc.progressive_attribute_snr_check import main
    run, _ = joint_source
    out = tmp_path/'snr'
    main(run, out, 'cpu')
    scene = out/'truck'
    report = json.loads((scene/'matrix.json').read_text())
    assert set(report['conditions']) == {'10_at_10', '10_at_5', '5_at_5', '10_at_15', '15_at_15'}
    assert not (scene/'10_at_10').exists()
    def trial(label):
        return json.loads((scene/label/'1/awgn/0/result.json').read_text())
    fixed, matched = trial('10_at_5'), trial('5_at_5')
    assert fixed['seed'] == matched['seed'] and fixed['snr_db'] == matched['snr_db'] == 5
    assert (fixed['condition_snr_db'], matched['condition_snr_db']) == (10, 5)
    assert 'actual_delivery' not in fixed and matched['actual_delivery']['status'] == 'success'


def test_frozen_cache_matches_repeated_training_with_clean_branch(tmp_path, joint_source):
    run, base = joint_source
    inputs = json.loads((run/'training.json').read_text())
    plan = torch.load(run/'checkpoints/final.pt', weights_only=True)['plan']
    spec = plan['selected_scenes'][0]
    scene = joint.make_scene(spec, *joint.read_ply(spec['ply']), base, Namespace(**inputs['settings']),
                             tmp_path, old=plan['scene_records'][spec['name']])
    teacher = deepcopy(base.semantic).eval().requires_grad_(False)
    with torch.no_grad():
        next(teacher.semantic_decoder.parameters()).add_(.05)
    settings = Namespace(**plan['settings'])
    supervision = dict(scales=dict.fromkeys(('shape', 'opacity', 'dc', 'sh', 'direction_rgb'), 1.),
                       attribute_weight=.02, semantic_anchor_weight=.02)
    weights = dict(latent_weight=1., ssim_weight=1/3)
    reference = []
    for cached in (False, True):
        model = deepcopy(base)
        joint.set_rotation_layout(model, 'mixed')
        adam = torch.optim.Adam(model.parameters(), lr=1e-4)
        batches = joint.cache_frozen_inputs(model, scene, teacher) if cached else None
        torch.manual_seed(456)
        with patch.object(model.semantic, 'encode', wraps=model.semantic.encode) as encode, \
             patch.object(teacher, 'decode', wraps=teacher.decode) as decode:
            for i, (tier, path) in enumerate(((1, 'awgn'), ('mixed', 'finite_noiseless'), (2, 'awgn'))):
                joint.set_rotation_layout(model, tier)
                adam.zero_grad(set_to_none=True)
                loss, metrics = joint.update(model, scene, tier, i+1, scene.cameras[:2], settings, path=path,
                    teacher=teacher, supervision=supervision, render_weights=weights, response_weight=.1,
                    response_seed=99+i, clean_photo=True, frozen_inputs=batches)
                grads = {k: v.grad.clone() for k, v in model.named_parameters() if v.grad is not None}
                adam.step()
                record = (loss, metrics['clean_photo_mse'], metrics['local_response_loss'],
                          joint.state_digest(grads), joint.state_digest(model.state_dict()), torch.get_rng_state())
                if cached:
                    assert record[:-1] == reference[i][:-1]
                    assert torch.equal(record[-1], reference[i][-1])
                else:
                    reference.append(record)
            assert (encode.call_count == decode.call_count == 0) == cached
        if cached:
            fresh = joint.validation_batches(model, scene)
            with patch.object(model.semantic, 'encode', side_effect=AssertionError('unexpected validation encode')):
                reused = joint.validation_batches(model, scene, batches)
            torch.testing.assert_close(reused, fresh, atol=0, rtol=0)
            model.semantic.semantic_encoder.requires_grad_(True)
            with pytest.raises(ValueError, match='frozen encoder'):
                joint.validation_batches(model, scene, batches)


def test_crossed_snr_schedule():
    from collections import Counter
    from gaussian_jscc.progressive_multisnr_training import scene_schedule, TRAIN_SNR
    truck = scene_schedule('truck', 42)
    assert truck != scene_schedule('playroom', 42) and truck == scene_schedule('truck', 42)
    layouts = list(joint.LAYOUTS)
    finite = [entry for entry in truck if entry[2] == 'finite_noiseless']
    assert finite == [(q, 10, 'finite_noiseless') for q in layouts]*15
    assert truck[5::6] == finite
    awgn = [entry[:2] for entry in truck if entry[2] == 'awgn']
    grid = Counter((q, snr) for q in layouts for snr in TRAIN_SNR)
    for start in range(0, 300, 12):
        assert Counter(awgn[start:start+12]) == grid
    assert len(awgn) == 300 and len(truck) == 360


def test_sequential_multisnr_schedule():
    from gaussian_jscc import progressive_multisnr_stages as stages
    for scene in ('truck', 'playroom'):
        schedule = stages.staged_schedule(scene, 42)
        assert schedule == stages.staged_schedule(scene, 42)
        assert len(schedule) == 4000
        for index, layout in enumerate(joint.LAYOUTS):
            expected = {(layout, snr, path) for snr, path in stages.CONDITIONS}
            for start in range(index*1000, (index+1)*1000, 4):
                assert set(schedule[start:start+4]) == expected
            assert stages.stage_layers(index*2000) == joint.LAYOUTS
            for offset in (500, 1000, 1500):
                assert stages.stage_layers(index*2000+offset) == (layout,)
        assert stages.stage_layers(8000) == joint.LAYOUTS


def test_sequential_multisnr_updates_and_final(tmp_path, response_source, monkeypatch):
    from gaussian_jscc import progressive_multisnr_training as multi
    from gaussian_jscc import progressive_multisnr_stages as stages
    run, _ = response_source
    base, out = tmp_path/'photo', tmp_path/'staged'
    joint.main(joint.parser().parse_args(['--run', str(run), '--out', str(base), '--alternate-tiers',
               '--steps-per-scene', '8', '--finite-noiseless-every', '1', '--clean-photo-supervision', '--device', 'cpu']))
    monkeypatch.setattr(stages, 'ROUNDS_PER_LAYOUT', 1)
    monkeypatch.setattr(stages, 'GLOBAL_STEPS_PER_LAYOUT', 8)
    monkeypatch.setattr(stages, 'MONITOR_INTERVAL', 8)
    multi.main(base, None, out, 'cpu', staged=True, source_stage='q3_pass_1')
    previous = torch.load(base/'checkpoints/q3_pass_1_end.pt', weights_only=True)['state']
    for layout in joint.LAYOUTS:
        state = torch.load(out/f'checkpoints/layout_{layout}_end.pt', weights_only=True)['state']
        prefixes = ('neighbor.',) if layout == 'mixed' else (f'encoders.{layout-1}.', f'decoders.{layout-1}.')
        assert state['neighbor_enabled'].item() == (layout == 'mixed')
        changed = [k for k in state if k != 'neighbor_enabled' and not torch.equal(previous[k], state[k])]
        assert changed and all(k.startswith(prefixes) for k in changed)
        previous = state
    assert multi.read(out/'complete.json')['step'] == 32
    for folder in ('validation/0/truck', 'validation/32/playroom', 'evaluation/final/drjohnson'):
        d = multi.read(out/folder/'matrix.json')
        assert set(d['photo_gain_5']) == {'1', '2', '3', 'mixed'}
        assert len(d['10_at_10']) == 8
        assert len(d['10_at_15']) == 4
    for step in (8, 16, 24, 32):
        rows = multi.read(out/f'validation/{step}/truck/10_at_10/summary.json')['rows']
        for row in rows:
            layer = row['layer']
            if layer != 'mixed' and layer*8 < step:
                assert row['quality_source']['step'] == layer*8
            else:
                assert 'quality_source' not in row
    # Force a fresh validation of all four layouts using the very same final weights and views.
    model, _, _, _ = multi.load_endpoint(base)
    model.load_state_dict(previous)
    plan = multi.read(out/'plan.json')
    scene = multi.endpoint_scene(plan['selected_scenes'][0], plan, model, out)
    fresh = tmp_path/'fresh'
    settings = Namespace(**plan['evaluation'])
    stages.stage_evaluation(model, scene, settings, fresh, joint.LAYOUTS)
    last = out/'validation/32'/scene.name
    assert multi.read(fresh/'matrix.json') == multi.read(last/'matrix.json')
    for summary in fresh.glob('*/summary.json'):
        for measured, optimized in zip(multi.read(summary)['rows'], multi.read(last/summary.parent.name/'summary.json')['rows']):
            optimized.pop('quality_source', None)
            assert measured == optimized
    final = multi.read(out/'evaluation/final/truck/5_at_5/summary.json')['rows']
    assert all('quality_source' not in r and r['actual_delivery']['status'] == 'success' for r in final)
    source = out/'validation/8'/scene.name
    proof = multi.read(source/'frozen_prefix.json')
    paths = ('finite_noiseless', 'awgn')
    assert stages.frozen_trials(source, '10_at_10', proof, 1, paths, scene, settings, 10)
    settings.seed += 1
    assert stages.frozen_trials(source, '10_at_10', proof, 1, paths, scene, settings, 10) is None
    settings.seed -= 1
    signature = stages.prefix_signature(model, 1, scene, settings, 'same-plan')
    with torch.no_grad():
        next(model.encoders[0].parameters()).add_(1.)
    assert stages.prefix_signature(model, 1, scene, settings, 'same-plan') != signature


def test_crossed_snr_training_and_resume(tmp_path, response_source, monkeypatch):
    from gaussian_jscc import progressive_multisnr_training as multi
    from gaussian_jscc import progressive_attribute_snr_check as check
    run, _ = response_source
    alternating, baseline = tmp_path/'ao', tmp_path/'matrix'
    joint.main(joint.parser().parse_args(['--run', str(run), '--out', str(alternating), '--alternate-tiers',
               '--steps-per-scene', '8', '--finite-noiseless-every', '1', '--device', 'cpu']))
    check.main(alternating, baseline, 'cpu')
    monkeypatch.setattr(multi, 'ROUNDS', 1)
    monkeypatch.setattr(multi, 'MONITORS', (12,))
    monkeypatch.setattr(multi, 'TEST_SNR', (5, 7.5, 10))
    full, part = tmp_path/'multi', tmp_path/'part'
    multi.main(alternating, baseline, full, 'cpu')
    update = multi.update

    def interrupt(model, scene, layout, visit, *args, **kwargs):
        if visit == 15:
            raise InterruptedError
        prefixes = ('neighbor.',) if layout == 'mixed' else (f'encoders.{layout-1}.', f'decoders.{layout-1}.')
        assert all(p.requires_grad == name.startswith(prefixes) for name,p in model.named_parameters())
        return update(model, scene, layout, visit, *args, **kwargs)

    with patch.object(multi, 'update', side_effect=interrupt), pytest.raises(InterruptedError):
        multi.main(alternating, baseline, part, 'cpu')
    multi.main(alternating, baseline, part, 'cpu', resume=True)
    assert multi.read(full/'complete.json') == multi.read(part/'complete.json')
    assert multi.read(full/'complete.json')['step'] == 28
    for scene in ('truck','playroom','drjohnson'):
        matrix = multi.read(part/'evaluation/final'/scene/'matrix.json')
        assert matrix == multi.read(full/'evaluation/final'/scene/'matrix.json')
        assert all(v['vs_trained_fixed10_db'] == 0 for v in matrix['photo_gain_10'].values())
        assert len(matrix['photo_gain_7.5']) == 4
    assert not (part/'validation/12/drjohnson').exists()


def test_tier_semantic_adaptation_freezes_other_layers_and_resumes(tmp_path, joint_source):
    run, model = joint_source

    def args(name):
        return joint.parser().parse_args(['--run', str(run), '--out', str(tmp_path/name),
            '--steps-per-scene', '6', '--save-every', '2', '--validate-every', '1', '--device', 'cpu'])

    joint.main(args('full'))
    part = args('resumed')
    original = joint.update
    for stop in (3, 4):
        def interrupt(net, scene, tier, visit, views, config):
            if visit == stop:
                raise InterruptedError
            return original(net, scene, tier, visit, views, config)
        with patch.object(joint, 'update', side_effect=interrupt), pytest.raises(InterruptedError):
            joint.main(part)
        part.resume = True
    joint.main(part)

    checkpoints = [torch.load(tmp_path/name/'checkpoints/final.pt', weights_only=True)
                   for name in ('full', 'resumed')]
    a, b = checkpoints
    assert a['progress'] == b['progress'] and a['progress']['step'] == 12
    for name, value in a['state'].items():
        torch.testing.assert_close(b['state'][name], value, atol=0, rtol=0)
    output = part.out
    previous = model.state_dict()
    for tier in joint.TIERS:
        stage = torch.load(output/f'checkpoints/q{tier}_end.pt', weights_only=True)
        state = stage['state']
        changed = {k for k in state if not torch.equal(previous[k], state[k])}
        prefixes = ('semantic.semantic_encoder.', 'semantic.semantic_decoder.',
                    f'encoders.{tier-1}.', f'decoders.{tier-1}.')
        assert all(any(k.startswith(prefix) for k in changed) for prefix in prefixes)
        assert all(k.startswith(prefixes) for k in changed)
        assert stage['progress']['tier'] == tier
        assert stage['optimizer']['state'] and all(v['step'] == 4 for v in stage['optimizer']['state'].values())
        evaluated = json.loads((output/f'evaluation/q{tier}_end/truck/summary.json').read_text())
        assert {r['layer'] for r in evaluated['rows']} == set(joint.TIERS)
        attributes = json.loads((output/f'evaluation/q{tier}_end/truck/attribute_recovery.json').read_text())
        assert set(attributes['tiers']) == {'1', '2', '3'}
        assert attributes['awgn_basis'] == 'reliable side files'
        assert not (output/f'evaluation/q{tier}_end/drjohnson').exists()
        previous = state
    history = [json.loads(s) for s in (output/'metrics/loss.jsonl').read_text().splitlines()]
    for scene in ('truck', 'playroom'):
        assert [r['layout'] for r in history if r['scene'] == scene] == [1, 1, 2, 2, 3, 3]
    assert not (output/'evaluation/monitor_000002/drjohnson').exists()
    clean = [json.loads((output/'evaluation'/label/'truck/clean.json').read_text())
             for label in ('monitor_000002', 'q1_end')]
    assert clean[0]['photo_psnr'] != clean[1]['photo_psnr']
    comparison = json.loads((output/'photo_comparison.json').read_text())
    assert set(comparison) == {'truck', 'playroom', 'drjohnson'}
    attributes = json.loads((output/'evaluation/final/drjohnson/attribute_recovery.json').read_text())
    assert attributes['awgn_basis'] == 'successful actual deliveries'
    assert attributes['tiers']['3']['awgn_trials_used'] == 1
    assert comparison['truck']['clean']['gain_db'] != 0.
    row = comparison['drjohnson']['layouts']['3']
    assert row['paired_successes'] == 1 and row['awgn']['gain_db'] != 0.
    assert row['noise_penalty_db']['reduction_db'] == pytest.approx(
        row['awgn']['gain_db']-row['finite_noiseless']['gain_db'])


def test_rotating_adaptation_keeps_encoder_fixed_and_resumes_adam(tmp_path, joint_source):
    run, source = joint_source
    def args(name):
        return joint.parser().parse_args(['--run', str(run), '--out', str(tmp_path/name),
            '--rotate-tiers', '--steps-per-scene', '8', '--save-every', '1',
            '--validate-every', '4', '--device', 'cpu'])

    expected_tiers = {1: (1,), 2: (2,), 3: (3,), 'mixed': (1, 2, 3)}
    previous = source.state_dict()
    save = joint.save
    def check_step(path, model, optimizer, progress, plan, scales):
        nonlocal previous
        state = model.state_dict()
        step = progress['step']
        if path.stem == 'latest' and step:
            layout = joint.LAYOUTS[((step-1)//2) % 4]
            prefixes = ['semantic.semantic_decoder.']
            for tier in expected_tiers[layout]:
                prefixes.extend((f'encoders.{tier-1}.', f'decoders.{tier-1}.'))
            changed = [key for key in state if not torch.equal(state[key], previous[key])]
            assert all(key.startswith(tuple(prefixes)) for key in changed)
            assert all(any(key.startswith(prefix) for key in changed) for prefix in prefixes)
            assert all(not p.requires_grad for p in model.semantic.semantic_encoder.parameters())
            assert not model.semantic.semantic_encoder.training
        previous = {name: value.clone() for name, value in state.items()}
        save(path, model, optimizer, progress, plan, scales)

    full = args('rotating')
    with patch.object(joint, 'save', side_effect=check_step):
        joint.main(full)
    half = args('resumed_rotation')
    original = joint.update
    def interrupt(net, scene, tier, visit, views, config, **options):
        if tier == 'mixed' and visit == 8:
            raise InterruptedError
        return original(net, scene, tier, visit, views, config, **options)
    with patch.object(joint, 'update', side_effect=interrupt), pytest.raises(InterruptedError):
        joint.main(half)
    half.resume = True
    joint.main(half)

    a, b = [torch.load(x.out/'checkpoints/final.pt', weights_only=True) for x in (full, half)]
    assert a['progress'] == b['progress'] and a['progress']['step'] == 16
    torch.testing.assert_close(a['state'], b['state'], atol=0, rtol=0)
    torch.testing.assert_close(a['optimizer'], b['optimizer'], atol=0, rtol=0)
    optimized = [name for name, _ in source.named_parameters()
                 if name.startswith(('semantic.semantic_decoder.', 'encoders.', 'decoders.'))]
    for index, state in a['optimizer']['state'].items():
        name = optimized[index]
        assert state['step'] == (16 if name.startswith('semantic.') else 8)
    history = [json.loads(line) for line in (half.out/'metrics/loss.jsonl').read_text().splitlines()]
    for scene in ('truck', 'playroom'):
        assert [r['layout'] for r in history if r['scene'] == scene] == list(joint.LAYOUTS)*2
    final = json.loads((half.out/'photo_comparison.json').read_text())
    assert final['drjohnson']['layouts']['mixed']['paired_successes'] == 1
    initial = json.loads((half.out/'evaluation/monitor_000000/truck/summary.json').read_text())
    assert {row['layer'] for row in initial['rows']} == set(joint.LAYOUTS)


def test_finite_noiseless_rotation_adds_visits_and_resumes_with_original_teacher(tmp_path, joint_source):
    run, source = joint_source

    def args(name):
        return joint.parser().parse_args(['--run', str(run), '--out', str(tmp_path/name),
            '--rotate-tiers', '--steps-per-scene', '20', '--finite-noiseless-every', '5',
            '--attribute-weight', '0.02', '--semantic-anchor-weight', '0.02', '--save-every', '1',
            '--validate-every', '24', '--device', 'cpu'])

    full, resumed = args('finite'), args('finite_resumed')
    update = joint.update
    teacher_state = source.semantic.state_dict()

    def check_update(net, scene, layout, visit, cameras, config, **options):
        teacher = options['teacher']
        if options['path'] == 'finite_noiseless':
            assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
            torch.testing.assert_close(teacher.state_dict(), teacher_state, atol=0, rtol=0)
        else:
            assert teacher is None
        with patch.object(net, 'transmit', wraps=net.transmit) as transmit:
            result = update(net, scene, layout, visit, cameras, config, **options)
        assert transmit.call_args_list
        assert all(call.kwargs['noiseless'] == (teacher is not None) for call in transmit.call_args_list)
        return result

    with patch.object(joint, 'update', side_effect=check_update):
        joint.main(full)

    def interrupt(net, scene, layout, visit, cameras, config, **options):
        if options['teacher'] is not None and layout == 2:
            raise InterruptedError
        return check_update(net, scene, layout, visit, cameras, config, **options)

    with patch.object(joint, 'update', side_effect=interrupt), pytest.raises(InterruptedError):
        joint.main(resumed)
    resumed.resume = True
    with patch.object(joint, 'update', side_effect=check_update):
        joint.main(resumed)

    a, b = [torch.load(x.out/'checkpoints/final.pt', weights_only=True) for x in (full, resumed)]
    assert a['progress'] == b['progress'] and a['progress']['step'] == 48
    assert a['plan']['awgn_steps_per_scene'] == 20
    assert a['plan']['finite_noiseless_steps_per_scene'] == 4
    torch.testing.assert_close(a['state'], b['state'], atol=0, rtol=0)
    torch.testing.assert_close(a['optimizer'], b['optimizer'], atol=0, rtol=0)
    history = [json.loads(row) for row in (resumed.out/'metrics/loss.jsonl').read_text().splitlines()]
    for scene in ('truck', 'playroom'):
        rows = [r for r in history if r['scene'] == scene]
        expected = [('awgn', layout) for layout in list(joint.LAYOUTS)*5]
        for index, layout in reversed(list(enumerate(joint.LAYOUTS, 1))):
            expected.insert(index*5, ('finite_noiseless', layout))
        assert [(r['path'], r['layout']) for r in rows] == expected
        assert a['progress']['cycles'][scene]['updates'] == 20
        assert a['progress']['cycles'][f'{scene}:finite_noiseless']['updates'] == 4
    for row in history:
        expected = row['latent_loss'] + 0.02*row['attributes_loss']
        if row['path'] == 'finite_noiseless':
            assert row['semantic_anchor_loss'] > 0
            expected += 0.02*row['semantic_anchor_loss']
        else:
            assert 'semantic_anchor_loss' not in row
        assert row['aux_loss'] == pytest.approx(expected, abs=1e-7)


@pytest.fixture
def response_source(tmp_path, joint_source):
    run, model = joint_source
    source_path = run/'checkpoints/final.pt'
    saved = torch.load(source_path, weights_only=True)
    semantic = model.semantic
    slot_path = tmp_path/'semantic.pt'
    torch.save(dict(family='semantic_attribute_controls_v1', arm=semantic.arm, config=semantic.cfg.to_dict(),
                    model=semantic.state_dict(), progress=dict(step=1),
                    plan=dict(settings=dict(bootstrap_steps=1, render_steps=0))), slot_path)
    teacher_hash = joint.state_digest(semantic.state_dict())
    saved['plan']['semantic_slot'].update(checkpoint=str(slot_path), state_sha256=teacher_hash)
    saved['plan']['settings'].update(attribute_weight=.02, latent_weight=1., ssim_weight=1/3)
    saved['plan']['local_response'] = dict(weight=.1, target='original clean decode',
                                          directions='4 camera + 4 sphere', reduction='response MSE')
    torch.save(saved, source_path)
    return run, teacher_hash


def test_local_response_continues_with_original_teacher_through_rotation_and_refinement(tmp_path, response_source):
    run, teacher_hash = response_source
    update = joint.update

    def check_update(*args, **options):
        assert joint.state_digest(options['teacher'].state_dict()) == teacher_hash
        assert not any(p.requires_grad for p in options['teacher'].parameters())
        return update(*args, **options)

    for mode, extra in [('rotate', ['--finite-noiseless-every', '1', '--semantic-anchor-weight', '.02']),
                        ('refine', [])]:
        out = tmp_path/mode
        args = joint.parser().parse_args(['--run', str(run), '--out', str(out), '--'+mode+'-tiers',
                                          '--steps-per-scene', '4', '--device', 'cpu', *extra])
        with patch.object(joint, 'update', side_effect=check_update):
            joint.main(args)
        plan = json.loads((out/'plan.json').read_text())
        assert plan['local_response']['teacher_state_sha256'] == teacher_hash
        assert plan['render_weights'] == dict(attribute_weight=.02, latent_weight=1., ssim_weight=1/3)
        rows = [json.loads(line) for line in (out/'metrics/loss.jsonl').read_text().splitlines()]
        for row in rows:
            assert row['local_response_loss'] > 0
            assert row['aux_loss'] == pytest.approx(row['latent_loss'] + .02*row['attributes_loss']
                + .1*row['local_response_loss'] + .02*row.get('semantic_anchor_loss', 0.), abs=1e-6)
            assert row['render_loss'] == pytest.approx(row['image_mse'] + row['image_ssim_loss']/3, abs=1e-6)
        run = out


def test_alternation_resumes_second_joint_pass_with_separate_optimizers_and_samples(tmp_path, response_source):
    run, _ = response_source
    def args(name):
        return joint.parser().parse_args(['--run', str(run), '--out', str(tmp_path/name), '--alternate-tiers',
            '--finite-noiseless-every', '1', '--steps-per-scene', '8', '--save-every', '1', '--device', 'cpu'])
    full, part = args('alternating'), args('resumed_alternating')
    joint.main(full)
    original = joint.update
    def stop(*a, **kw):
        if kw.get('path') == 'finite_noiseless' and kw['response_seed'] == 42+900001*20:
            raise InterruptedError
        return original(*a, **kw)
    with patch.object(joint, 'update', side_effect=stop), pytest.raises(InterruptedError):
        joint.main(part)
    part.resume = True
    joint.main(part)

    def load(root, name):
        return torch.load(root/'checkpoints'/f'{name}.pt', weights_only=True)
    a, b = [load(x.out, 'final') for x in (full, part)]
    torch.testing.assert_close(a['state'], b['state'], atol=0, rtol=0)
    torch.testing.assert_close(a['optimizer'], b['optimizer'], atol=0, rtol=0)
    assert a['progress']['cycles'] == b['progress']['cycles']
    assert a['progress']['step'] == 48
    for name, adam_steps in [('joint_2', {16, 32}), ('q1_pass_2', {4}), ('q2_pass_2', {4}),
                             ('q3_pass_2', {4}), ('mixed', {4})]:
        ckpt = load(part.out, name+'_end')
        assert {int(s['step']) for s in ckpt['optimizer']['state'].values()} == adam_steps
    previous = load(run, 'final')['state']
    for phase in a['plan']['alternating_schedule']:
        ckpt = load(part.out, phase['name']+'_end')
        changed = {k for k, v in ckpt['state'].items() if not torch.equal(previous[k], v)}
        lane = phase['lane']
        if lane == 'joint':
            prefixes = ('semantic.semantic_decoder.', 'encoders.', 'decoders.')
        elif lane == 'mixed':
            prefixes = ('neighbor.', 'neighbor_enabled')
        else:
            i = int(lane[1:])-1
            prefixes = (f'encoders.{i}.', f'decoders.{i}.')
        assert changed and all(k.startswith(prefixes) for k in changed)
        previous = ckpt['state']
    clean = lambda tag: json.loads((part.out/'evaluation'/tag/'truck/clean.json').read_text())['photo_psnr']
    assert clean('joint_1_end') == clean('q3_pass_1_end')
    assert clean('joint_2_end') == clean('mixed_end')
    assert clean('joint_2_end') != clean('joint_1_end')
    rows = [json.loads(line) for line in (part.out/'metrics/loss.jsonl').read_text().splitlines()]
    for is_joint, total in [(True, 32), (False, 16)]:
        assert sorted(r['reference_update'] for r in rows if r['phase'].startswith('joint') == is_joint) == list(range(1,total+1))
    record = a['plan']['scene_records']['truck']
    names = record['train_view_names']
    cycle = joint.RefinementViewCycle(names, 42, 'truck', 'tier_refine')
    control_views = [[names[i] for i in cycle.next(2)] for _ in range(8)]
    for row in rows:
        if row['scene'] == 'truck' and not row['phase'].startswith('joint'):
            assert row['views'] == control_views[(row['reference_update']-1)//2]
    phases = joint.alternating_schedule(1000, 200, 2)
    assert [p['end_step'] for p in phases] == [1200,1450,1700,1950,3150,3400,3650,3900,4400]

    from gaussian_jscc import progressive_q2_proxy as proxy
    probe = tmp_path/'q2_proxy'
    original_update = proxy.update
    with patch.object(proxy, 'update', side_effect=[InterruptedError]):
        with pytest.raises(InterruptedError):
            proxy.main(full.out, probe, device_name='cpu')
    with patch.object(proxy, 'update', wraps=original_update) as updates:
        proxy.main(full.out, probe, device_name='cpu', resume=True)
    expected = [r for r in rows if r['phase'] == 'q2_pass_2']
    assert updates.call_count == len(expected)
    observed = [json.loads(line) for line in (probe/'metrics/loss.jsonl').read_text().splitlines()]
    assert [(r['archive_step'], r['views']) for r in observed] == [(r['step'], r['views']) for r in expected]
    assert json.loads((probe/'training_verified.json').read_bytes())['receiver_rng_matches_archive']
    report = json.loads((probe/'paired_validation.json').read_bytes())
    assert report['truck']['awgn']['total_channel_uses']['change'] == 0


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_alternating_noise_offsets_match_sequential_full_slot_draws(device):
    from gaussian_jscc.progressive_attribute_channel import EIGHT_RATES
    scenes = [Namespace(groups=[torch.empty(2, 5, 59), torch.empty(1, n, 59)]) for n in (3, 7)]
    device = torch.device(device)
    states = joint.refinement_noise_states(scenes, 2, device)
    stream = torch.Generator(device=device)
    stream.set_state(states['joint'])
    for lane in ('q1', 'q2', 'q3', 'mixed'):
        assert torch.equal(stream.get_state(), states[lane])
        for _ in range(2):
            for scene in scenes:
                for features in scene.groups:
                    torch.randn(*features.shape[:-1], EIGHT_RATES[-1], 2, device=device, generator=stream)


def test_fixed_semantic_refinement_from_rotation_preserves_completed_layouts(tmp_path, joint_source):
    source_run, _ = joint_source
    rotation = joint.parser().parse_args(['--run', str(source_run), '--out', str(tmp_path/'rotation'),
        '--rotate-tiers', '--steps-per-scene', '4', '--finite-noiseless-every', '4',
        '--attribute-weight', '0.02', '--semantic-anchor-weight', '0.02', '--device', 'cpu'])
    joint.main(rotation)

    def args(name):
        return joint.parser().parse_args(['--run', str(rotation.out), '--out', str(tmp_path/name),
            '--refine-tiers', '--steps-per-scene', '8', '--attribute-weight', '0.02',
            '--save-every', '1', '--validate-every', '1', '--device', 'cpu'])

    full, resumed = args('refine'), args('resume_refine')
    joint.main(full)
    update = joint.update
    mixed_updates = 0

    def interrupt(net, scene, layout, visit, views, config, **options):
        nonlocal mixed_updates
        if layout == 'mixed':
            mixed_updates += 1
            if mixed_updates == 2:
                raise InterruptedError
        return update(net, scene, layout, visit, views, config, **options)

    with patch.object(joint, 'update', side_effect=interrupt), pytest.raises(InterruptedError):
        joint.main(resumed)
    resumed.resume = True
    joint.main(resumed)

    def checkpoint(run, name):
        return torch.load(run/'checkpoints'/f'{name}.pt', weights_only=True)

    a, b = [checkpoint(args.out, 'final') for args in (full, resumed)]
    assert a['family'] == joint.REFINEMENT_FAMILY
    assert a['progress'] == b['progress'] and a['progress']['step'] == 16
    torch.testing.assert_close(a['state'], b['state'], atol=0, rtol=0)
    torch.testing.assert_close(a['optimizer'], b['optimizer'], atol=0, rtol=0)

    previous = checkpoint(rotation.out, 'final')['state']
    for tier, label in enumerate(('q1', 'q2', 'q3', 'mixed'), 1):
        stage = checkpoint(full.out, f'{label}_end')
        changed = {name for name in stage['state'] if not torch.equal(stage['state'][name], previous[name])}
        prefixes = ('neighbor.',) if label == 'mixed' else (f'encoders.{tier-1}.', f'decoders.{tier-1}.')
        assert all(any(k.startswith(prefix) for k in changed) for prefix in prefixes)
        changes = changed - {'neighbor_enabled'} if label == 'mixed' else changed
        assert all(k.startswith(prefixes) for k in changes)
        previous = stage['state']

    def evaluated(label):
        return json.loads((full.out/'evaluation'/label/'truck'/'summary.json').read_text())

    final = evaluated('final')
    after_mixed = evaluated('mixed_end')
    for tier in joint.TIERS:
        fixed_stage = evaluated(f'q{tier}_end')
        current = [r for r in after_mixed['rows'] if r['layer'] == tier]
        previous = [r for r in fixed_stage['rows'] if r['layer'] == tier]
        for a, b in zip(current, previous, strict=True):
            for field in ('source_psnr', 'photo_psnr', 'photo_mse', 'diagnostics', 'attribute_errors'):
                assert a[field] == b[field]
    baseline = json.loads((rotation.out/'evaluation/final/truck/summary.json').read_text())
    assert final['clean'] == baseline['clean']
    assert all(r['actual_delivery']['status'] == 'success' for r in final['rows'] if r['path'] == 'awgn')
    assert evaluated('q3_end')['rows'][-1]['photo_mse'] != after_mixed['rows'][-1]['photo_mse']


def test_paired_q3_photo_replays_archived_updates_and_actual_test_views(tmp_path, response_source):
    from gaussian_jscc import progressive_receiver_trials as trial
    run, _ = response_source
    source = tmp_path/'alternating_photo'
    args = joint.parser().parse_args(['--run', str(run), '--out', str(source), '--alternate-tiers',
        '--clean-photo-supervision', '--finite-noiseless-every', '1', '--steps-per-scene', '8', '--device', 'cpu'])
    joint.main(args)
    out = tmp_path/'q3_photo'
    with patch.object(trial, 'update', side_effect=InterruptedError), pytest.raises(InterruptedError):
        trial.main(source, out, 'q3_photo', device_name='cpu')
    trial.main(source, out, 'q3_photo', device_name='cpu', resume=True)
    records = [json.loads(line) for line in (out/'metrics/loss.jsonl').read_text().splitlines()]
    for row in records:
        assert row['image_mse'] == pytest.approx(.9*row['image_source_mse']+.1*row['image_photo_mse'])
        assert row['render_loss'] == pytest.approx(row['image_mse']+row['image_ssim_loss']/3, abs=1e-6)
    plan = json.loads((out/'plan.json').read_text())
    assert len(records) == plan['total_updates']
    assert json.loads((out/'training_verified.json').read_text())['receiver_rng_matches_archive']
    for spec in plan['selected_scenes']:
        paired = json.loads((out/'evaluation/test'/spec['name']/'paired.json').read_text())
        assert paired['awgn']['paired_delivered_photo_changes_db']
        assert paired['awgn']['channel_uses_per_attempt'][0][0] == paired['awgn']['channel_uses_per_attempt'][0][1]


def test_q3_path_rotation_resumes_between_paired_source_updates(tmp_path, response_source):
    from gaussian_jscc import progressive_receiver_trials as trial
    run, _ = response_source
    source = tmp_path/'matched_source'
    args = joint.parser().parse_args(['--run', str(run), '--out', str(source), '--alternate-tiers',
        '--clean-photo-supervision', '--finite-noiseless-every', '1', '--steps-per-scene', '8', '--device', 'cpu'])
    joint.main(args)
    out = tmp_path/'alternating_paths'
    trial.main(source, out, trial.ALTERNATING_Q3, device_name='cpu', through_step=1)
    trial.main(source, out, trial.ALTERNATING_Q3, device_name='cpu', resume=True)
    archived = [json.loads(l) for l in (source/'metrics/loss.jsonl').read_text().splitlines()]
    archived = [row for row in archived if row['phase'] == 'q3_pass_2']
    rows = [json.loads(l) for l in (out/'metrics/loss.jsonl').read_text().splitlines()]
    assert len(rows) == 2*len(archived)
    for noisy, clean, ref in zip(rows[::2], rows[1::2], archived, strict=True):
        assert (noisy['path'], clean['path']) == ('awgn', 'finite_noiseless')
        for field in ('scene', 'reference_update', 'views'):
            assert noisy[field] == clean[field] == ref[field]
    assert json.loads((out/'training_verified.json').read_text())['receiver_rng_matches_archive']
    assert (out/'complete.json').exists()
    deep = tmp_path/'deep'
    trial.main(source, deep, trial.DEEP_Q3, device_name='cpu', through_step=1)
    trial.main(source, deep, trial.DEEP_Q3, device_name='cpu', resume=True)
    trial.compare_q3_receivers(out, deep, depth=True)
    report = json.loads((deep/'paired_vs_500_step_control.json').read_text())
    assert report['scenes']['truck']['awgn']['paired_delivered_photo_changes_db']


def test_uniform_q1_receiver_trials_share_initialization_noise_and_cameras(tmp_path, response_source):
    from gaussian_jscc import progressive_receiver_trials as trial
    run, _ = response_source
    source = tmp_path/'matched_source'
    args = joint.parser().parse_args(['--run', str(run), '--out', str(source), '--alternate-tiers',
        '--clean-photo-supervision', '--finite-noiseless-every', '1', '--steps-per-scene', '8', '--device', 'cpu'])
    joint.main(args)
    for arm in ('q1_pointwise', 'q1_spatial'):
        out = tmp_path/arm
        trial.main(source, out, arm, device_name='cpu', through_step=1)
        assert not (out/'training_verified.json').exists()
        trial.main(source, out, arm, device_name='cpu', resume=True, train_only=True)
        assert (out/'training_verified.json').exists() and not (out/'complete.json').exists()
        trial.main(source, out, arm, device_name='cpu', resume=True)
    trial.compare_receivers(tmp_path/'q1_pointwise', tmp_path/'q1_spatial')
    pair = json.loads((tmp_path/'q1_spatial/paired_self_vs_spatial.json').read_text())
    assert pair['truck']['awgn']['paired_delivered_photo_changes_db']
    states = [trial.checkpoint(tmp_path/arm, 'final')['state'] for arm in ('q1_pointwise', 'q1_spatial')]
    base = trial.checkpoint(source, 'final')['state']
    for state in states:
        assert all(torch.equal(value, state[key]) for key, value in base.items())
    assert not torch.equal(states[0]['q1_receiver.readout.weight'], states[1]['q1_receiver.readout.weight'])


def test_photo_gain_pairs_successful_trials_and_preserves_clean_change():
    def endpoint(clean, values):
        rows = {}
        for tier in joint.LAYOUTS:
            rows[tier, 'finite_noiseless', 0] = {'photo_psnr': 30.}
            for trial, value in enumerate(values):
                rows[tier, 'awgn', trial] = {'actual_delivery': dict(
                    status='failed' if value is None else 'success',
                    metrics=None if value is None else {'photo_psnr': value})}
        return {'photo_psnr': clean}, rows
    initial = endpoint(31., [27., 24., None])
    final = endpoint(30.5, [28., None, 29.])
    result = joint.photo_comparison(initial, final, 3)
    assert result['clean']['gain_db'] == -.5
    row = result['layouts']['3']
    assert row['paired_successes'] == 1 and row['attempted'] == 3
    assert row['awgn']['gain_db'] == row['noise_penalty_db']['reduction_db'] == 1.
    assert joint.photo_comparison(initial, endpoint(31., [None]*3), 3)['layouts']['1']['awgn'] is None


def test_attribute_details_separate_sh_degrees_and_condition_on_delivery():
    from types import SimpleNamespace
    source = torch.zeros(4, 59)
    source[:, 7] = 1.
    recovered = source.clone()
    recovered[:, 4:7] = 0.5
    recovered[:, 7] = -1.
    recovered[:, 14:].reshape(-1, 3, 15)[:, :, 3:8] = 2.
    views = [SimpleNamespace(camera_center=torch.tensor([0., 0., 1.]))]
    def measure(pred):
        return assess_attributes(pred, source, views, 'cpu', detailed=True)
    clean, noisy = measure(source), measure(recovered)
    details = noisy['details']
    assert details['sorted_log_scale_rmse'] == 0.5 and details['log_volume_bias'] == 1.5
    assert details['rotation_angle_mean_deg'] == 0.
    assert [details[f'sh_degree_{i}_coefficient_mse'] for i in (1, 2, 3)] == [0., 4., 0.]
    rows = [dict(layer=1, path='finite_noiseless', attribute_errors=clean),
            dict(layer=1, path='awgn', attribute_errors=noisy, actual_delivery={'status': 'success'}),
            dict(layer=1, path='awgn', attribute_errors=clean, actual_delivery={'status': 'failed'})]
    row = summarize_attribute_recovery(clean, rows, actual=True)['tiers']['1']
    assert row['awgn_trials_used'] == 1 and row['awgn_trials_attempted'] == 2
    assert row['awgn_minus_finite']['sh_degree_2_coefficient_mse'] == 4.
    assert summarize_attribute_recovery(clean, rows, False)['tiers']['1']['awgn_mean']['sh_degree_2_coefficient_mse'] == 2.
    rows[1]['actual_delivery']['status'] = 'failed'
    assert summarize_attribute_recovery(clean, rows, True)['tiers']['1']['awgn_mean'] is None
