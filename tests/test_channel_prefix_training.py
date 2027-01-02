from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import numpy as np
import torch

from gaussian_jscc import progressive_attribute_experiment as train, semantic_attribute_experiment as semantic
from gaussian_jscc.attribute_context_layout import context_visits
from gaussian_jscc.channel_prefix_training import (ChannelRuntime, restore_render_adam, rotation,
                                                   upper_tiers)
from gaussian_jscc.data import to_raw
from gaussian_jscc.nested_layouts import LayoutBank, prefixes, read_layout, rotate_blocks
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, configure_stage, frozen_digest
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from test_semantic_attribute_controls import Reference, build_fixture, cameras, options, synthetic_render
from test_spatial_content import content, activate
from test_wire_prefix_repair import pair


def settings():
    args = train.parser().parse_args(('--out unused --dry-run --three-tier-scratch '
        '--train-scenes truck playroom bonsai --channel-prefix-feedback --spatial-content '
        '--spatial-variant split --surface-consistency --local-response-weight .1 --attribute-weight .02 '
        '--stable-context-render --attribute-context --wire-repair --bootstrap-steps 12000 '
        '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150').split())
    return args, train.prepare(args)[2]


def test_original_per_scene_sequence_and_budget():
    args, plan = settings()
    rows = plan['schedule']
    assert plan['total_updates'] == 57366
    assert [r['stage'] for r in rows] == [1,1,2,2,3,3,1,2,3]
    original = []
    for row in rows:
        runs = rotation(row, args)
        assert len(runs)*3 == row['steps']
        assert 3*sum(f for f,_ in runs) == row['finite_noiseless_steps']
        assert 3*sum(m for _,m in runs) == row['mixed_awgn_steps']+row['mixed_finite_steps']
        original.extend(range(row['source_start'], row['source_start']+row['steps']))
        if row.get('render_pass', 0) < 2:
            assert not any(upper_tiers(row, runs))
    assert sorted(original) == list(range(57366))
    for tier in (1, 2, 3):
        a, b = [r for r in rows if r['stage'] == tier and r['phase'] == 'render']
        assert a['cycle'] == b['cycle'] == tier*2-1
        assert a['steps'] == b['steps'] == 561
        assert rotation(a, args)+rotation(b, args) == context_visits(250, 50)
        visits = rotation(b, args)
        high = upper_tiers(b, visits)
        if tier == 1:
            for kind in set(visits):
                seq = [h for h, key in zip(high, visits) if key == kind]
                assert seq == [2+i%2 for i in range(len(seq))]
        else:
            assert set(high) == ({3} if tier == 2 else {0})


def test_nested_ply_order_empty_block_and_paired_prefixes(tmp_path):
    q = np.array([3,0,0,0,2,1,1,2], dtype=np.uint8)
    path = tmp_path/'tiers.npy'
    np.save(path, q)
    ids = torch.tensor([[2,1,3],[6,0,4],[5,7,-1]])
    scene = SimpleNamespace(raw=q, group_ids=[ids], name='truck')
    record = dict(path=path, sha256=hashlib.sha256(q.tobytes()).hexdigest())
    bank = LayoutBank(dict(budgets=[80], layouts={'truck':{'80':record}}), [scene])
    rows, kind, budget = bank.draw(scene, 42, 0, 2)
    assert (kind,budget) == ('policy',80)
    assert rows[0].tolist() == [[0,0,0],[1,3,2],[1,2,0]]
    shifted = rotate_blocks(rows, [ids], torch.Generator().manual_seed(7))
    assert shifted[0][-1,-1] == 0
    assert torch.equal(rows[0].sort(1).values, shifted[0].sort(1).values)
    main, high = prefixes(rows, 1, 2)
    m2, final = prefixes(rows, 2, 3)
    assert torch.equal(high[0], m2[0]) and torch.equal(final[0], rows[0])
    assert torch.equal(main[0].bool(), high[0].bool())
    assert high[0][1].tolist() == [1,2,2]
    with pytest.raises(ValueError):
        read_layout(scene, dict(record, sha256='bad'))


@pytest.mark.parametrize('tier,upper', [(1,2), (1,3), (2,3), (3,0)])
def test_frozen_core_mixed_and_feedback(content, tmp_path, tier, upper):
    base, geom, f, _ = content
    model = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split'))
    activate(model)
    model.set_scene_geometry(geom)
    args, plan = settings()
    args.views_per_step = 2
    views = cameras('fixture', split='train')[:2]
    batches = [f, f[:1]]
    raw = to_raw(torch.cat(batches).flatten(0, 1), geom, model)
    scene = SimpleNamespace(geometry=geom, name='fixture', groups=batches,
        group_ids=[torch.arange(b.size(0)*b.size(1)).reshape(b.shape[:2]) for b in batches],
        raw=raw, cameras=views, reference=Reference(raw), degree=3, white_background=False,
        record={'blocks_per_batch':2})
    cache = train.cache_scene(model, scene, local_response=True)
    rt = ChannelRuntime(model, [scene], {'fixture':cache}, train.fit_loss_scales([raw]),
                        args, tmp_path, train.train_update)
    cal = {str(tier):dict(weight=.02, surface_weight=.1)}
    model.wire_weight, model.surface_weight = .02, .1
    opt = configure_stage(model, tier, args.render_lr)
    before = frozen_digest(model)
    first, a, b = [r for r in plan['schedule'] if r['stage'] == tier]
    for phase in (first, a, b):
        rt.prepare(phase, cal)
    rt.sizes.update(h12=2, h13=2, h23=2)

    def update(phase, mixed, finite, high=0):
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(738)
        with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
            loss, stats = rt.update(phase, scene, views, cal, 5, high, mixed, finite, 0, 1)
        assert torch.isfinite(loss)
        grads = {k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
        assert grads and all(g.isfinite().all() for g in grads.values())
        if mixed:
            assert all(k.startswith(f'attribute_context.{tier-1}.') for k in grads)
            assert any('.sender.' in k for k in grads) and any('.receiver.' in k for k in grads)
        else:
            assert any(k.startswith(f'encoders.{tier-1}.') for k in grads)
        if high:
            assert stats['feedback']['actual_ratio'] == pytest.approx(.5, abs=1.e-6)
        if phase['phase']=='render' and mixed:
            assert (stats['tier_counts'][0] > 0) == (tier == 1)
            assert stats['retained_gaussians'] == len(raw)-stats['tier_counts'][0]
        assert frozen_digest(model) == before
        return torch.get_rng_state(), grads

    update(first, True, False)
    update(a, False, False)
    opt.step()
    encoder = next(model.encoders[tier-1].parameters())
    snapshot = encoder.detach().clone()
    for finite in (True, False):
        for mixed in (False, True):
            ref, _ = update(b, mixed, finite)
            state, _ = update(b, mixed, finite, upper)
            assert torch.equal(ref, state)
    opt.step()
    assert torch.equal(snapshot, encoder)
    assert frozen_digest(model) == before
    train.save(tmp_path/'checkpoints'/f'initial_{tier:02d}.pt', model, opt,
               dict(phase_index=2*tier-1,phase_step=a['steps']), plan, rt.scales)
    fresh = configure_stage(model, tier, args.render_lr)
    with torch.no_grad():
        encoder.add_(.25)
    restore_render_adam(tmp_path, b, plan, fresh)
    assert torch.equal(encoder, snapshot+.25)
    assert torch.equal(fresh.state[encoder]['exp_avg'], opt.state[encoder]['exp_avg'])


def test_staged_training_and_resume(tmp_path):
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render), \
            patch('gaussian_jscc.rendering.load_cameras', side_effect=cameras), \
            patch('gaussian_jscc.stable_raster.stable_rasterization', return_value=nullcontext()), \
            patch('comparison_baselines.run._execute'), patch.object(train, 'assess', return_value=[]):
        source, held = build_fixture(tmp_path)
        with patch.object(semantic, 'diagnostic_plots'), patch.object(semantic, 'write_plots'):
            semantic.main(options(source, held, tmp_path/'sem', arm=PRIVATE_ONLY))
        slot = tmp_path/'sem'/PRIVATE_ONLY/'checkpoints/final.pt'
        def args(name):
            return train.parser().parse_args(['--out', str(tmp_path/name), '--semantic-checkpoint', str(slot),
                '--digital-python', sys.executable] + ('--three-tier-scratch --train-scenes truck '
                '--attribute-context --stable-context-render --spatial-content --spatial-variant split '
                '--channel-prefix-feedback --wire-repair --surface-consistency --local-response-weight .1 '
                '--bootstrap-steps 1 --render-steps 4 --render-finite-steps 1 --hidden 16 --views-per-step 2 '
                '--no-lpips --cpu-threads 1 --device cpu').split())
        whole = train.main(args('whole'))
        resume = args('restart')
        assert train.main(resume, max_updates=13)['step'] == 13
        resume.resume = True
        assert train.main(resume)['codec_id'] == whole['codec_id']
        rows = [json.loads(row) for row in (tmp_path/'restart/metrics/loss.jsonl').read_text().splitlines()]
        assert len(rows) == 21 and sorted(x['source_step'] for x in rows) == list(range(1, 22))
        assert [x['step'] for x in rows if 'feedback' in x] == list(range(13, 19))
        assert rows[13]['spatial_only'] and rows[16]['layout'] == 'mixed_full_support'

        def branch(name):
            cfg = args(name)
            cfg.split_q1_prediction_from = str(tmp_path/'whole/checkpoints/initial_03.pt')
            return cfg

        completed = train.main(branch('split'))
        fork = branch('split_restart')
        assert train.main(fork, max_updates=1)['step'] == 13
        fork.resume = True
        assert train.main(fork)['codec_id'] == completed['codec_id']
        new = [json.loads(row) for row in (tmp_path/'split/metrics/loss.jsonl').read_text().splitlines()]
        assert [x['step'] for x in new] == list(range(13, 22))
        for a, b in zip(rows[12:], new, strict=True):
            for key in ('views', 'source_step', 'path', 'layout', 'tier_counts'):
                assert a.get(key) == b.get(key)
        assert rows[12]['loss'] == new[0]['loss']
        assert rows[12]['feedback']['loss'] == new[0]['feedback']['loss']
        ck = torch.load(tmp_path/'split/checkpoints/layer_01.pt', weights_only=True, map_location='cpu')
        assert any(not torch.equal(p, ck['state'][k.replace('.predictor.', '.receiver.')])
                   for k, p in ck['state'].items() if k.startswith('attribute_context.0.predictor.'))

        def replay(name):
            cfg = args(name)
            cfg.nested_from = str(tmp_path/'whole/checkpoints/initial_03.pt')
            cfg.layout_archive = str(tmp_path)
            return cfg

        with patch('gaussian_jscc.nested_layouts.describe', return_value={'budgets': []}), \
                patch.object(LayoutBank, '__init__', return_value=None):
            expected = train.main(replay('nested'))
            again = replay('nested_resume')
            train.main(again, max_updates=2)
            again.resume = True
            assert train.main(again)['codec_id'] == expected['codec_id']
        data = [json.loads(s) for s in (tmp_path/'nested/metrics/loss.jsonl').read_text().splitlines()]
        mixed = [z for z in data if z['spatial_only']]
        assert len(mixed) == 3 and len({z['final_sha256'] for z in mixed}) == 1
        assert all(z['layout'] == 'nested_random' for z in mixed)
        assert data[0]['loss'] == rows[12]['loss']
