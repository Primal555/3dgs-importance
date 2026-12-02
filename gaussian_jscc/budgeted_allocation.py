"""Frozen-codec allocation with an explicit budget OR a fixed RD coefficient."""
import argparse
import json
import math
from functools import partial
from pathlib import Path
import time
import numpy as np
import torch
from .allocation import deployment_tiers
from .allocation_budget import BudgetController
from .allocation_objective import FixedRateDistortion
from .allocation_mirror import MirrorTierTable, BlockVisitScheduler, ViewWindowScheduler
from .allocation_reuse import AllocationTimings
from .budgeted_allocation_inputs import load_inputs
from .budgeted_allocation_kernel import budgeted_mask_step
from .budgeted_allocation_evaluation import ExactDeploymentCost, evaluate_map, tier_hash
from .budgeted_allocation_state import save_state, restore_state, repair, upsert_jsonl, load_checkpoint
from .cli import seed_all, device_for
from .data import read_ply
from .model_factory import build_codec
from .modular_checkpoint import restore_rng
from .modular_experiment import json_write
from .optimization import preserved_rng
from .render_objective import MaskedMultiViewRenderTask, spaced_indices
from .render_validation import append_json
from .successive_multiscene_inputs import make_scene
from .transport import model_id

FAMILY = 'budgeted_allocation_v1'
RD_FAMILY = 'fixed_beta_allocation_v1'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run','scene','out'): p.add_argument('--'+name, required=True)
    p.add_argument('--manifest'); p.add_argument('--device', default='cuda')
    budget = p.add_mutually_exclusive_group(required=True)
    budget.add_argument('--budget-total-uses', type=int)
    budget.add_argument('--budget-ratio-to-q3', type=float)
    budget.add_argument('--beta', type=float, help='Fixed RD coefficient; no budget or adaptive price')
    for name, default in (('allocation-steps',2000),('window-views',4),('calibration-views',4),
                         ('control-every',25),('validate-every',250),('save-every',100),('profile-every',10),
                         ('audit-every',250),('audit-samples',4),('test-views',32),('trials',4),
                         ('image-views',2),('cpu-threads',4),('seed',42)):
        p.add_argument('--'+name, type=int, default=default)
    for name, default in (('initial-price',.01),('dual-lr',.05),('ema-decay',.9),
                         ('keep-lr',.1),('tier-lr',.1),('snr',10.)):
        p.add_argument('--'+name, type=float, default=default)
    p.add_argument('--lpips', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--resume', action='store_true'); p.add_argument('--dry-run', action='store_true')
    return p


def validate(args):
    required = ('allocation_steps','window_views','calibration_views','control_every','validate_every',
                'save_every','trials','image_views','cpu_threads')
    if min(getattr(args,k) for k in required) < 1 or min(args.audit_every,args.audit_samples,args.profile_every,args.test_views) < 0:
        raise ValueError('invalid update/window/evaluation budgets')
    if args.snr != 10.: raise ValueError('this controlled experiment retains fixed 10dB')
    beta = getattr(args, 'beta', None)
    if sum(v is not None for v in (args.budget_total_uses, args.budget_ratio_to_q3, beta)) != 1:
        raise ValueError('supply exactly one explicit budget or beta')
    for value in (args.budget_total_uses, args.budget_ratio_to_q3):
        if value is not None and (not math.isfinite(value) or value <= 0): raise ValueError('invalid explicit budget')
    if beta is not None:
        FixedRateDistortion(beta, 1., 1.)
        if (args.initial_price, args.dual_lr, args.ema_decay) != (.01, .05, .9):
            raise ValueError('adaptive price options do not apply to fixed beta')
    else:
        BudgetController(1, args.initial_price, args.dual_lr, args.ema_decay)
    if any(not math.isfinite(v) or v <= 0 for v in (args.keep_lr,args.tier_lr)):
        raise ValueError('invalid mirror learning rates')


@torch.no_grad()
def deploy(table, args):
    return deployment_tiers(table.probabilities(torch.arange(len(table.logits),device=table.logits.device),args.snr), args.seed)


def make_plan(args,family,source,spec,codec_config):
    settings={k:v for k,v in vars(args).items() if k not in ('out','resume','dry_run','device','allocation_image_objective')}
    if settings.get('cost_protocol') == 'legacy': settings.pop('cost_protocol')
    if getattr(args,'beta',None) is None:settings.pop('beta',None)
    else:
        for key in ('budget_total_uses','budget_ratio_to_q3','initial_price','dual_lr','ema_decay'):settings.pop(key,None)
    return json.loads(json.dumps(dict(version=family,source=source,spec=spec,settings=settings,
                                     codec_config=codec_config,writes_output=False)))


def main(args, max_updates=None, *, positive_factory=None, family_override=None,table_factory=None,scheduler_factory=None,
         execution=None, stopping=None, codec_backend=None):
    validate(args)
    fixed_rd = getattr(args, 'beta', None) is not None
    evidence = getattr(args, 'evidence_experiment', False)
    structured = getattr(args, 'structured_evidence', False)
    if stopping is not None and not (fixed_rd and structured):
        raise ValueError('calibration stopping requires structured fixed-beta allocation')
    if evidence:
        from .evidence_allocation import validate as validate_evidence
        validate_evidence(args)
    family = 'evidence_allocation_v1' if evidence else (RD_FAMILY if fixed_rd else FAMILY)
    if structured:
        from .structured_evidence_allocation import validate as validate_structured, FAMILY as structured_family
        validate_structured(args); family = structured_family
    if family_override is not None:
        if positive_factory is None or not structured: raise ValueError('hybrid family requires calibrated positive provider')
        family = family_override
    if codec_backend is None:
        saved, cfg, spec, old, options, source = load_inputs(args)
        identify = model_id
    else:
        saved, cfg, spec, old, options, source = codec_backend.load_inputs(args)
        identify = codec_backend.identity
        family = codec_backend.family
    plan=make_plan(args,family,source,spec,cfg.to_dict())
    anchor = None
    if getattr(args, 'objective_reference_run', None):
        from .allocation_reference import load_reference_anchor
        anchor = load_reference_anchor(args, old, cfg.to_dict(), source)
        plan['objective_reference_anchor'] = anchor
    if args.dry_run:
        print(json.dumps(plan, indent=2)); return plan
    out = Path(args.out).resolve(); latest = out/'checkpoints/latest/state.pt'
    if out.exists() and not args.resume: raise FileExistsError('use NEW output or --resume')
    if args.resume and not latest.exists(): raise FileNotFoundError('missing exact allocation checkpoint')
    device = device_for(args.device); torch.set_num_threads(args.cpu_threads); seed_all(args.seed)
    if codec_backend is None:
        model = build_codec(cfg).to(device); model.load_state_dict(saved['state_dict'])
    else:
        model = saved.to(device)
    del saved
    model.eval().requires_grad_(False)
    if codec_backend is None: model.set_training_snrs([10.])
    identity = identify(model)
    evaluate = evaluate_map if codec_backend is None else partial(evaluate_map, codec_id=identity,
                                                                   prepare_decode=codec_backend.prepare_decode)
    if anchor is not None and anchor['codec_id'] != identity:
        raise ValueError('objective reference codec weights changed')
    raw, degree = read_ply(spec['ply'])
    scene = make_scene(spec, raw, degree, model, options, out, old=old); del raw
    model.set_scene_geometry(scene.geometry)
    if execution is not None:
        execution.verify(model, scene, args.snr, out)
    if codec_backend is None:
        chosen = set(spaced_indices(len(scene.cameras), args.calibration_views))
        calibration = [c for i,c in enumerate(scene.cameras) if i in chosen]
        training = [c for i,c in enumerate(scene.cameras) if i not in chosen]
    else:
        training, calibration = scene.cameras, scene.val_cameras
    scene_record = dict(scene.record, allocation_train_view_names=[str(c.image_name) for c in training],
                         calibration_view_names=[str(c.image_name) for c in calibration])
    if anchor is not None:
        print(f'Allocation views: training pool={len(training)}, window={args.window_views}; '
              f'fixed calibration={len(calibration)}, test={len(scene.test_cameras)}, '
              f'noise trials={args.trials}. Calibration every {args.validate_every} updates.', flush=True)
    if structured:
        from .structured_evidence import BoundedMirrorTable
        table = (table_factory or BoundedMirrorTable)(len(scene.raw), max_log_odds=args.max_log_odds).to(device)
    else:
        table = MirrorTierTable(len(scene.raw)).to(device)
    if evidence:
        from .allocation_evidence import EvidenceScheduler
        if structured:
            from .calibrated_evidence import CalibratedEvidence as EvidenceScheduler
        if scheduler_factory is not None:EvidenceScheduler=scheduler_factory
        blocks = EvidenceScheduler(scene.group_ids,rounds=args.candidate_rounds,policy=args.candidate_policy,
            memory=args.evidence_memory,half_life=args.evidence_half_life,context_tv=args.context_tv,
            finite_samples=args.finite_samples if args.finite_feedback else 0)
        if structured: blocks.configure_views(len(training),args.window_views)
    else:
        blocks = BlockVisitScheduler(scene.group_ids)
    views = ViewWindowScheduler(scene_record['allocation_train_view_names'], args.seed+9001)
    digital_cost = getattr(args,'cost_protocol','legacy') == 'digital_side_file_v1'
    if digital_cost:
        from .student_digital_cost import DigitalDeploymentCost, digital_side_proxy
    meter_type = DigitalDeploymentCost if digital_cost else ExactDeploymentCost
    if codec_backend is not None:
        meter_type = codec_backend.meter
    meter = meter_type(model,scene,identity,args.snr,options.net_bits_per_use)
    if args.resume:
        state = restore_state(latest, plan, scene_record)
        model.load_state_dict(state['state_dict']); table.load_state_dict(state['table'])
        if codec_backend is not None and identify(model) != identity:
            raise ValueError('allocation checkpoint changed the source codec')
        blocks.load_state_dict(state['blocks']); views.load_state_dict(state['views'])
        if fixed_rd:
            controller = None
        else:
            controller = BudgetController(state['controller']['budget']); controller.load_state_dict(state['controller'])
        reference = state['objective_reference' if fixed_rd else 'budget_reference']
        progress, q = state['progress'], state['latest_q']
        repair(out, progress['step']); restore_rng(state['rng'])
    else:
        full = torch.full((len(scene.raw),), 3, dtype=torch.long)
        full_cost = meter.details(full)
        if not fixed_rd:
            budget = args.budget_total_uses if args.budget_total_uses is not None else math.floor(args.budget_ratio_to_q3*full_cost['total_channel_uses'])
            if budget < 1: raise ValueError('resolved budget is less than one channel use')
        if anchor is not None:
            from .allocation_reference import anchored_reference
            reference = anchored_reference(anchor, full_cost)
        else:
            base_args = argparse.Namespace(**vars(args)); base_args.lpips = False
            if structured:
                from .allocation_distortion import ImageDistortion
                base_args.allocation_image_objective = (ImageDistortion(args.distortion, 0.) if codec_backend is None
                                                       else codec_backend.image_objective(args, 0.))
            baseline = evaluate(model,scene,full,calibration,base_args,folder=out/'evaluation/q3_reference',label='q3_reference')
            reference = dict(q3_cost=full_cost, d_ref_raw=baseline['source_mse'],
                             d_ref=max(baseline['source_mse'],1e-12), d_ref_floor=1e-12)
            if structured:
                from .allocation_distortion import calibrate
                rgb_key = base_args.allocation_image_objective.rgb_key
                reference.update(calibrate(baseline[rgb_key], baseline['source_structure_error'],
                    mode=args.distortion, share=args.structure_share, lambda_s=args.lambda_s))
                reference['calibration_views'] = scene_record['calibration_view_names']
                reference['calibration_trials'] = args.trials
                if codec_backend is not None:
                    reference.update(clean_photo_weight=args.clean_photo_weight, q3_clean_photo_mse=baseline['clean_photo_mse'],
                        q3_delivery_photo_mse=baseline['photo_mse'], q3_source_mse=baseline['source_mse'], mse_ref_field=rgb_key,
                        structural_weight_source='source codec render_weights.ssim_weight')
        if fixed_rd:
            reference.update(beta=args.beta, c_ref=full_cost['total_channel_uses'])
            if digital_cost: reference['cost_protocol'] = args.cost_protocol
            controller = None
        else:
            reference['budget'] = int(budget)
            controller = BudgetController(budget,args.initial_price,args.dual_lr,args.ema_decay)
        q = deploy(table,args)
        progress = dict(step=0, pending=['initial'], best=None, lowest=None, initial_q=q.clone(),
                        initial_codec_id=identity, frozen_codec_verified=False)
        json_write(out/'plan.json',plan)
        json_write(out/'training.json',dict(plan, **scene_record, source_run=str(Path(args.run).resolve()),
            **{'objective_reference' if fixed_rd else 'budget_reference': reference},
            trainable_modules=[], attribute_statistics_frozen=True,
            optimizer='log-domain mirror descent; fixed N_source global gain for image and rate action costs',
            probability_global_gain=len(scene.raw), distortion=args.distortion if structured else 'source PLY RGB MSE',
            allocation_training_sampling='single',deployment_draws=10,deployment_seed=args.seed,
            allocation_steps_scope='one update per multi-view window',allocation_joint_steps=0))
        if getattr(args,'keep_estimator',None) is not None:
            document=json.loads((out/'training.json').read_text(encoding='utf8'))
            learned_keep=args.keep_estimator=='neural'
            modules=['dense_keep_policy.network'] if learned_keep else []
            if args.network_mode=='online':modules.append('positive_provider.learner.network')
            document.update(trainable_modules=modules,positive_network_mode=args.network_mode,
                aligned_spatial_inputs=True,keep_estimator=args.keep_estimator)
            if learned_keep:
                document.update(optimizer='Adam for dense keep network; mirror descent for positive table',
                    keep_execution='EMA probability proposals; ST render VJP; paired calibration')
            json_write(out/'training.json',document)

    distortion_key = 'source_distortion' if structured else 'source_mse'
    if anchor is not None:
        print(f'Fixed objective reference: D_ref={reference["d_ref"]:.12g}, '
              f'lambda_s={reference["lambda_s"]:.12g}, C_ref={reference["c_ref"]}; '
              f'normalization views={len(reference["calibration_views"])} from {anchor["run"]}.', flush=True)
    if stopping is not None and args.resume:
        stopping.load_state_dict(progress['stopping'])
    if structured:
        from .allocation_distortion import ImageDistortion
        args.allocation_image_objective = (ImageDistortion(args.distortion, reference['lambda_s']) if codec_backend is None
                                          else codec_backend.image_objective(args, reference['lambda_s']))
        distortion_key = args.allocation_image_objective.distortion_key
    objective = FixedRateDistortion(args.beta,reference['d_ref'],reference['c_ref'],distortion_key) if fixed_rd else None
    rate_normalizer = reference['c_ref'] if fixed_rd else reference['budget']
    positive_provider = None
    if positive_factory is not None:
        with preserved_rng(device):
            positive_provider = positive_factory(model,scene,table,blocks,reference,args)
        if args.resume:
            if positive_provider.replay is not None: positive_provider.replay.load_state_dict(state['replay'])
            positive_provider.load_state_dict(state['positive_provider'])
        else: positive_provider.initialize_replay()

    def objective_fields(distortion=None, cost=None):
        if fixed_rd:
            fields = dict(objective_mode='fixed_beta', beta=objective.beta,
                          d_ref=objective.d_ref, c_ref=objective.c_ref)
            if structured:
                fields.update(distortion_field=distortion_key, distortion_mode=args.distortion, lambda_s=reference['lambda_s'])
            if distortion is not None and cost is not None:
                fields.update(normalized_distortion=distortion/objective.d_ref,
                              normalized_cost=cost/objective.c_ref, rd_score=objective.score(distortion,cost))
            return fields
        return dict(budget=reference['budget'],price=controller.price,residual_ema=controller.ema)

    def save(label='latest', map_q=None):
        if identify(model) != identity: raise RuntimeError('frozen codec or attribute statistics changed')
        if stopping is not None: progress['stopping'] = stopping.state_dict()
        result = save_state(out,label,model,table,controller,blocks,views,progress,plan,scene_record,reference,
                            q if map_q is None else map_q,positive_provider=positive_provider)
        json_write(out/'progress.json',dict(status='running',step=progress['step'],phase='allocation',
            **objective_fields(), pending=progress['pending'],
            **{'best_rd' if fixed_rd else 'best_feasible': progress['best']},
            **({'stopping': stopping.last_event} if stopping is not None else {})))
        return result

    def proxy(cost, deployed):
        kept = int((deployed>0).sum())
        if digital_cost:
            return digital_side_proxy(cost,kept,reference['q3_cost'],len(scene.raw))
        fallback = reference['q3_cost']['coordinate_channel_uses']/len(scene.raw)
        return dict(xyz_per_retained=cost['coordinate_channel_uses']/kept if kept else fallback,
            scale_per_retained=cost['scale_content_bits']/options.net_bits_per_use/kept if kept else 0.,
            fixed_uses=cost['metadata_channel_uses']+cost['scale_framing_bytes']*8/options.net_bits_per_use,
            bits_per_use=options.net_bits_per_use)

    def measure(label, cameras, images=False, map_q=None):
        chosen_q = q if map_q is None else map_q
        started = time.perf_counter()
        result = evaluate(model,scene,chosen_q,cameras,args,save_images=images,folder=out/'evaluation'/label,label=label)
        cost = meter.details(chosen_q)
        row = dict(result, **cost, step=progress['step'],event=label,
                   **objective_fields(result[distortion_key],cost['total_channel_uses']),
                   evaluation_seconds=time.perf_counter()-started)
        if not fixed_rd: row['budget_feasible'] = cost['total_channel_uses']<=reference['budget']
        if codec_backend is not None and label in ('selected','latest','uniform_q2','uniform_q3'):
            row['actual_delivery'] = codec_backend.deliver(model, scene, chosen_q, cost, result, out/'actual_delivery'/label)
        upsert_jsonl(out/'metrics/validation.jsonl',row)
        return row

    def consider(row):
        candidate = dict(step=progress['step'], source_mse=row['source_mse'],
            total_channel_uses=row['total_channel_uses'], tier_sha256=row['tier_sha256'], codec_id=identity)
        if fixed_rd:
            if structured: candidate[distortion_key] = row[distortion_key]
            candidate['rd_score'] = objective.score(row[distortion_key],row['total_channel_uses'])
            if progress['best'] is None or objective.candidate_key(candidate) < objective.candidate_key(progress['best']):
                progress['best'] = candidate; save('best_rd')
        elif row['budget_feasible']:
            if progress['best'] is None or row['source_mse'] < progress['best']['source_mse']:
                progress['best'] = candidate; save('best_feasible')
        else:
            previous = progress['lowest']
            if previous is None or (candidate['total_channel_uses'],candidate['source_mse']) < (previous['total_channel_uses'],previous['source_mse']):
                progress['lowest'] = candidate; save('lowest_violation')

    def observe_stopping(row):
        if stopping is None: return
        event = stopping.observe(progress['step'], row['rd_score'], row['total_channel_uses'], q)
        upsert_jsonl(out/'metrics/stopping.jsonl', dict(event, event='calibration_stopping'))
        print(f'  stopping: {event["action"]}, LR scale={event["lr_scale"]:.3g}, '
              f'RD={row["rd_score"]:.7g}, map drift={event["map_drift"]:.2%}, '
              f'cost drift={event["cost_drift"]:.2%}', flush=True)

    def pending():
        nonlocal q
        while progress['pending']:
            event = progress['pending'][0]
            q = deploy(table,args)
            if event in ('initial','fork_initial'):
                label='calibration_000000' if event=='initial' else f'calibration_{progress["step"]:06d}'
                row = measure(label,calibration); consider(row)
                observe_stopping(row)
                if event=='initial':reference['side_proxy'] = proxy(row,q)
                measure('initial',scene.test_cameras,True)
            elif event == 'control':
                started = time.perf_counter(); cost = meter.details(q)
                reference['side_proxy'] = proxy(cost,q)
                control = objective_fields() if fixed_rd else controller.observe(cost['total_channel_uses'])
                upsert_jsonl(out/'metrics/control.jsonl',dict(control,**cost,step=progress['step'],
                    event='cost_refresh' if fixed_rd else 'control',
                    tier_counts=torch.bincount(q,minlength=4).tolist(),cost_seconds=time.perf_counter()-started))
            elif event == 'calibration':
                row = measure(f'calibration_{progress["step"]:06d}',calibration); consider(row)
                observe_stopping(row)
            else: raise RuntimeError('unknown pending allocation event')
            progress['pending'].pop(0); save()

    if not args.resume:
        if positive_provider is None: save('initial')
        save()
    pending()
    updates = 0
    while progress['step'] < args.allocation_steps and not (stopping is not None and stopping.stopped):
        step = progress['step']+1
        indices = views.next(args.window_views)
        if structured: blocks.set_view_window(indices)
        timings = AllocationTimings(device, bool(args.profile_every and (step==1 or step%args.profile_every==0)))
        if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        task_type = MaskedMultiViewRenderTask
        if evidence:
            from .allocation_finite import PairedMaskedRenderTask
            task_type = PairedMaskedRenderTask
        if structured:
            from .allocation_distortion import ComponentRenderTask
            task_type = ComponentRenderTask if codec_backend is None else codec_backend.render_task
        task = task_type([training[i] for i in indices],scene.reference,scene.degree,scene.white_background,
                         **({'distortion':args.allocation_image_objective} if structured else {}))
        audit_count = args.audit_samples if args.audit_every and step%args.audit_every==0 else 0
        result = budgeted_mask_step(model,table,scene.groups,scene.group_ids,scene.geometry,task,blocks,
            args.snr,'awgn',d_ref=reference['d_ref'],price=args.beta if fixed_rd else controller.price,
            rate_normalizer=rate_normalizer,
            side_proxy=dict(reference['side_proxy'],step=step),timings=timings,audit_limit=audit_count,
            **({'positive_provider':positive_provider} if positive_provider is not None else {}),
            **({'execution':execution} if execution is not None else {}))
        lr_scale = stopping.scale if stopping is not None else 1.
        with timings.measure('mirror_update_seconds'):
            table.update(result.pop('keep_costs'),result.pop('tier_ids'),result.pop('tier_costs'),
                         args.keep_lr*lr_scale,args.tier_lr*lr_scale,len(scene.raw))
        result.pop('keep_image_costs'); sampled_q = result.pop('q'); audits = result.pop('audit')
        timing_row = timings.summary()
        if structured: result.update(table.update_stats)
        if device.type == 'cuda': torch.cuda.synchronize(device)
        score = (objective.score(result['render_loss'],result['expected_cost_proxy']) if fixed_rd else
                 result['render_loss']/reference['d_ref']+controller.price*(result['expected_cost_proxy']/reference['budget']-1))
        row = dict(result, **timing_row, step=step,event='update',
            **objective_fields(result['render_loss'],result['expected_cost_proxy']),
            loss=score,
            training_view_names=[str(training[i].image_name) for i in indices],codec_updated=False,
            step_seconds=time.perf_counter()-started,**blocks.coverage(sampled_q),
            peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None)
        row['d_ref'] = reference['d_ref']
        if digital_cost:
            row.update(cost_protocol=args.cost_protocol,cost_proxy_scope=reference['side_proxy']['proxy_scope'])
        row.update(lr_scale=lr_scale, effective_keep_lr=args.keep_lr*lr_scale,
                   effective_tier_lr=args.tier_lr*lr_scale)
        if evidence:
            row['candidate_evaluations_this_step'] = int(blocks.last.eq(step).sum())
            row['candidate_evaluations_per_second'] = row['candidate_evaluations_this_step']/row['step_seconds']
            with torch.no_grad():
                confidence = table.logits.softmax(-1).amax(-1)
                retained = sampled_q.to(confidence.device)>0
                row['retained_confidence_below_04'] = float((confidence[retained]<.4).double().mean()) if retained.any() else None
        if fixed_rd:
            row['rd_score_scope'] = 'single-draw training distortion + expected side-cost proxy; not deployment score'
        append_json(out/'metrics/loss.jsonl',row)
        for audit in audits:
            audit_row = dict(audit,step=step,event=f'{audit["source_row"]}_{audit["new_tier"]}')
            if evidence: append_json(out/'metrics/audit.jsonl',audit_row)
            else: upsert_jsonl(out/'metrics/audit.jsonl',audit_row)
        progress['step'] = step; progress['pending'] = []
        if step%args.control_every==0: progress['pending'].append('control')
        if step%args.validate_every==0 or step==args.allocation_steps: progress['pending'].append('calibration')
        if progress['pending'] or step%args.save_every==0: q=deploy(table,args); save()
        pending()
        if step==1 or step%10==0 or step==args.allocation_steps:
            coefficient = f'beta={args.beta:.5g}' if fixed_rd else f'price={controller.price:.5g}'
            mse = row['source_mse'] if structured else row['render_loss']
            print(f'allocation {step}/{args.allocation_steps}: MSE={mse:.6g}, {coefficient}, '
                  f'sampled={row["sampled_tier_counts"]}, covered={row["evaluated_rows"]}/{len(scene.raw)}, '
                  f'sec={row["step_seconds"]:.2f}',flush=True)
            if execution is not None:
                print(f'  execution: candidate calls={row["candidate_codec_calls"]}, '
                      f'geometry builds/hits={row["candidate_geometry_builds"]}/{row["candidate_geometry_hits"]}, '
                      f'finite blocks={row["finite_block_codec_calls"]}, LR scale={lr_scale:.3g}',flush=True)
            if evidence:
                print(f'  evidence: candidates={row["candidate_evaluations_this_step"]}, '
                      f'per_sec={row["candidate_evaluations_per_second"]:.1f}, '
                      f'retained_visits={row["retained_candidate_evaluations_mean"]:.2f}, '
                      f'finite={row["finite_corrections"]}, '
                      f'sign_errors={row["finite_sign_disagreements"]}/{row["finite_nonzero_pairs"]}',flush=True)
            if structured:
                print(f'  mixed: D={row[distortion_key]:.6g}, S={row["source_structure_error"]:.6g}, '
                      f'lambda_s={reference["lambda_s"]:.6g}, history_weight={row["retained_effective_evidence_mean"]:.3f}',flush=True)
                print(f'  calibrated: ESS={row["positive_mean_effective_samples"]:.2f}, '
                      f'trust={row["positive_mean_trust"]:.3f}, '
                      f'reused={row["positive_correction_reused_actions"]}/{row["keep_correction_reused_actions"]}, '
                      f'sign_errors={row.get("calibrated_sign_disagreements",0)}/{row.get("calibrated_nonzero_pairs",0)}, '
                      f'regret={row.get("finite_decision_regret_mean",0):.3g}->{row.get("calibrated_decision_regret_mean",0):.3g}',flush=True)
            if 'tier_applied_log_odds_step_mean' in row:
                print(f'  tier-step: mode={row["tier_update_mode"]}, cap={row["tier_max_log_odds"]}, '
                      f'limited={row["tier_step_limited_fraction"]:.1%}, '
                      f'raw={row["tier_raw_log_odds_step_mean"]:.4g}, '
                      f'applied={row["tier_applied_log_odds_step_mean"]:.4g}, '
                      f'retained={row["tier_actual_to_raw_step_ratio"]:.1%}, '
                      f'candidate_trust={row["tier_candidate_trust_mean"]:.3f}',flush=True)
        updates += 1
        if max_updates is not None and updates >= max_updates:
            q=deploy(table,args); save(); return dict(status='interrupted',step=step)
    q=deploy(table,args)
    chosen_label = 'best_rd' if fixed_rd else ('best_feasible' if progress['best'] is not None else 'lowest_violation')
    selected = load_checkpoint(out/'checkpoints'/chosen_label/'state.pt')
    chosen_q = selected['latest_q']
    selected_row = measure('selected',scene.test_cameras,True,map_q=chosen_q)
    if torch.equal(chosen_q,q):
        latest_row = dict(selected_row,event='latest',evaluation_seconds=0.,reused_from='selected')
        upsert_jsonl(out/'metrics/validation.jsonl',latest_row)
        json_write(out/'evaluation/latest/alias.json',dict(metrics_and_images_from='../selected',
            codec_id=identity,tier_sha256=tier_hash(q),reason='identical fixed map, codec, cameras and paired noise'))
    else:
        latest_row=measure('latest',scene.test_cameras,positive_provider is None)
    if evidence and args.uniform_controls:
        for tier in (2,3):
            measure(f'uniform_q{tier}',scene.test_cameras,map_q=torch.full_like(q,tier))
    export = out/'deployment'; export.mkdir(exist_ok=True)
    np.save(export/'latest_tiers.npy',q.numpy().astype(np.uint8),allow_pickle=False)
    np.save(export/'selected_tiers.npy',chosen_q.numpy().astype(np.uint8),allow_pickle=False)
    selected_table = MirrorTierTable(len(scene.raw)); selected_table.load_state_dict(selected['table'])
    np.save(export/'selected_probabilities.npy',selected_table.probabilities(torch.arange(len(scene.raw)),args.snr).numpy(),allow_pickle=False)
    progress['frozen_codec_verified'] = identify(model)==identity
    status = 'complete' if fixed_rd or progress['best'] is not None else 'budget_unmet'
    result = dict(status=status,step=progress['step'],
        **objective_fields(selected_row[distortion_key],selected_row['total_channel_uses']),
        selection=chosen_label,selected_step=selected['progress']['step'],selected_total_channel_uses=selected_row['total_channel_uses'],
        selected_source_psnr=selected_row['source_psnr'],latest_total_channel_uses=latest_row['total_channel_uses'],
        codec_id=identity,tier_sha256=tier_hash(chosen_q),frozen_codec_verified=progress['frozen_codec_verified'])
    if digital_cost: result.update(cost_protocol=args.cost_protocol,side_link_simulated=False)
    if codec_backend is not None:
        result.update(side_link_simulated=True, actual_delivery=selected_row['actual_delivery'])
    if not fixed_rd: result['budget_feasible'] = progress['best'] is not None
    else:
        result['selection_rd_score'] = selected['progress']['best']['rd_score']
        result['selection_rd_scope'] = 'calibration views only; final rd_score uses test views'
    if stopping is not None:
        result.update(stop_reason='stable_calibration_plateau' if stopping.stopped else 'step_limit',
                      step_limit=args.allocation_steps, final_lr_scale=stopping.scale,
                      stopping=stopping.last_event)
    elif hasattr(args, 'early_stop') and not args.early_stop:
        result.update(stop_reason='step_limit', step_limit=args.allocation_steps, final_lr_scale=1.)
    if positive_provider is not None:
        verification = positive_provider.state_dict()
        result.update(network_mode=args.network_mode,network_updates=positive_provider.learner.updates,
            frozen_network_verified=verification['frozen_network_verified'],
            positive_estimator='spatial_network',keep_estimator='dense_calibrated_first_order')
        if hasattr(positive_provider,'result_fields'):result.update(positive_provider.result_fields())
    json_write(export/'selection.json',result)
    if positive_provider is None: save('final')
    save()
    from .budgeted_allocation_report import summarize
    summarize(out,result=result)
    if evidence:
        from .allocation_evidence import summarize_evidence
        summarize_evidence(out,selected,args.seed)
    if structured:
        from .structured_allocation_report import summarize_structured
        summarize_structured(out,selected)
    json_write(out/'complete.json',result)
    json_write(out/'progress.json',result)
    print(json.dumps(result),flush=True)
    return result


if __name__ == '__main__': main(parser().parse_args())
