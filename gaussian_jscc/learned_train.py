"""Render-first, fully learned Gaussian JSCC training at a fixed channel condition."""
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from .codec import CodecConfig, GaussianCodec
from .data import read_ply, Geometry, morton_order, to_features
from .learned_training import hard_layout, layout_schedule
from .mask_gradient import local_mask_step
from .optimization import clip_codec_gradients, preserved_rng, update_stats
from .render_objective import bootstrap_loss, MultiViewRenderTask, split_cameras
from .render_validation import append_json, validate_render
from .training import full_scene_step
from .transport import load_checkpoint, save_checkpoint
from .position_delivery import training_position_cost, PositionCostMeter
from .local_response import local_response_loss


def add_parser(sub):
    p = sub.add_parser('train-learned', aliases=['train'], description=__doc__)
    p.set_defaults(func=train)
    for key in ('ply', 'out'):
        p.add_argument('--'+key, required=True)
    p.add_argument('--init', help='learned_joint weights/statistics; fresh optimizer, NOT exact resume')
    p.add_argument('--allocation-init', help='matching route2.pt; requires --init and --joint-steps')
    p.add_argument('--existence-prior', help='auto/ply: PLY mask logits; none; or .npy in original PLY row order')
    p.add_argument('--mask-only-steps', type=int, default=0,
                   help='first N joint updates learn allocation with codec frozen; included in joint-steps')
    p.add_argument('--source')
    p.add_argument('--device', default='cuda')
    p.add_argument('--snr', type=float, default=10.)
    p.add_argument('--channel', choices=['awgn', 'none'], default='awgn')
    p.add_argument('--prefix-mode', choices=['adaptive','progressive'], default='adaptive',
                   help='progressive: shared SNR-conditioned codeword, independent layer power, q selects a prefix')
    p.add_argument('--position-delivery', choices=['learned','float32','quantized'], default='learned',
                   help='explicit modes replace XYZ output with a charged reliable side stream; attributes still use JSCC')
    p.add_argument('--position-bits', type=int, default=12, help='quantized XYZ bits per axis (1..16)')
    p.add_argument('--position-compression', choices=['none','delta_zlib','morton_xor_lzma'], default='none',
                   help='lossless integer delta/byte-plane/zlib side stream; does not change attributes')
    p.add_argument('--position-compression-level', type=int, choices=range(1,10), default=None,
                   help='new runs default to 6; --init preserves checkpoint level (historical: 9); used in training, validation and export')
    p.add_argument('--position-net-bits-per-use', type=float, default=2.,
                   help='assumed digital net information bits/complex use for training charts; not a tested FEC')
    p.add_argument('--bootstrap-steps', '--steps', dest='bootstrap_steps', type=int, default=0,
                   help='optional feature/local-response initialization before full-scene rendering')
    p.add_argument('--bootstrap-objective', choices=['feature','local-response'], default='feature',
                   help='local-response: historical isolated Gaussian RGB response; requires reliable XYZ')
    p.add_argument('--local-response-views', type=int, default=4)
    p.add_argument('--render-steps', type=int, default=1000)
    p.add_argument('--joint-steps', type=int, default=0)
    p.add_argument('--block-size', type=int, default=256)
    p.add_argument('--blocks-per-batch', type=int, default=32)
    p.add_argument('--decoder-window', type=int, default=32)
    p.add_argument('--attention-heads', type=int, default=4)
    p.add_argument('--hidden', type=int, default=96)
    p.add_argument('--depth', type=int, default=2)
    p.add_argument('--grid-dim', type=int, default=16)
    p.add_argument('--levels', nargs='+', type=int, default=[4,8])
    p.add_argument('--rates', nargs='+', type=int, default=None,
                   help='0 followed by increasing complex prefix lengths; default 0 8 16 32, or checkpoint rates with --init')
    p.add_argument('--lr', type=float, default=1e-4, help='bootstrap learning rate')
    p.add_argument('--render-lr', type=float, default=1e-5, help='render and joint codec learning rate')
    p.add_argument('--mask-lr', type=float, default=1e-3)
    p.add_argument('--keep-lr', type=float, default=1e-2)
    p.add_argument('--mask-adam-eps', type=float, default=1e-15)
    p.add_argument('--beta', type=float, default=.001, help='joint-only normalized payload+XYZ+tier-map proxy penalty; not a hard cap')
    p.add_argument('--drop', type=float, default=0., help='optional random q0 in mixed codec layouts')
    p.add_argument('--power-floor', type=float, default=.01)
    p.add_argument('--clip-mode', choices=['none','global','branch'], default='none')
    p.add_argument('--clip-norm', type=float, default=10., help='only used if clipping enabled; empirical threshold')
    p.add_argument('--render-backward', choices=['replay','checkpoint'], default='replay')
    p.add_argument('--training-data-device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--resolution', type=int, default=2)
    p.add_argument('--images', default='images')
    p.add_argument('--white-background', action='store_true')
    p.add_argument('--train-views', type=int, default=0, help='spaced training view subset; 0 uses all non-validation views')
    p.add_argument('--views-per-step', type=int, default=2)
    p.add_argument('--validate-every', type=int, default=100)
    p.add_argument('--joint-validate-every', type=int, default=None,
                   help='validation interval for allocation-only and joint updates; omitted uses validate-every')
    p.add_argument('--validation-blocks', type=int, default=8, help='bootstrap diagnostic only')
    p.add_argument('--validation-views', type=int, default=4)
    p.add_argument('--validation-trials', type=int, default=2)
    p.add_argument('--patience', type=int, default=8, help='render-validation checks without improvement; 0 disables')
    p.add_argument('--min-delta', type=float, default=1e-5, help='absolute image MSE improvement for patience')
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cpu-threads', type=int, default=4)


def train(args):
    from .cli import seed_all, device_for
    from .allocation import GaussianTierMask, scene_fingerprint
    from .route2 import save_joint
    device = device_for(args.device)
    if device.type == 'cpu':
        torch.set_num_threads(args.cpu_threads)
    if min(args.bootstrap_steps,args.render_steps,args.joint_steps,args.patience,args.train_views) < 0 or args.bootstrap_steps+args.render_steps+args.joint_steps < 1:
        raise ValueError('invalid stage lengths/view count')
    if min(args.validate_every,args.validation_blocks,args.validation_views,args.validation_trials,
           args.save_every,args.blocks_per_batch,args.views_per_step,args.cpu_threads,args.local_response_views) < 1:
        raise ValueError('counts must be positive')
    if not 0 <= args.drop < 1:
        raise ValueError('invalid drop probability')
    for key in ('lr','render_lr','mask_lr','keep_lr','mask_adam_eps','clip_norm','power_floor','position_net_bits_per_use'):
        if not math.isfinite(getattr(args,key)) or getattr(args,key) <= 0:
            raise ValueError(f'{key} must be positive and finite')
    for key in ('beta','min_delta'):
        if not math.isfinite(getattr(args,key)) or getattr(args,key) < 0:
            raise ValueError(f'{key} must be nonnegative and finite')
    if not math.isfinite(args.snr):
        raise ValueError('SNR must be finite')
    if args.joint_validate_every is not None and args.joint_validate_every < 1:
        raise ValueError('joint-validate-every must be positive')
    if args.bootstrap_steps and args.bootstrap_objective == 'local-response' and args.position_delivery == 'learned':
        raise ValueError('local-response requires reliable XYZ; it does not supervise position')
    needs_render = bool(args.render_steps or args.joint_steps)
    if needs_render and (not args.source or not args.device.startswith('cuda')):
        raise ValueError('render/joint stages require CUDA and --source; CPU bootstrap checks set both to 0')
    if args.allocation_init and (not args.init or not args.joint_steps):
        raise ValueError('allocation-init requires init and joint-steps')
    if args.existence_prior and (not args.joint_steps or args.allocation_init):
        raise ValueError('existence-prior requires joint-steps and no allocation-init')
    if not 0 <= args.mask_only_steps <= args.joint_steps:
        raise ValueError('mask-only-steps must lie in 0..joint-steps')
    if args.joint_steps and args.prefix_mode != 'progressive':
        raise ValueError('joint allocation requires progressive prefixes for local tier gradients')
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f'Use a new output directory: {out}')
    seed_all(args.seed)
    original, degree = read_ply(args.ply)
    fingerprint = scene_fingerprint(original) if args.joint_steps else None
    if args.init:
        model = load_checkpoint(args.init,device).train()
        if model.cfg.architecture != 'learned_joint' or model.cfg.sh_degree != degree:
            raise ValueError('requires matching learned_joint weights; omit --init for old architectures')
        if model.cfg.prefix_mode != args.prefix_mode:
            raise ValueError('initializer prefix_mode must match --prefix-mode; start a new random run to change coding semantics')
        if args.rates is not None and tuple(args.rates) != model.cfg.rates:
            raise ValueError('initializer rates must match --rates; changed prefix boundaries require a new random run')
        if (model.cfg.position_delivery != args.position_delivery or model.cfg.position_bits != args.position_bits
                or model.cfg.position_compression != args.position_compression):
            raise ValueError('initializer position delivery/bits must match explicit construction flags')
        if args.position_compression_level is not None and model.cfg.position_compression_level != args.position_compression_level:
            raise ValueError('--init preserves checkpoint compression level; omit --position-compression-level or use its saved value')
        print('Loaded learned_joint weights/statistics; fresh optimizer. Legacy auxiliary weights are NOT used.',flush=True)
        print('Architecture, rates and feature statistics come from the checkpoint; position-delivery flags must match it.',flush=True)
    else:
        cfg = CodecConfig(architecture='learned_joint',loss_profile='learned_v1',sh_degree=degree,
                          hidden=args.hidden,grid_dim=args.grid_dim,depth=args.depth,levels=tuple(args.levels),
                          planes=False,rates=tuple(args.rates or (0,8,16,32)),block_size=args.block_size,
                          decoder_window=args.decoder_window,attention_heads=args.attention_heads,power_floor=args.power_floor,
                          position_delivery=args.position_delivery,position_bits=args.position_bits,
                          position_compression=args.position_compression,prefix_mode=args.prefix_mode,
                          position_compression_level=args.position_compression_level if args.position_compression_level is not None else 6)
        model = GaussianCodec(cfg).to(device)
        model.attr_mean.copy_(original[:,3:].mean(0).to(device))
        model.attr_std.copy_(original[:,3:].std(0,unbiased=False).clamp_min(.01).to(device))
        if not args.bootstrap_steps:
            print('Training from random weights without bootstrap: valid, but render gradients may be poorly conditioned.',flush=True)
    from .allocation_diagnostics import load_existence_prior, AllocationCostMeter, record_allocation, prior_ranked_tiers
    prior, prior_info = None, {'source':'allocation checkpoint' if args.allocation_init else 'none'}
    if args.allocation_init:
        from .route2 import load_mask
        mask = load_mask(args.allocation_init,original,model,device).train()
    else:
        prior, prior_info = load_existence_prior(args.existence_prior,args.ply,len(original))
        mask = GaussianTierMask(len(original),existence_prior=prior,tier_count=len(model.cfg.rates)).to(device) if args.joint_steps else None
    schedule = layout_schedule(model.cfg.rates)
    tier_count = len(model.cfg.rates)
    geometry = Geometry.fit(original[:,:3],model.cfg.morton_bits)
    order = torch.from_numpy(morton_order(geometry.quantize(original[:,:3]).numpy()).astype(np.int64))
    raw = original[order]
    del original
    position_meter = PositionCostMeter(model.cfg, geometry.normalize(raw[:, :3]))
    args.position_compression_level = model.cfg.position_compression_level
    print(f'XYZ compression level: {model.cfg.position_compression_level}; render updates skip compressed-byte measurement; '
          'validation/export and joint allocation use measured cost.', flush=True)
    allocation_meter = AllocationCostMeter(model.cfg,position_meter,len(raw),args.position_net_bits_per_use) if mask is not None else None
    cache_device = device if args.training_data_device == 'cuda' else torch.device('cpu')
    blocks, ids = [], []
    with torch.no_grad():
        for start in range(0,len(raw),model.cfg.block_size):
            f,_ = to_features(raw[start:start+model.cfg.block_size].to(device),geometry,model)
            blocks.append(f.to(cache_device))
            ids.append(order[start:start+len(f)].to(cache_device))
    validation_indices = sorted(set(np.linspace(0,len(blocks)-1,min(args.validation_blocks,len(blocks)),dtype=int).tolist()))
    training_indices = [i for i in range(len(blocks)) if i not in validation_indices] or list(range(len(blocks)))
    groups = [pad_sequence(blocks[i:i+args.blocks_per_batch],batch_first=True) for i in range(0,len(blocks),args.blocks_per_batch)]
    group_ids = [pad_sequence(ids[i:i+args.blocks_per_batch],batch_first=True,padding_value=-1) for i in range(0,len(blocks),args.blocks_per_batch)]
    cameras = val_cameras = reference = None
    train_indices = view_indices = []
    if needs_render:
        from .rendering import load_cameras, RenderReference
        all_cameras = load_cameras(args.source,args.resolution,args.white_background,args.images,'train')
        cameras,val_cameras,train_indices,view_indices = split_cameras(all_cameras,args.validation_views,args.train_views)
        if args.views_per_step > len(cameras):
            raise ValueError('views-per-step exceeds available training views')
        reference = RenderReference(raw,degree,args.white_background,'source')
        del all_cameras
    optimizer = torch.optim.Adam(model.parameters(),lr=args.lr)
    mask_optimizer = torch.optim.Adam([
        {'params': [mask.keep_logits] + ([mask.keep_snr_slopes] if mask.keep_snr_slopes is not None else []), 'lr': args.keep_lr},
        {'params': [mask.logits] + ([mask.snr_slopes] if mask.snr_slopes is not None else []), 'lr': args.mask_lr},
    ], eps=args.mask_adam_eps) if mask is not None else None
    out.mkdir(parents=True,exist_ok=False)
    if mask is not None:
        from .mask_checks import check_masked_renderer
        parity = check_masked_renderer(raw.to(device), cameras[0], degree, args.white_background)
        (out/'mask_renderer_check.json').write_text(json.dumps(parity,indent=2),encoding='utf-8')
        print(f'Masked renderer hard-forward check: {parity}', flush=True)
    if mask is not None:
        (out/'existence_prior.json').write_text(json.dumps(prior_info,indent=2),encoding='utf-8')
        if prior is not None:
            np.save(out/'existence_prior.npy',prior.numpy(),allow_pickle=False)
        print(f'Existence prior: {prior_info}. Not a fixed tier rule.',flush=True)
    record = {k:v for k,v in vars(args).items() if k != 'func'}
    record.update(objective='render_mse_v1',codec_config=model.cfg.to_dict(),fixed_snr=True,
                  initialization={'mode':'checkpoint' if args.init else 'random',
                                  'checkpoint':str(Path(args.init).resolve()) if args.init else None,
                                  'seed':args.seed,'bootstrap_steps':args.bootstrap_steps,
                                  'feature_statistics':'checkpoint' if args.init else 'computed from input PLY'},
                  source_gaussians=len(raw),train_view_indices=train_indices,validation_view_indices=view_indices,
                  train_view_names=[str(getattr(c,'image_name',i)) for i,c in enumerate(cameras or [])],
                  validation_view_names=[str(getattr(c,'image_name',i)) for i,c in enumerate(val_cameras or [])],
                  bootstrap_validation_blocks=validation_indices,
                  bootstrap_validation_overlap=not bool(set(range(len(blocks)))-set(validation_indices)),
                  scope='scene-trained codec; held-out camera validation, NOT unseen-scene or final test evidence',
                  target='original full PLY rendered images; photographs are evaluation references only',
                  loss_design='mean multiview RGB MSE only during render; no parameter/projection auxiliary',
                  bootstrap_design=('isolated orthographic Gaussian response RGB MSE; shared center, random directions, '
                                    'source+detached-prediction footprint probes, black+white backgrounds; no scene occlusion'
                                    if args.bootstrap_objective == 'local-response' else
                                    'uniform SmoothL1 on normalized learned features; explicit XYZ excluded'),
                  bootstrap_objective_origin=('d74bf75 / 37e4d35 historical local-response implementation'
                                              if args.bootstrap_objective=='local-response' else 'normalized-feature SmoothL1'),
                  phase_transition='retain codec weights; clear Adam moments; set render_lr; position delivery unchanged',
                  mask_gradient='independent hard Gumbel keep/tier branches; zero-gate image gradient for q0; nested progressive prefixes for q1+; exact expected payload gradient',
                  allocation_deployment='fixed-seed ten categorical draws per source Gaussian; all q0 -> drop; otherwise positive mode, tied by probability then seeded random',
                  q0_shadow='all sampled q0 rows receive a conditional-positive-tier zero-gated splat; live codec context uses actual hard map',
                  budget='payload + XYZ + compressed tier-map proxy; beta is a Lagrange penalty, NOT a hard cap',
                  metadata='reliable bbox/tier syntax; joint charges compressed tier-map proxy but excludes packet JSON/bbox/model-ID framing',
                  position_accounting='render updates omit compressed-byte measurement (null); validation, joint and export measure actual bytes at the checkpoint compression level',
                  timing_scope='step_seconds excludes checkpoint/validation/plotting; codec_task_seconds and rate_accounting_seconds are wall-clock subranges, not CUDA kernel profiling',
                  clipping='none by default; any threshold is an explicit empirical hyperparameter')
    record.update(position_delivery=model.cfg.position_delivery,
                  prefix_mode=model.cfg.prefix_mode,
                  incremental_complex_symbols=[b-a for a,b in zip(model.cfg.rates[:-1],model.cfg.rates[1:])],
                  rates=list(model.cfg.rates),
                  layout_schedule=['mixed' if q is None else str(q) for q in schedule],
                  layout_schedule_note='one optimizer update per layout; mixed samples all positive tiers uniformly per Gaussian',
                  updates_per_full_layout_cycle=len(schedule),
                  tier_id_bits=max(1,(tier_count-1).bit_length()),
                  validation_noise=('paired full-slot noise across layouts' if model.cfg.prefix_mode == 'progressive'
                                    else 'independent fixed noise per layout'),
                  position_protocol=('XYZ learned from JSCC payload; no coordinate side stream'
                                     if model.cfg.position_delivery == 'learned' else
                                     'normalized XYZ for q>0 only; reliable side stream; no learned XYZ residual'),
                  comparison='same JSCC payload, NOT equal total rate when side stream is enabled',
                  position_net_bits_per_use=args.position_net_bits_per_use)
    if allocation_meter is not None:
        record.update(allocation_rate_normalizer=allocation_meter.normalizer,existence_prior_info=prior_info,
                      allocation_full_payload_symbols=model.cfg.rates[-1],
                      allocation_penalty_per_use=args.beta/allocation_meter.normalizer,
                      allocation_estimator_caveat='local straight-through gradients are biased; compressed XYZ/tier map has a measured but non-differentiable training proxy',
                      mask_only_steps=args.mask_only_steps,
                      joint_finetune_steps=args.joint_steps-args.mask_only_steps)
        print(f'Allocation penalty: beta={args.beta:g}; actual full-tier payload={model.cfg.rates[-1]}; '
              f'full-retention total uses/point (penalty denominator)={allocation_meter.normalizer:.6g}; '
              f'penalty per use/point={args.beta/allocation_meter.normalizer:.6g}.',flush=True)
    (out/'training.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(f'render_mse_v1: {args.channel} {args.snr:g} dB; rates={model.cfg.rates}; full scene={len(raw)}; '
          f'clip={args.clip_mode}; position={model.cfg.position_delivery}; '
          f'train/val views={len(cameras or [])}/{len(val_cameras or [])}',flush=True)
    print(f'Prefix mode: {model.cfg.prefix_mode}; incremental symbols={record["incremental_complex_symbols"]}',flush=True)
    print(f'Layout cycle: {record["layout_schedule"]}; {len(schedule)} optimizer updates per cycle. '
          'More tiers at the same step count mean fewer uniform updates per tier.',flush=True)

    def initialization_loss(pred, target):
        if args.bootstrap_objective == 'local-response':
            return local_response_loss(pred,target,geometry,model,args.local_response_views)
        start = 0 if model.cfg.position_delivery == 'learned' else 3
        return bootstrap_loss(pred[:,start:],target[:,start:]), {}

    @torch.no_grad()
    def validate_bootstrap(step):
        # This diagnostic is never substituted for render quality or used to
        # select the semantic codec. Keep it in a separate file/plot.
        with preserved_rng(device):
            seed_all(args.seed+9000)
            model.eval()
            values = []
            for tier in schedule:
                losses = []
                for i in validation_indices:
                    f = blocks[i].to(device)
                    q = hard_layout(ids[i].to(device),tier,0.,tier_count)
                    pred = model(f,f[:,:3],q,args.snr,args.channel)
                    losses.append(float(initialization_loss(pred,f)[0]))
                entry = {'layout':'mixed' if tier is None else str(tier),'loss':sum(losses)/len(losses),
                         'uniform_complex_symbols':None if tier is None else model.cfg.rates[tier]}
                if args.bootstrap_objective == 'feature':
                    entry['feature_loss'] = entry['loss']  # Existing consumers.
                values.append(entry)
            model.train()
            append_json(out/'bootstrap_validation.jsonl',{'step':step,'objective':args.bootstrap_objective,'layouts':values})
            return sum(v['loss'] for v in values)/len(values)

    def validation(step,phase):
        extra = None
        deployment_q = None
        if phase == 'joint':
            q,_ = record_allocation(out,step,mask,args.snr,model.cfg.rates,prior,seed=args.seed)
            deployment_q = q
            if prior is not None:
                ranked = prior_ranked_tiers(prior,q)
                extra = {'prior_ranked':[torch.where(gi>=0,ranked[gi.cpu().clamp_min(0)].to(gi.device),0) for gi in group_ids]}
        return validate_render(model,groups,group_ids,raw,geometry,val_cameras,reference,args.snr,
                               args.channel,args.validation_trials,args.seed,out,step,phase,
                               mask=mask if phase == 'joint' else None,white_background=args.white_background,beta=args.beta,
                               position_net_bits_per_use=args.position_net_bits_per_use,
                               position_meter=position_meter,allocation_meter=allocation_meter if phase == 'joint' else None,
                               extra_layouts=extra,mask_tiers=deployment_q)

    def save(suffix,phase,step):
        if phase == 'joint':
            save_joint(out,suffix,model,mask,fingerprint,step,record)
        else:
            save_checkpoint(out/f'codec{suffix}.pt',model,step,record)

    step, selections, last_phase = 0, {}, None
    # Record actual render quality of the initializer, before changing weights.
    initial_validation = validation(0,'initial') if needs_render else None
    if args.bootstrap_steps:
        validate_bootstrap(0)
        if initial_validation is not None:
            selections['bootstrap'] = {'step':0,'score':initial_validation['score'],
                                       'criterion':'mean_layout_source_mse'}
            save('_best_bootstrap','bootstrap',0)
    for phase,maximum in [('bootstrap',args.bootstrap_steps),('render',args.render_steps),('joint',args.joint_steps)]:
        if not maximum:
            continue
        last_phase = phase
        validate_every = (args.joint_validate_every or args.validate_every) if phase == 'joint' else args.validate_every
        for group in optimizer.param_groups:
            group['lr'] = args.lr if phase == 'bootstrap' else args.render_lr
        # Reset Adam moments across genuinely different objectives; preserve
        # moments across render -> joint, whose distortion is unchanged.
        if phase == 'render' and args.bootstrap_steps:
            optimizer.state.clear()
        best, patience_best, stale = float('inf'),float('inf'),0
        layout_updates = {label:0 for label in (['learned_mask'] if phase == 'joint' else record['layout_schedule'])}
        if phase != 'bootstrap':
            initial = initial_validation if phase == 'render' and step == 0 else validation(step,phase)
            best = patience_best = initial['score']
            selections[phase] = {'step':step,'score':best}
            save('_best_'+phase,phase,step)
        for local_step in range(1,maximum+1):
            started = time.perf_counter()
            step += 1
            optimizer.zero_grad(set_to_none=True)
            if mask_optimizer is not None:
                mask_optimizer.zero_grad(set_to_none=True)
            tier = schedule[(local_step-1)%len(schedule)]
            label = 'learned_mask' if phase == 'joint' else ('mixed' if tier is None else str(tier))
            layout_updates[label] += 1
            stats = {'layout':label, 'layout_updates_this_phase':dict(layout_updates),
                     'uniform_complex_symbols':None if tier is None or phase == 'joint' else model.cfg.rates[tier]}
            if phase == 'joint':
                stats.update(allocation_stage='allocation_only' if local_step <= args.mask_only_steps else 'joint_finetune',
                             allocation_rate_normalizer=allocation_meter.normalizer,
                             allocation_penalty_per_use=args.beta/allocation_meter.normalizer)
                if local_step == args.mask_only_steps+1:
                    print('Starting joint fine-tuning: codec and allocation now both update.',flush=True)
            if phase == 'bootstrap':
                selected = [training_indices[i] for i in torch.randint(len(training_indices),(args.blocks_per_batch,)).tolist()]
                f = pad_sequence([blocks[i] for i in selected],batch_first=True).to(device)
                gi = pad_sequence([ids[i] for i in selected],batch_first=True,padding_value=-1).to(device)
                q = hard_layout(gi,tier,args.drop,tier_count)
                if not (q>0).any():
                    q[gi>=0] = 1
                choices = torch.nn.functional.one_hot(q,tier_count).to(f)
                pred,_,_ = model.forward_tier_batches(f,f[...,:3],choices,args.snr,args.channel)
                loss,local_stats = initialization_loss(pred[q>0],f[q>0])
                stats.update(local_stats,bootstrap_objective=args.bootstrap_objective)
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite bootstrap loss; no optimizer step performed')
                loss.backward()
                stats['bootstrap_loss'] = float(loss.detach())
            else:
                view_ids = torch.randperm(len(cameras))[:args.views_per_step].tolist()
                if phase == 'render':
                    task = MultiViewRenderTask([cameras[i] for i in view_ids],reference,degree,args.white_background)
                    task_started = time.perf_counter()
                    qs = [hard_layout(gi,tier,args.drop,tier_count) for gi in group_ids]
                    if not any((q>0).any() for q in qs):
                        qs = [hard_layout(gi,1,0.,tier_count) for gi in group_ids]
                    loss, details = full_scene_step(model,list(zip(groups,qs)),geometry,args.snr,args.channel,
                                                    task,attr_weight=0.,mode=args.render_backward)
                    stats.update(details,**task.stats)
                    stats['codec_task_seconds'] = time.perf_counter()-task_started
                    rate_started = time.perf_counter()
                    stats['symbols_per_source_gaussian'] = sum(float(torch.tensor(model.cfg.rates,device=q.device)[q].sum()) for q in qs)/len(raw)
                    stats.update(training_position_cost(model.cfg,details['retained_gaussians'],len(raw),
                                 stats['symbols_per_source_gaussian']*len(raw),args.position_net_bits_per_use,
                                 allow_unmeasured=True))
                    stats.update(rate_accounting_seconds=time.perf_counter()-rate_started,
                                 position_compression_seconds=0.)
                else:
                    from .render_objective import MaskedMultiViewRenderTask
                    task = MaskedMultiViewRenderTask([cameras[i] for i in view_ids],reference,degree,
                                                     args.white_background)
                    loss,details = local_mask_step(model,mask,groups,group_ids,geometry,args.snr,args.channel,
                                                   task,beta=args.beta,rate_meter=allocation_meter,
                                                   mode=args.render_backward,
                                                   train_codec=local_step>args.mask_only_steps)
                    stats.update(details)
                    stats['layout'] = 'learned_mask'
                stats.update(image_mse=stats['render_loss'],training_view_indices=view_ids,
                             views_per_step=len(view_ids),render_backward=args.render_backward)
            norm,gradient_stats = clip_codec_gradients(model,args.clip_norm,args.clip_mode)
            before = {name:p.detach().clone() for name,p in model.named_parameters()}
            if phase == 'joint':
                mask_norm = torch.stack([p.grad.norm() for p in mask.parameters() if p.grad is not None]).norm()
                if not torch.isfinite(mask_norm):
                    raise RuntimeError('nonfinite mask gradient; no optimizer steps performed')
                stats['mask_grad_norm'] = float(mask_norm)
                mask_before = [p.detach().clone() for p in (mask.keep_logits, mask.logits)]
                stats.update(keep_lr=args.keep_lr, tier_lr=args.mask_lr, mask_adam_eps=args.mask_adam_eps)
                mask_optimizer.step()
                stats['mask_keep_update_norm'] = float((mask.keep_logits-mask_before[0]).detach().norm())
                stats['mask_tier_update_norm'] = float((mask.logits-mask_before[1]).detach().norm())
            if phase != 'joint' or local_step > args.mask_only_steps:
                optimizer.step()
            updates = update_stats(model,before)
            update_norm = math.sqrt(sum(v['update_norm']**2 for v in updates.values()))
            row = {'step':step,'phase_step':local_step,'phase':phase,'training_family':'render_mse_v1','objective':
                   (args.bootstrap_objective if phase == 'bootstrap' else 'render_mse_v1'),'loss':float(loss.detach()),
                   'snr':args.snr,'lr':optimizer.param_groups[0]['lr'],'grad_norm':float(norm),
                   'update_norm':update_norm,'updates':updates,'step_seconds':time.perf_counter()-started,
                   **stats,**gradient_stats}
            append_json(out/'loss.jsonl',row)
            if local_step == 1 or local_step%10 == 0:
                print(f'{phase} {local_step}/{maximum}: q={stats["layout"]}, symbols={stats["uniform_complex_symbols"]}, '
                      f'loss={row["loss"]:.6f}, grad={float(norm):.4g}, '
                      f'update={update_norm:.4g}, sec={row["step_seconds"]:.2f}, '
                      f'rate_sec={stats.get("rate_accounting_seconds",0.):.3f}',flush=True)
                if phase == 'joint':
                    print(f'  mask_grad={stats["mask_grad_norm"]:.4g}, codec_updated={stats["codec_updated"]}, '
                          f'image_mse={stats["render_loss"]:.6g}, rate_penalty={stats["rate_loss"]:.6g}, '
                          f'sampled_counts={stats["sampled_tier_counts"]}, '
                          f'shadow_q0={stats["sampled_q0_shadow_candidates"]}, '
                          f'image_grad_q0={stats["mask_image_grad_q0_norm"]:.4g}, '
                          f'image_grad_positive={stats["mask_image_grad_positive_norm"]:.4g}, '
                          f'measured_uses/G={stats["measured_allocation_uses_per_gaussian"]:.4g}',flush=True)
            if step%args.save_every == 0:
                save(f'_{step}',phase,step)
            allocation_boundary = phase == 'joint' and local_step == args.mask_only_steps
            if allocation_boundary:
                save('_end_allocation',phase,step)
                print('Saved matched codec_end_allocation.pt / route2_end_allocation.pt before joint fine-tuning.',flush=True)
            if local_step%validate_every == 0 or local_step == maximum or allocation_boundary:
                if phase == 'bootstrap':
                    validate_bootstrap(step)
                    if needs_render:
                        observed = validation(step,phase)
                        if observed['score'] < selections['bootstrap']['score']:
                            selections['bootstrap'] = {'step':step,'score':observed['score'],
                                                       'criterion':'mean_layout_source_mse'}
                            save('_best_bootstrap',phase,step)
                else:
                    score = validation(step,phase)['score']
                    # Best checkpoint tracks EVERY improvement; patience has
                    # its own tolerance and must not discard a better model.
                    if score < best:
                        best = score
                        selections[phase] = {'step':step,'score':best}
                        save('_best_'+phase,phase,step)
                    if score < patience_best-args.min_delta:
                        patience_best,stale = score,0
                    else:
                        stale += 1
                    if args.patience and stale >= args.patience:
                        print(f'{phase}: stopping after {stale} validation checks without sufficient MSE improvement.',flush=True)
                        break
                # Refresh figures at each check, so a running/interrupted job
                # already has length-quality curves in its own output folder.
                from .plots import safe_plot
                safe_plot('training',out)
        save('_end_'+phase,phase,step)
    # Final and best are deliberately different files; do not call the last
    # weights "best", silently restore them, or mismatch a codec/mask pair.
    save('',last_phase,step)
    (out/'selection.json').write_text(json.dumps({'best_by_phase':selections,'codec.pt':'last executed step; not necessarily best',
                                                'evaluation':'best_render or matched best_joint pair; final held-out test still required'},indent=2),encoding='utf-8')
    print(f'Saved last codec: {out/"codec.pt"}; render-selected checkpoints: {selections}',flush=True)
    from .plots import safe_plot
    safe_plot('training',out)
