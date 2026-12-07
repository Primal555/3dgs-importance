"""Fixed-energy symbol allocation and matched covariance receiver adaptation."""
import argparse
from copy import deepcopy
from hashlib import sha256
import gc
import json
import math
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import torch
from torch import nn

from .cli import seed_all
from .modular_experiment import json_write
from .progressive_attribute_channel import LayeredAttributeCodec, THREE_RATES, frozen_digest, load_semantic_slot, state_digest
from .progressive_attribute_evaluation import decode_cached, deliver_packet, layout_for, render_metrics
from .progressive_attribute_experiment import save
from .progressive_attribute_joint import cache_frozen_inputs, update, validation_batches
from .progressive_attribute_packet import export_packet, receive_packet
from .progressive_attribute_snr_check import endpoint_scene
from .progressive_covariance_receiver import coefficients
from .progressive_photo_transfer import read, stage
from .progressive_q2_proxy import archived_updates
from .progressive_receiver_trials import ALTERNATING_Q3, checkpoint, paired_results
from .render_validation import append_json


PATHS = ('awgn', 'finite_noiseless')
GAIN_ARMS = ('amplitude', 'combined')
FILTER_ARMS = ('covariance', 'combined')


def radial_scale(signal, gain, active):
    """Preserve each Morton block's segment energy. Reciprocal gains invert the map."""
    masked = signal.masked_fill(~active[..., None], 0.)
    scaled = masked * gain
    before = masked.square().sum((1, 2), keepdim=True)
    after = scaled.square().sum((1, 2), keepdim=True)
    factor = (before.clamp_min(1e-30) / after.clamp_min(1e-30)).sqrt()
    return scaled * factor


class ProtectedCodec(LayeredAttributeCodec):
    def __init__(self, base, arm, prior=None, snr=10.):
        if base.layer_config.rates != THREE_RATES or base.matcher or base.layer_config.q2_proxy_samples:
            raise ValueError('requires deterministic three-tier sender')
        super().__init__(base.semantic, base.layer_config)
        self.load_state_dict(base.state_dict())
        self.arm = arm
        # Higher-tier frozen encoders use the original sender-side decoder copies.
        self.sender_prefix = deepcopy(self.decoders[:2]).requires_grad_(False)
        self.path = None
        if arm not in (*GAIN_ARMS, 'covariance') or (arm in FILTER_ARMS and prior is None):
            raise ValueError('unknown arm or missing shared prior')
        if arm in GAIN_ARMS:
            self.logits = nn.ParameterList(nn.Parameter(torch.zeros(w//2)) for w in self.segment_widths)
        if arm in FILTER_ARMS:
            for tier, width in enumerate(self.prefix_widths[1:], 1):
                mean, _, matrix = coefficients(prior, width, 10**(-snr/10)/2, 'cpu')
                self.register_buffer(f'mean_{tier}', mean)
                self.register_buffer(f'filter_{tier}', matrix)
        self.eval().requires_grad_(False)

    def sender_advance(self, layer, *args, **kwargs):
        return self.advance(layer, *args, **kwargs, decoder=self.sender_prefix[layer-1])

    def gain(self, tier):
        return (math.log(2)*self.logits[tier-1].tanh()).exp()

    def transform_segments(self, signal, tiers, inverse):
        chunks = []
        for tier, (lo, hi) in enumerate(zip(self.prefix_widths, self.prefix_widths[1:]), 1):
            if lo >= signal.shape[-1]:
                break
            gain = self.gain(tier).repeat_interleave(2)
            chunks.append(radial_scale(signal[..., lo:hi], gain.reciprocal() if inverse else gain, tiers >= tier))
        return torch.cat(chunks, -1) if chunks else signal

    def encode(self, y, q, snr, **kwargs):
        signal, scales = super().encode(y, q, snr, **kwargs)
        if self.arm in GAIN_ARMS:
            signal = self.transform_segments(signal, q, False)
        return signal, scales

    def receive(self, received, scales, q, xyz, snr, **kwargs):
        if self.arm in FILTER_ARMS and self.path not in PATHS:
            raise ValueError('receiver needs its local physical channel condition')
        if self.arm in FILTER_ARMS and self.path == 'awgn':
            filtered = torch.zeros_like(received)
            for tier, width in enumerate(self.prefix_widths[1:], 1):
                mask = q == tier
                if width <= received.shape[-1] and mask.any():
                    mean = getattr(self, f'mean_{tier}')
                    values = received[..., :width][mask]
                    filtered[..., :width][mask] = (values-mean) @ getattr(self, f'filter_{tier}') + mean
            received = filtered
        if self.arm in GAIN_ARMS:
            received = self.transform_segments(received, q, True)
        return super().receive(received, scales, q, xyz, snr, **kwargs)

    def optimizer(self, tier, lr):
        self.eval().requires_grad_(False)
        decoder = self.decoders[tier-1].train().requires_grad_(True)
        groups = [dict(params=decoder.parameters(), lr=lr)]
        if self.arm in GAIN_ARMS:
            groups.append(dict(params=[self.logits[tier-1].requires_grad_(True)], lr=1e-3))
        return torch.optim.Adam(groups)


@torch.no_grad()
def monitor(model, scene, cached, cfg, tier):
    q = layout_for(scene, tier, cfg.seed, layers=3)
    rows = []
    for path in ('finite_noiseless', 'awgn'):
        model.path = path
        for i in range(1 if path == 'finite_noiseless' else cfg.trials):
            seed = cfg.seed+1000+i
            raw, _ = decode_cached(model, scene, cached, q, cfg.snr, seed, noiseless=path=='finite_noiseless')
            metrics = render_metrics(raw, model, scene, scene.val_cameras, None)
            rows.append(dict(path=path, seed=seed, **metrics))
    return rows


@torch.no_grad()
def check_wire(model, scene, fixed, cfg, tier):
    q = (scene.group_ids[0] >= 0).long().cuda()*tier
    y = fixed[0][0].cuda()
    old, scales = LayeredAttributeCodec.encode(model,y,q,cfg.snr)
    wire, delivered_scales = model.encode(y,q,cfg.snr)
    assert torch.equal(delivered_scales,scales)
    restored = model.transform_segments(wire,q,True) if model.arm in GAIN_ARMS else wire
    torch.testing.assert_close(restored,old,rtol=2e-6,atol=2e-6)
    errors = []
    for lo,hi in zip(model.prefix_widths[:tier],model.prefix_widths[1:tier+1]):
        initial = old[...,lo:hi].square().sum((1,2))
        transmitted = wire[...,lo:hi].square().sum((1,2))
        torch.testing.assert_close(initial,transmitted,rtol=2e-6,atol=1e-6)
        errors.append(float(((initial-transmitted).abs()/initial.clamp_min(1e-20)).max()))
    return dict(blocks=len(q),relative_energy_errors=errors,clean_inverse_error=float((restored-old).abs().max()))


@torch.no_grad()
def training_wire_moments(model, scenes, fixed, snr):
    """Cache per-block sums and Gram matrices of the original, frozen sender."""
    device = next(model.parameters()).device
    bank = []
    for name, scene in scenes.items():
        sums, grams, count = [], [], 0
        for ids, (latent, _) in zip(scene.group_ids, fixed[name], strict=True):
            active = (ids >= 0).to(device)
            code, _ = LayeredAttributeCodec.encode(model, latent.to(device), 3*active.long(), snr)
            code = code.masked_fill(~active[..., None], 0.).double()
            sums.append(code.sum(1))
            grams.append(code.transpose(1, 2) @ code)
            count += int((ids >= 0).sum())
        bank.append((torch.cat(sums), torch.cat(grams), count))
    return bank


@torch.no_grad()
def refresh_filter(model, bank, tier, snr):
    """Fit the current shaped prefix exactly, with equal weight per training scene."""
    width = model.prefix_widths[tier]
    means, seconds = [], []
    gains = [model.gain(i).repeat_interleave(2).double() for i in range(1, tier+1)]
    for sums, grams, count in bank:
        total = sums.new_zeros(width)
        second = sums.new_zeros(width, width)
        for block_sum, gram in zip(sums.split(256), grams.split(256), strict=True):
            gram = gram[:, :width, :width]
            energies = gram.diagonal(dim1=1, dim2=2)
            factors = []
            for i, gain in enumerate(gains):
                energy = energies[:, model.prefix_widths[i]:model.prefix_widths[i+1]]
                # This is the norm correction used by radial_scale for this block/segment.
                factor = (energy.sum(1).clamp_min(1e-30) /
                          (energy * gain.square()).sum(1).clamp_min(1e-30)).sqrt()
                factors.append(factor[:, None] * gain)
            scale = torch.cat(factors, dim=1)
            total += (block_sum[:, :width] * scale).sum(0)
            second += (gram * scale[:, None, :] * scale[:, :, None]).sum(0)
        means.append(total/count)
        seconds.append(second/count)
    mean = torch.stack(means).mean(0)
    covariance = torch.stack(seconds).mean(0) - torch.outer(mean, mean)
    mu, _, filt = coefficients(dict(mean=mean, covariance=covariance), width, 10**(-snr/10)/2, mean.device)
    getattr(model, f'mean_{tier}').copy_(mu)
    getattr(model, f'filter_{tier}').copy_(filt)


def fixed_stage_digest(model, tier):
    if model.arm != 'combined':
        return frozen_digest(model)
    mutable = {name for name, p in model.named_parameters() if p.requires_grad}
    mutable.update(('neighbor_enabled', f'mean_{tier}', f'filter_{tier}'))
    return state_digest({name: t for name, t in model.state_dict().items() if name not in mutable})


def train(model, parent, cfg, plan, history, out):
    teacher, _ = load_semantic_slot(parent['semantic_slot']['checkpoint'])
    if state_digest(teacher.state_dict()) != parent['local_response']['teacher_state_sha256']:
        raise ValueError('response teacher identity mismatch')
    teacher.cuda().eval().requires_grad_(False)
    scenes, fixed, views = {}, {}, {}
    for spec in parent['selected_scenes']:
        if spec['role'] == 'train':
            scene = endpoint_scene(spec, parent, model, out, stream_images=True)
            name = scene.name
            scenes[name] = scene
            fixed[name] = cache_frozen_inputs(model, scene, teacher)
            views[name] = {str(c.image_name):c for c in scene.cameras}
    latest = out/'checkpoints/latest.pt'
    saved = checkpoint(out,'latest') if latest.exists() else None
    start = saved['progress']['step'] if saved else 0
    if saved:
        if saved['plan'] != plan:
            raise ValueError('resume plan mismatch')
        model.load_state_dict(saved['state'])
    log = out/'loss.jsonl'
    if log.exists():
        lines = log.read_bytes().splitlines(keepends=True)
        if len(lines) < start:
            raise ValueError('checkpoint ahead of loss log')
        if len(lines) > start:
            tmp = log.with_suffix('.tmp')
            tmp.write_bytes(b''.join(lines[:start]))
            tmp.replace(log)
    supervision = dict(parent['attribute_supervision'], semantic_anchor_weight=0.)
    bank = training_wire_moments(model, scenes, fixed, cfg.snr) if model.arm == 'combined' else None
    for tier in (1, 2, 3):
        offset = (tier-1)*500
        if start >= offset+500:
            continue
        adam = model.optimizer(tier, plan['decoder_lr'])
        if start > offset:
            adam.load_state_dict(saved['optimizer'])
        if bank is not None:
            previous = getattr(model, f'filter_{tier}').clone()
            refresh_filter(model, bank, tier, cfg.snr)
            if tier == 1 and start == 0:
                torch.testing.assert_close(model.filter_1, previous, atol=1e-5, rtol=1e-5)
        digest = fixed_stage_digest(model, tier)
        for i in range(max(offset,start),offset+500):
            row = history[i//2]
            name = row['scene']
            path = PATHS[i%2]
            model.path = path
            model.decoders[tier-1].train()
            torch.manual_seed(cfg.seed+2000003+i//2)
            adam.zero_grad(set_to_none=True)
            loss, metrics = update(model, scenes[name], tier, row['reference_update'],
                [views[name][v] for v in row['views']], cfg, path=path, supervision=supervision,
                teacher=teacher, render_weights=parent['render_weights'], response_weight=parent['local_response']['weight'],
                response_seed=cfg.seed+900001*row['reference_update'], frozen_inputs=fixed[name])
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                  float('inf'), error_if_nonfinite=True)
            details = {}
            if model.arm in GAIN_ARMS:
                param = model.logits[tier-1]
                if path == 'finite_noiseless':
                    param.grad = None  # The exact inverse cancels the clean gain gradient.
                else:
                    details['gain_gradient_norm'] = float(param.grad.norm())
            adam.step()
            step = i+1
            if bank is not None and path == 'awgn':
                before_fit = getattr(model, f'filter_{tier}').clone()
                refresh_filter(model, bank, tier, cfg.snr)
                details['filter_update_norm'] = float((getattr(model, f'filter_{tier}')-before_fit).norm())
            if model.arm in GAIN_ARMS:
                details['amplitude'] = model.gain(tier).detach().cpu().tolist()
            append_json(log, dict(step=step, tier=tier, path=path, scene=name, loss=loss,
                views=row['views'], seed=cfg.seed+2000003+i//2, grad_norm=float(norm), **details, **metrics))
            if step == 1 or step%10 == 0:
                print(f'{model.arm} {step}/1500 q{tier} {path} {name} loss={loss:.8f}', flush=True)
            if step%250 == 0:
                if fixed_stage_digest(model, tier) != digest:
                    raise ValueError('frozen parameters changed')
                report = {n:monitor(model, s, validation_batches(model,s,fixed[n]), cfg,tier)
                          for n,s in scenes.items()}
                json_write(out/'validation'/f'{step}.json',report)
            if step==1 or step%250==0:
                json_write(out/'wire_checks'/f'{step}.json',
                           {n:check_wire(model,s,fixed[n],cfg,tier) for n,s in scenes.items()})
            if step%50 == 0:
                save(latest, model, adam, dict(step=step), plan, supervision['scales'])
    save(out/'checkpoints/final.pt', model, None, dict(step=1500), plan, supervision['scales'])


@torch.no_grad()
def final_test(model, run, parent, cfg, plan, out, scratch):
    archive_run = Path(plan['parent_run'])
    summary = {}
    for spec in parent['selected_scenes']:
        name = spec['name']
        scene = endpoint_scene(spec, parent, model, out, stream_images=True)
        cached = validation_batches(model, scene, cache_frozen_inputs(model, scene, None))
        summary[name] = {}
        for tier in (1,2,3):
            q = layout_for(scene,tier,cfg.seed,layers=3)
            hist = ((run/'evaluation/test') if tier==3 else (archive_run/'evaluation/final'))/name/'summary.json'
            archive = read(hist)
            ref_id = next(r['codec_id'] for r in archive['rows'] if r['layer']==tier)
            finite = None
            rows = []
            for path in ('finite_noiseless','awgn'):
                model.path = path
                for trial in range(1 if path=='finite_noiseless' else cfg.trials):
                    folder = out/'test'/name/f'q{tier}'/path/str(trial)
                    result = folder/'result.json'
                    seed = cfg.seed+1000+trial
                    if path=='awgn' and result.exists():
                        rows.append(read(result))
                        continue
                    folder.mkdir(parents=True,exist_ok=True)
                    with TemporaryDirectory(dir=scratch) as tmp:
                        sender, receiver = Path(tmp)/'sender', Path(tmp)/'receiver'
                        measured,cost = export_packet(model,scene,cached,q,cfg.snr,seed,sender,
                                                      noiseless=path=='finite_noiseless')
                        raw = receive_packet(model,sender)
                        if path=='finite_noiseless':
                            finite = raw
                        metrics = render_metrics(raw,model,scene,scene.test_cameras,None,
                            extra_references={'versus_finite':finite} if path=='awgn' else None)
                        row = dict(scene=name,scope='test',layer=tier,path=path,trial=trial,seed=seed,
                                   snr_db=cfg.snr,codec_id=model.identity(),packet_measured=measured,accounting=cost,**metrics)
                        if path=='awgn':
                            row['actual_delivery'] = deliver_packet(model,sender,receiver,folder,raw,cost,metrics,cfg,trial)
                    json_write(result,row)
                    rows.append(row)
            summary[name][tier] = paired_results(rows,archive,dict(tier=tier,evaluation=vars(cfg),control_codec_id=ref_id),
                                                  name,parent['scene_records'][name]['test_view_names'])
            previous = read(Path(plan['reference'])/name/f'q{tier}'/'summary.json')
            delivered = [r for r in rows if r['path']=='awgn' and r['actual_delivery']['status']=='success']
            if len(delivered)==previous['successes']==cfg.trials:
                means = {k:fmean(r[k] for r in delivered) for k in ('source_psnr','photo_psnr','versus_finite_mse')}
                modes = ['baseline','covariance'] if model.arm in FILTER_ARMS else ['baseline']
                summary[name][tier]['delivered_change'] = {
                    mode:{k:value-previous['means'][mode][k] for k,value in means.items()} for mode in modes}
            json_write(out/'paired.json',summary)
        del scene,cached
        gc.collect()
    json_write(out/'complete.json',dict(step=1500,codec_id=model.identity()))


def main(args):
    run,out = args.run.resolve(),args.out.resolve()
    if run.is_relative_to(out) or out.is_relative_to(run):
        raise ValueError('separate run and output required')
    pl,end = read(run/'plan.json'),read(run/'complete.json')
    if (pl['arm'],end['step']) != (ALTERNATING_Q3,500):
        raise ValueError('expected completed 500-step shallow alternating q3')
    parent_run = Path(pl['source_run'])
    base,parent,_ = stage(parent_run,'mixed')
    base.load_state_dict(checkpoint(run,'final')['state'])
    if base.identity()!=end['codec_id']:
        raise ValueError('source checkpoint mismatch')
    cfg = argparse.Namespace(**pl['evaluation'])
    seed_all(cfg.seed)
    torch.set_num_threads(cfg.cpu_threads)
    meta = read(args.reference/'plan.json')
    if (meta['codec_id'] != end['codec_id'] or meta['fit_scenes'] != ['truck','playroom']
            or meta['snr_db'] != cfg.snr or meta['trials'] != cfg.trials):
        raise ValueError('historical receiver reference differs')
    prior_file = args.reference/'prior.pt'
    prior = torch.load(prior_file,map_location='cpu',weights_only=True) if args.arm in FILTER_ARMS else None
    model = ProtectedCodec(base,args.arm,prior,cfg.snr).cuda()
    del base
    specs = [s for s in parent['selected_scenes'] if s['role']=='train']
    history = []
    for tier in (1,2,3):
        phase = next(p for p in parent['alternating_schedule'] if p['name']==f'q{tier}_pass_2')
        rows = archived_updates(parent_run,phase,cfg,specs,tier=tier)
        if len(rows)!=250:
            raise ValueError('expected 250 paired views per tier')
        history.extend(rows)
    plan = dict(version='progressive_symbol_protection_v1',arm=args.arm,source=str(run),source_id=end['codec_id'],
                parent_run=str(parent_run),decoder_lr=pl['lr'],gain_lr=1e-3 if args.arm in GAIN_ARMS else None,
                reference=str(args.reference.resolve()),prior_sha256=sha256(prior_file.read_bytes()).hexdigest() if prior else None,
                updates_per_tier=500, conditions=list(PATHS),evaluation=vars(cfg),cost_protocol=pl['cost_protocol'],
                schedule_sha256=sha256(json.dumps([(r['reference_update'],r['scene'],r['views']) for r in history]).encode()).hexdigest())
    if args.arm == 'combined':
        plan['receiver_order'] = ['covariance_filter_on_awgn', 'inverse_segment_amplitude', 'channel_decoder']
        plan['filter_fit'] = 'all active clean transmitted training codewords, equal scene mass, refit after each gain update; no gradient through fit'
    if out.exists() and read(out/'plan.json')!=plan:
        raise ValueError('existing output has a different plan')
    json_write(out/'plan.json',plan)
    if (out/'complete.json').exists():
        return
    if not (out/'checkpoints/final.pt').exists():
        train(model,parent,cfg,plan,history,out)
    if args.train_only:
        return
    model.load_state_dict(checkpoint(out,'final')['state'])
    model.eval().requires_grad_(False)
    final_test(model,run,parent,cfg,plan,out,args.scratch)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--arm',choices=('amplitude','covariance','combined'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--scratch',type=Path,default=Path('/tmp'))
    parser.add_argument('--train-only',action='store_true')
    args = parser.parse_args()
    main(args)
