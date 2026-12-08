"""Train explicit symbol recovery, then adapt the original progressive receiver."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import fmean

import torch
from torch import nn

from .cli import device_for, seed_all
from .modular_experiment import json_write
from .multiscene import manifest
from .progressive_attribute_channel import LayeredAttributeCodec, load_semantic_slot, sender_batches, state_digest
from .progressive_attribute_evaluation import assess, layout_for
from .progressive_attribute_experiment import save
from .progressive_attribute_joint import cache_frozen_inputs, update, validation_batches
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .progressive_photo_transfer import read
from .progressive_segment_noise_check import encode_batches
from .refinement_views import RefinementViewCycle
from .render_validation import append_json


TIERS = (1, 2, 3)
PATHS = ('awgn', 'finite_noiseless')
FAMILY = 'progressive_wire_restoration_v1'


class RestoredReceiver(LayeredAttributeCodec):
    def __init__(self, baseline):
        config = baseline.layer_config
        if (tuple(config.rates) != (0, 8, 24, 48) or baseline.matcher is not None
                or baseline.symbol_power is not None or config.q2_proxy_samples
                or baseline.q1_receiver is not None):
            raise ValueError('expected the original deterministic private128 sender')
        super().__init__(deepcopy(baseline.semantic), config)
        self.load_state_dict(baseline.state_dict())
        self.sender_prefix = deepcopy(self.decoders[:2])
        self.wire_restorers = nn.ModuleList()
        for tier, width in enumerate(self.segment_widths, 1):
            final = nn.Linear(64, width)
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
            self.wire_restorers.append(nn.Sequential(
                nn.Linear(self.prefix_widths[tier]+tier+1, 64), nn.SiLU(), final))
        self.path = None
        self.eval().requires_grad_(False)

    def sender_advance(self, layer, *args, **kwargs):
        return self.advance(layer, *args, **kwargs, decoder=self.sender_prefix[layer-1])

    def restore_segment(self, received, scales, tier, noise_std):
        lo, hi = self.prefix_widths[tier-1:tier+1]
        side = scales[:, None, :tier].log2().expand(-1, received.shape[1], -1)
        noise = received.new_full((*received.shape[:-1], 1), noise_std)
        features = torch.cat((received[..., :hi], side, noise), -1)
        return received[..., lo:hi] + noise_std*self.wire_restorers[tier-1](features)

    def restore(self, received, scales, q, noise_std, *, xyz=None):
        if noise_std == 0.:
            return received
        parts = []
        for tier in range(1, scales.shape[1]+1):
            segment = self.restore_segment(received, scales, tier, noise_std)
            parts.append(segment.masked_fill((q < tier)[..., None], 0.))
        return torch.cat(parts, -1)

    def receive(self, received, scales, q, xyz, snr, **kwargs):
        if self.path not in PATHS:
            raise ValueError('set the receiver physical path before decoding')
        noise_std = 0. if self.path == 'finite_noiseless' else (10**(-snr/10)/2)**.5
        restored = self.restore(received, scales, q, noise_std, xyz=xyz)
        return super().receive(restored, scales, q, xyz, snr, **kwargs)

    def optimizer(self, phase, tier, lr):
        self.eval().requires_grad_(False)
        layer = (self.wire_restorers if phase == 'symbols' else self.decoders)[tier-1]
        return torch.optim.Adam(layer.train().requires_grad_(True).parameters(), lr=lr)


def prefix_batch(batch, tier, widths, device):
    signal, scales, q, xyz = batch
    return (signal[..., :widths[tier]].to(device), scales[:, :tier].to(device),
            (q > 0).to(device).long()*tier, xyz.to(device))


@torch.no_grad()
def verify_sender(model, baseline, scene, cached, encoded, snr):
    device = next(model.parameters()).device
    y = cached[0][..., 59:].to(device)
    baseline.set_scene_geometry(scene.geometry)
    model.set_scene_geometry(scene.geometry)
    for tier in TIERS:
        original, scales, q, xyz = prefix_batch(encoded[0], tier, model.prefix_widths, device)
        for codec in (baseline, model):
            now, gains = codec.encode(y, q, snr, xyz=xyz)
            torch.testing.assert_close(now, original, atol=0., rtol=0.)
            torch.testing.assert_close(gains, scales, atol=0., rtol=0.)


def symbol_update(model, wire, tier, settings, seed):
    device = next(model.parameters()).device
    signal, scales, q, _ = prefix_batch(wire, tier, model.prefix_widths, device)
    lo, hi = model.prefix_widths[tier-1:tier+1]
    generator = torch.Generator(device=device).manual_seed(seed)
    received = model.transmit(signal, settings.snr, generator=generator)
    noise_std = (10**(-settings.snr/10)/2)**.5
    restored = model.restore_segment(received, scales, tier, noise_std)
    target = signal[q > 0][:, lo:hi]
    loss = (restored[q > 0]-target).square().mean()
    before = (received[q > 0][:, lo:hi]-target).square().mean()
    loss.backward()
    return float(loss.detach()), dict(symbol_mse=float(loss.detach()), uncorrected_symbol_mse=float(before))


def render_update(model, scene, fixed, wires, cameras, tier, path, settings, parent, teacher, step):
    model.path = path

    def channel_forward(features, y, q, snr, *, noiseless, first_block, q2_proxy):
        signal, scales, saved_q, xyz = prefix_batch(wires[first_block], tier, model.prefix_widths, features.device)
        if q2_proxy is not None or not torch.equal(q, saved_q):
            raise ValueError('cached wire layout differs from the training visit')
        generator = torch.Generator(device=features.device).manual_seed(settings.seed+step*1000003+first_block)
        received = model.transmit(signal, snr, noiseless=noiseless, generator=generator)
        recovered, _ = model.receive(received, scales, q, xyz, snr)
        return model.semantic.decode(recovered, q > 0, xyz), recovered, {}

    local = parent['local_response']
    return update(model, scene, tier, step, cameras, settings, path=path,
                  supervision=parent['attribute_supervision'], teacher=teacher,
                  render_weights=parent['render_weights'], response_weight=local['weight'],
                  response_seed=settings.seed+900001*step, frozen_inputs=fixed, channel_forward=channel_forward)


@torch.no_grad()
def wire_metrics(model, encoded, settings, tiers=TIERS):
    device = next(model.parameters()).device
    rows = {}
    sigma = (10**(-settings.snr/10)/2)**.5
    for tier in tiers:
        result = []
        for trial in range(settings.trials):
            generator = torch.Generator(device=device).manual_seed(settings.seed+1000+trial)
            before = after = count = 0
            for batch in encoded:
                signal, scales, q, _ = prefix_batch(batch, tier, model.prefix_widths, device)
                received = model.transmit(signal, settings.snr, generator=generator)
                restored = model.restore(received, scales, q, sigma)
                before += float((received-signal)[q > 0].square().sum())
                after += float((restored-signal)[q > 0].square().sum())
                count += signal[q > 0].numel()
            result.append(dict(trial=trial, uncorrected_mse=before/count, restored_mse=after/count))
        rows[str(tier)] = result
    return rows


def evaluation(model, scene, cached, settings, root, *, scope, tiers, actual):
    rows = []
    for path in PATHS:
        if isinstance(model, RestoredReceiver):
            model.path = path
        rows.extend(assess(model, scene, cached, settings, root/path, scope=scope,
                           layers=tiers, actual=actual and path == 'awgn', paths=(path,)))
    return rows


def paired_results(baseline, restored):
    keys = ('layer', 'path', 'trial', 'seed')
    if len(baseline) != len(restored):
        raise ValueError('incomplete paired evaluation')
    pairs = list(zip(baseline, restored, strict=True))
    for a, b in pairs:
        if (any(a[k] != b[k] for k in keys) or [v['view'] for v in a['views']] != [v['view'] for v in b['views']]
                or a['packet_measured']['payload_complex_symbols'] != b['packet_measured']['payload_complex_symbols']):
            raise ValueError('validation pairs differ in layout, seed, views or symbol count')
    result = {}
    for tier in TIERS:
        paths = {}
        for path in PATHS:
            selected = [(a, b) for a, b in pairs if a['layer'] == tier and a['path'] == path]
            values = ('source_psnr', 'photo_psnr')
            metrics = {k: dict(baseline=fmean(a[k] for a, _ in selected),
                               restored=fmean(b[k] for _, b in selected),
                               delta=fmean(b[k]-a[k] for a, b in selected)) for k in values}
            actual = [(a['actual_delivery'], b['actual_delivery']) for a, b in selected if 'actual_delivery' in a]
            delivered = [pair for pair in actual if all(d['status'] == 'success' for d in pair)]
            paths[path] = dict(metrics=metrics,
                               paired_channel_uses=[[a['accounting']['total_channel_uses'],
                                                     b['accounting']['total_channel_uses']] for a, b in selected],
                               actual=dict(attempts=len(actual),
                                           successes=[sum(p[i]['status'] == 'success' for p in actual) for i in (0, 1)],
                                           paired_successes=len(delivered),
                                           paired_photo_delta=fmean(b['metrics']['photo_psnr']-a['metrics']['photo_psnr']
                                                                    for a, b in delivered) if delivered else None))
        paths['noise_gap'] = {key: {arm: paths['finite_noiseless']['metrics'][key][arm]
                                   - paths['awgn']['metrics'][key][arm]
                                   for arm in ('baseline', 'restored', 'delta')}
                              for key in ('source_psnr', 'photo_psnr')}
        result[str(tier)] = paths
    return result


def run(args):
    source, out = args.run.resolve(), args.out.resolve()
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('use an independent output directory')
    baseline, parent, settings, identity = load_endpoint(source)
    if read(source/'complete.json')['step'] != 4400 or not parent.get('clean_photo_supervision'):
        raise ValueError('expected the final 4400-step photo-branch endpoint')
    device = device_for(args.device)
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    model = RestoredReceiver(baseline)
    lookup = {scene['name']: scene for scene in manifest(args.manifest)}
    specs = [dict(item, **{key: lookup[item['name']][key] for key in ('source', 'ply')})
             for item in parent['selected_scenes']]
    for item in specs:
        if lookup[item['name']]['role'] != item['role'] or any(
                not Path(item[key]).exists() for key in ('source', 'ply')):
            raise ValueError(f"invalid scene mapping for {item['name']}")
    settings.digital_python = str(args.digital_python.resolve())
    if not Path(settings.digital_python).is_file():
        raise FileNotFoundError(settings.digital_python)
    settings.lpips = settings.record_symbol_diagnostics = settings.grouped_attribute_supervision = False
    train = [s['name'] for s in specs if s['role'] == 'train']
    if not train or args.symbol_steps_per_tier % len(train) or args.render_steps_per_path % len(train):
        raise ValueError('step counts must be divisible by the number of training scenes')
    phases = [('symbols', q, args.symbol_steps_per_tier) for q in TIERS]
    phases += [('render', q, 2*args.render_steps_per_path) for q in TIERS]
    plan = dict(version=FAMILY, source_run=str(source), source_codec_id=identity, source_step=4400,
                semantic_checkpoint=str(args.semantic_checkpoint.resolve()),
                phases=[list(p) for p in phases], evaluation=vars(settings), selected_scenes=specs,
                symbol_lr=args.symbol_lr, render_lr=parent['lr'], symbol_batch_blocks=args.symbol_batch_blocks,
                symbol_target='normalized transmitted symbols of the frozen sender',
                render_weights=parent['render_weights'], cost_protocol=parent['cost_protocol'],
                render_paths=list(PATHS), actual_delivery='paired final test with original digital side protocol')
    if args.smoke:
        if out.exists():
            raise FileExistsError(out)
    elif args.resume:
        if read(out/'plan.json') != plan:
            raise ValueError('resume plan differs from existing run')
        if (out/'complete.json').exists():
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
    json_write(out/'plan.json', plan)
    baseline.to(device).eval().requires_grad_(False)
    model.to(device)
    teacher, _ = load_semantic_slot(Path(args.semantic_checkpoint))
    if state_digest(teacher.state_dict()) != parent['local_response']['teacher_state_sha256']:
        raise ValueError('local response teacher differs from the source experiment')
    teacher.to(device).eval().requires_grad_(False)
    log = out/'loss.jsonl'
    latest = out/'checkpoints/latest.pt'
    saved = torch.load(latest, map_location='cpu', weights_only=True) if args.resume and latest.exists() else None
    progress = dict(phase=0, phase_step=0, step=0, cycles={})
    if saved:
        if saved['plan'] != plan:
            raise ValueError('resume checkpoint differs from the current plan')
        model.load_state_dict(saved['state'], strict=True)
        progress = saved['progress']
    if args.resume and log.is_file():
        rows = [line for line in log.read_text(encoding='utf-8').splitlines() if line]
        if len(rows) < progress['step']:
            raise ValueError('training log is shorter than the checkpoint')
        if len(rows) != progress['step']:
            temporary = log.with_suffix('.tmp')
            temporary.write_text(''.join(line+'\n' for line in rows[:progress['step']]), encoding='utf-8')
            temporary.replace(log)
        if rows and progress['step'] and json.loads(rows[progress['step']-1])['step'] != progress['step']:
            raise ValueError('training log and checkpoint have different step numbers')
    scenes, cached, wires = {}, {}, {}
    for item in [s for s in specs if s['role'] == 'train'][:1 if args.smoke else len(train)]:
        name = item['name']
        scene = endpoint_scene(item, parent, baseline, out, stream_images=True)
        if hasattr(scene.reference, 'max_cache_bytes'):
            scene.reference.max_cache_bytes = 128 * 1024**2
        scenes[name] = scene
        fixed = cached[name] = cache_frozen_inputs(baseline, scene, teacher)
        batches = validation_batches(baseline, scene, fixed)
        layout = layout_for(scene, 3, settings.seed, layers=3)
        encoded = encode_batches(baseline, scene, batches, layout, settings.snr)
        verify_sender(model, baseline, scene, batches, encoded, settings.snr)
        wires[name] = {first: data for data, _, first, _ in sender_batches(encoded, layout)}
        print(f'{name}: cached {len(encoded)} fixed sender batches; all three prefixes verified', flush=True)
    if args.smoke:
        name = train[0]
        optimizer = model.optimizer('symbols', 1, args.symbol_lr)
        loss, _ = symbol_update(model, wires[name][0], 1, settings, settings.seed)
        optimizer.step()
        optimizer = model.optimizer('render', 1, parent['lr'])
        loss_render, _ = render_update(model, scenes[name], cached[name], wires[name], scenes[name].cameras[:1],
                                       1, 'awgn', settings, parent, teacher, 1)
        optimizer.step()
        json_write(out/'complete.json', dict(status='smoke_passed', symbol_loss=loss, render_loss=loss_render))
        print(f'smoke_passed symbol={loss:.7g} render={loss_render:.7g}', flush=True)
        return
    for index in range(progress['phase'], len(phases)):
        phase, tier, steps = phases[index]
        optimizer = model.optimizer(phase, tier, args.symbol_lr if phase == 'symbols' else parent['lr'])
        if saved:
            if progress['phase_step']:
                optimizer.load_state_dict(saved['optimizer'])
            saved = None
        phase_step = progress['phase_step']
        cycles = {name: RefinementViewCycle([str(c.image_name) for c in scene.cameras], settings.seed, name, tier,
                                            progress['cycles'].get(name)) for name, scene in scenes.items()}
        print(f'{phase} q{tier}: {phase_step}/{steps}', flush=True)
        for i in range(phase_step, steps):
            name = train[(i//len(PATHS) if phase == 'render' else i) % len(train)]
            scene = scenes[name]
            global_step = progress['step']+1
            optimizer.zero_grad(set_to_none=True)
            if phase == 'symbols':
                options = list(wires[name].values())
                seed = settings.seed+1000003*global_step
                rng = torch.Generator().manual_seed(seed)
                batch = options[int(torch.randint(len(options), (), generator=rng))]
                indices = torch.randperm(len(batch[2]), generator=rng)[:args.symbol_batch_blocks]
                loss, metrics = symbol_update(model, tuple(x[indices] for x in batch), tier, settings, seed)
                path = 'awgn'
            else:
                path = PATHS[i % len(PATHS)]
                cameras = [scene.cameras[n] for n in cycles[name].next(settings.views_per_step)]
                loss, metrics = render_update(model, scene, cached[name], wires[name], cameras,
                                              tier, path, settings, parent, teacher, global_step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            progress.update(step=global_step, phase_step=i+1)
            append_json(log, dict(step=global_step, stage=phase, stage_step=i+1, tier=tier,
                                  scene=name, path=path, loss=loss, **metrics))
            if i == phase_step or (i+1) % 25 == 0 or i+1 == steps:
                if phase == 'render':
                    progress['cycles'] = {name: c.state_dict() for name, c in cycles.items()}
                save(latest, model, optimizer, progress, plan, {})
                print(f'{phase} q{tier} {i+1}/{steps}: {name} {path} loss={loss:.7g}', flush=True)
        save(out/f'checkpoints/{phase}_q{tier}.pt', model, optimizer, progress, plan, {})
        if phase == 'symbols' and tier == 3:
            for name in train:
                json_write(out/'symbols'/f'{name}.json', wire_metrics(model, wires[name].values(), settings))
        if phase == 'render':
            for name in train:
                batches = validation_batches(baseline, scenes[name], cached[name])
                verify_sender(model, baseline, scenes[name], batches, list(wires[name].values()), settings.snr)
                evaluation(model, scenes[name], batches, settings, out/'evaluation'/f'render_q{tier}'/name,
                           scope='validation', tiers=(tier,), actual=False)
        progress.update(phase=index+1, phase_step=0, cycles={})
        save(latest, model, None, progress, plan, {})
    results = {}
    for item in specs:
        name = item['name']
        if name not in scenes:
            scenes[name] = endpoint_scene(item, parent, baseline, out, stream_images=True)
            cached[name] = cache_frozen_inputs(baseline, scenes[name], None)
        scene = scenes[name]
        batches = validation_batches(baseline, scene, cached[name])
        if name not in wires:
            layout = layout_for(scene, 3, settings.seed, layers=3)
            encoded = encode_batches(baseline, scene, batches, layout, settings.snr)
            verify_sender(model, baseline, scene, batches, encoded, settings.snr)
            json_write(out/'symbols'/f'{name}.json', wire_metrics(model, encoded, settings))
        arm_rows = [evaluation(codec, scene, batches, settings, out/'evaluation/final'/arm/name,
                               scope='test', tiers=TIERS, actual=True)
                    for arm, codec in [('baseline', baseline), ('restored', model)]]
        results[name] = paired_results(*arm_rows)
        json_write(out/'paired.json', results)
    save(out/'checkpoints/final.pt', model, None, progress, plan, {})
    json_write(out/'complete.json', dict(status='complete', step=progress['step'], codec_id=model.identity()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'manifest', 'semantic-checkpoint', 'digital-python', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--symbol-steps-per-tier', type=int, default=400)
    parser.add_argument('--symbol-batch-blocks', type=int, default=16)
    parser.add_argument('--symbol-lr', type=float, default=1e-3)
    parser.add_argument('--render-steps-per-path', type=int, default=250)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--resume', action='store_true')
    modes.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if min(args.symbol_steps_per_tier, args.symbol_batch_blocks, args.render_steps_per_path, args.symbol_lr) <= 0:
        parser.error('steps, symbol batch size and learning rate must be positive')
    run(args)
