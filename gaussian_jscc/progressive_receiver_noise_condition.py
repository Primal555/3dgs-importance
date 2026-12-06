"""Paired q3 receive-only adaptation with a constant or measured AWGN level."""
import argparse
import copy
import gc
import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from comparison_baselines.side_information_accounting import side_information_cost
from .budgeted_allocation_kernel import rng_state
from .cli import device_for, seed_all
from .modular_experiment import json_write
from .perceptual_metrics import LPIPSEvaluator
from .progressive_attribute_channel import frozen_digest, load_semantic_slot, state_digest
from .progressive_attribute_evaluation import assess
from .progressive_attribute_joint import cache_frozen_inputs, update, validation_batches
from .progressive_attribute_snr_check import endpoint_scene, load_endpoint
from .progressive_photo_transfer import read
from .progressive_q2_proxy import archived_updates
from .progressive_receiver_trials import paired_results
from .render_validation import append_json


ARMS = ('constant', 'measured')
PATHS = ('finite_noiseless', 'awgn')
SIGMA_10 = math.sqrt(.1 / 2)


class ReceiveAdapter(nn.Module):
    """Keep the original q3 mapping and add a zero-initialized learned correction."""
    def __init__(self, decoder, width, latent_dim, measured):
        super().__init__()
        self.decoder = decoder
        self.register_buffer('measured', torch.tensor(measured))
        self.use_measurement = measured
        self.correction = nn.Sequential(nn.Linear(width + 1, 64), nn.GELU(), nn.Linear(64, latent_dim))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.sigma = None

    @contextmanager
    def link(self, path, snr):
        if path not in PATHS or not math.isfinite(snr):
            raise ValueError('a known finite-noiseless test or measured AWGN link is required')
        previous = self.sigma
        self.sigma = math.sqrt(10 ** (-snr / 10) / 2) if path == 'awgn' else 0.
        try:
            yield
        finally:
            self.sigma = previous

    def forward(self, values, nominal_snr):
        if self.sigma is None:
            raise ValueError('receiver needs its local physical noise level')
        # Normalize the *physical* per-real-component standard deviation for the
        # adapter. The original trained mapping always sees its nominal condition.
        strength = self.sigma / SIGMA_10 if self.use_measurement else 1.
        sigma = values.new_full((*values.shape[:-1], 1), strength)
        return self.decoder(values, nominal_snr) + self.correction(torch.cat((values, sigma), -1))


def adapted_model(base, measured, seed):
    model = copy.deepcopy(base).eval().requires_grad_(False)
    if model.layer_config.rates != (0, 8, 24, 48):
        raise ValueError('requires a 48-symbol q3 endpoint')
    width = model.prefix_widths[3] + 3 + model.cfg.latent_dim
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model.decoders[2] = ReceiveAdapter(model.decoders[2], width, model.cfg.latent_dim, measured)
    return model


def make_schedule(history, scene_count, steps, seed):
    if not 0 < steps <= len(history):
        raise ValueError('steps must be positive and within the archived q3 phase')
    # Rotate conditions on successive visits to each scene, independently of
    # scene order. A private seed identifies each AWGN realization on resume.
    return [dict(scene=row['scene'], views=row['views'], reference=row['reference_update'],
                 path=PATHS[(i // scene_count) % 2], seed=seed+2000003+i)
            for i, row in enumerate(history[:steps])]


def train(out, models, parent, settings, schedule, plan, device, start, optimizers):
    teacher, _ = load_semantic_slot(parent['semantic_slot']['checkpoint'])
    if state_digest(teacher.state_dict()) != parent['local_response']['teacher_state_sha256']:
        raise ValueError('local response teacher differs from source run')
    teacher = teacher.eval().requires_grad_(False).to(device)
    original = models[0]
    scenes, inputs, cameras = {}, {}, {}
    for spec in parent['selected_scenes']:
        if spec['role'] == 'train':
            scene = endpoint_scene(spec, parent, original, out, stream_images=True)
            scenes[scene.name] = scene
            cameras[scene.name] = {str(c.image_name): c for c in scene.cameras}
            inputs[scene.name] = cache_frozen_inputs(original, scene, teacher)
            for camera in scene.cameras:
                del camera.original_image
    log = out/'loss.jsonl'
    if log.exists():
        lines = log.read_bytes().splitlines(keepends=True)
        if len(lines) < start:
            raise ValueError('training log ends before its checkpoint')
        if len(lines) > start:
            tmp = log.with_suffix('.tmp')
            tmp.write_bytes(b''.join(lines[:start]))
            tmp.replace(log)
    supervision = dict(parent['attribute_supervision'], semantic_anchor_weight=0.)
    for i, row in enumerate(schedule[start:], start+1):
        name, path = row['scene'], row['path']
        window = [cameras[name][key] for key in row['views']]
        results, end_rng = {}, []
        for arm, model, adam in zip(ARMS, models, optimizers):
            adapter = model.decoders[2]
            model.train()
            seed_all(row['seed'])
            adam.zero_grad(set_to_none=True)
            with adapter.link(path, settings.snr):
                loss, metrics = update(model, scenes[name], 3, (i-1)//len(scenes)+1, window, settings,
                    path=path, supervision=supervision, teacher=teacher, frozen_inputs=inputs[name],
                    render_weights=parent['render_weights'], response_weight=parent['local_response']['weight'],
                    response_seed=settings.seed+900001*row['reference'])
            norm = torch.nn.utils.clip_grad_norm_(adapter.correction.parameters(), float('inf'), error_if_nonfinite=True)
            adam.step()
            end_rng.append(rng_state(device))
            results[arm] = dict(loss=loss, latent_loss=metrics['latent_loss'], rgb_mse=metrics['image_mse'],
                                grad_norm=float(norm))
        if not torch.equal(*end_rng):
            raise RuntimeError('receiver arms consumed different random draws')
        append_json(log, dict(step=i, **row, arms=results))
        if i == 1 or i % 10 == 0:
            print(f'{i}/{len(schedule)} {name} {path}: {results}', flush=True)
        if i == 1 or i % 25 == 0 or i == len(schedule):
            if [frozen_digest(m) for m in models] != plan['frozen_sha256']:
                raise RuntimeError('a frozen model parameter changed')
            saved = dict(step=i, plan=plan, corrections=[m.decoders[2].correction.state_dict() for m in models],
                         optimizers=[o.state_dict() for o in optimizers])
            tmp = out/'checkpoint.tmp'
            torch.save(saved, tmp)
            tmp.replace(out/'checkpoint.pt')
    json_write(out/'training_verified.json', dict(step=len(schedule), frozen_sha256=plan['frozen_sha256'],
               schedule_sha256=plan['schedule_sha256'], receiver_rng_matched=True))


def paired_wire_cost(left, right):
    """Audit the common sender, retaining the cost of each model-specific metadata file."""
    if (left['trial'], left['path']) != (right['trial'], right['path']):
        raise ValueError('unmatched condition or trial in paired delivery')
    for key in ('payload_complex_symbols', 'xyz_bytes', 'scale_stream_bytes'):
        if left['packet_measured'][key] != right['packet_measured'][key]:
            raise ValueError('receiver conditioning changed the sender wire layout')
    arms = {}
    for arm, row in zip(ARMS, (left, right)):
        measured = row['packet_measured']
        expected = side_information_cost(measured)
        if row['accounting'] != expected:
            raise ValueError('serialized-byte ledger differs from billed protocol')
        metadata = expected['streams']['metadata']
        arms[arm] = dict(metadata_bytes=measured['metadata_bytes'], metadata_codewords=metadata['codewords'],
                         total_channel_uses=expected['total_channel_uses'])
        if row['path'] == 'awgn' and row['actual_delivery']['total_channel_uses'] != expected['total_channel_uses']:
            raise ValueError('actual billed delivery differs from serialized-byte ledger')
    if left['path'] == 'awgn':
        for stream in ('xyz.bin', 'scales.bin'):
            if (left['actual_delivery']['streams'][stream]['source_sha256'] !=
                    right['actual_delivery']['streams'][stream]['source_sha256']):
                raise ValueError('receiver conditioning changed the sender file bytes')
    return dict(trial=left['trial'], **arms, change_channel_uses=(
        arms['measured']['total_channel_uses'] - arms['constant']['total_channel_uses']))


def evaluate(run, out, models, parent, settings, device):
    ids = [model.eval().requires_grad_(False).identity() for model in models]
    source_id = read(run/'complete.json')['codec_id']
    lpips = LPIPSEvaluator(device) if settings.lpips else None
    comparison = {}
    for spec in parent['selected_scenes']:
        name = spec['name']
        scene = endpoint_scene(spec, parent, models[0], out, stream_images=True)
        inputs = validation_batches(models[0], scene, cache_frozen_inputs(models[0], scene, None))
        archive = read(run/'evaluation/final'/name/'summary.json')
        views = parent['scene_records'][name]['test_view_names']
        rows = [[], []]
        for arm, model, records in zip(ARMS, models, rows):
            for path in PATHS:
                # The test harness supplies the receiver's local PHY condition.
                # The same context covers both cached and serialized packet decoding.
                with model.decoders[2].link(path, settings.snr):
                    records.extend(assess(model, scene, inputs, settings, out/'test'/name/arm/path,
                        scope='test', layers=(3,), actual=True, paths=(path,), perceptual=lpips))
        if any(r['codec_id'] != identity for records, identity in zip(rows, ids) for r in records):
            raise ValueError('results do not belong to these final adapters')
        pair_plan = dict(tier=3, evaluation=vars(settings), control_codec_id=ids[0])
        comparison[name] = paired_results(rows[1], {'rows': rows[0]}, pair_plan, name, views)
        for left, right in zip(*rows, strict=True):
            comparison[name][left['path']].setdefault('serialized_cost_per_attempt', []).append(
                paired_wire_cost(left, right))
        for arm, records in zip(ARMS, rows):
            comparison[name][arm+'_vs_endpoint'] = paired_results(
                records, archive, dict(pair_plan, control_codec_id=source_id), name, views)
        json_write(out/'paired'/f'{name}.json', comparison[name])
        del scene, inputs
        gc.collect()
    json_write(out/'paired.json', comparison)


def main(args):
    run, out = args.run.resolve(), args.out.resolve()
    if run.is_relative_to(out) or out.is_relative_to(run):
        raise ValueError('source and trial must be separate')
    base, parent, settings, identity = load_endpoint(run)
    if not parent.get('clean_photo_supervision') or not parent.get('local_response'):
        raise ValueError('requires the clean-photo alternating endpoint with local response')
    device = device_for(args.device)
    torch.set_num_threads(settings.cpu_threads)
    seed_all(settings.seed)
    phase = next(p for p in parent['alternating_schedule'] if p['name']=='q3_pass_2')
    train_specs = [s for s in parent['selected_scenes'] if s['role']=='train']
    history = archived_updates(run, phase, settings, train_specs, tier=3)
    schedule = make_schedule(history, len(train_specs), args.steps, settings.seed)
    models = [adapted_model(base, arm=='measured', settings.seed).to(device) for arm in ARMS]
    del base
    initial = [state_digest(m.decoders[2].correction.state_dict()) for m in models]
    if initial[0] != initial[1]:
        raise RuntimeError('initial adapters differ')
    plan = dict(version='q3_receiver_noise_condition_v1', source_run=str(run), source_codec_id=identity,
        steps=len(schedule), lr=parent['lr'], tier=3, snr_db=settings.snr, arms=list(ARMS),
        trainable='q3 receiver adapter only', local_condition='per-real-component noise std / sqrt(0.1/2)',
        constant_input=1., measured_inputs=dict(finite_noiseless=0., awgn=1.), initializer_sha256=initial[0],
        frozen_sha256=[frozen_digest(m) for m in models],
        schedule_sha256=hashlib.sha256(json.dumps(schedule,sort_keys=True).encode()).hexdigest(),
        cost_protocol=parent['cost_protocol'], selected_scenes=parent['selected_scenes'])
    if args.resume:
        if read(out/'plan.json') != plan:
            raise ValueError('resume plan mismatch')
        if (out/'complete.json').exists():
            return
    else:
        out.mkdir(parents=True, exist_ok=False)
        json_write(out/'plan.json', plan)
    optimizers = [torch.optim.Adam(m.decoders[2].correction.parameters(), lr=parent['lr']) for m in models]
    start = 0
    if args.resume and (out/'checkpoint.pt').exists():
        saved = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=True)
        if saved['plan'] != plan or not 0 < saved['step'] <= len(schedule):
            raise ValueError('invalid training checkpoint')
        start = saved['step']
        for model, adam, state, moments in zip(models, optimizers, saved['corrections'], saved['optimizers'], strict=True):
            model.decoders[2].correction.load_state_dict(state)
            adam.load_state_dict(moments)
    if start < len(schedule) or not (out/'training_verified.json').exists():
        train(out, models, parent, settings, schedule, plan, device, start, optimizers)
    if args.train_only:
        return
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    evaluate(run, out, models, parent, settings, device)
    json_write(out/'complete.json', dict(status='complete', steps=len(schedule), arms=list(ARMS)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=250)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--train-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    main(parser.parse_args())
