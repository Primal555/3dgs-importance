"""Fit the calibrated probability-table teacher on a frozen private128 alternating endpoint."""
import json
import os
from pathlib import Path
from statistics import fmean
import tempfile

import torch
from torch.nn import functional as F

from . import budgeted_allocation as engine
from . import fast_first_order_allocation as fast
from . import progressive_allocation_codec as codec
from .progressive_allocation_objective import CleanPhotoDistortion, CleanPhotoRenderTask, branch_scene
from .budgeted_allocation_evaluation import tier_hash
from .budgeted_allocation_kernel import raw_batches, rng_state, set_rng
from .cli import seed_all
from .fast_first_order_execution import FastFirstOrderExecution
from .modular_experiment import json_write
from .optimization import preserved_rng
from .progressive_attribute_evaluation import decode_cached, deliver_packet, layout_for
from .progressive_attribute_packet import export_packet, receive_packet
from .transport import decode_metadata


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def measured_bytes(cost):
    return {k: cost[k] for k in ('payload_complex_symbols', 'xyz_bytes', 'metadata_bytes', 'scale_stream_bytes')}


@torch.no_grad()
def teacher_raw(model, scene, layouts, snr, seed, *, with_gates=False):
    """Independent teacher path: rows are sampled in PLY order, coded in the original padded batches."""
    device = next(model.parameters()).device
    with preserved_rng(device):
        seed_all(seed)
        rows = []
        for features, q, ids in zip(scene.groups, layouts, scene.group_ids):
            f, q, ids = features.to(device), q.to(device), ids.to(device)
            state = rng_state(device)
            pred = model.forward_tier_batches(f, f[..., :3], F.one_hot(q, 4).to(f), snr, 'awgn', paired_noise=True)[0]
            raw = raw_batches(pred, scene.geometry, model)
            if not with_gates:
                rows.append(raw[q > 0].cpu())
                continue
            valid = ids >= 0
            closed = valid & (q == 0)
            if closed.any():
                shadow_q = torch.where(closed, ids % 3 + 1, q)
                with preserved_rng(device):
                    set_rng(state, device)
                    shadow = model.forward_tier_batches(f, f[..., :3], F.one_hot(shadow_q, 4).to(f),
                                                        snr, 'awgn', paired_noise=True)[0]
                raw[closed] = raw_batches(shadow, scene.geometry, model)[closed]
            rows.append(torch.cat((raw[valid], (q[valid] > 0).to(raw)[:, None]), -1).cpu())
        return torch.cat(rows)


def psnrs(raw, scene, cameras, device, *, with_gates=False):
    from .rendering import render
    raw = raw.to(device)
    photos, sources = [], []
    for camera in cameras:
        image = (render(raw[:, :-1], camera, scene.degree, scene.white_background, existence=raw[:, -1])
                 if with_gates else render(raw, camera, scene.degree, scene.white_background))
        for values, target in ((photos, camera.original_image[:3].to(device)), (sources, scene.reference.get(camera, device))):
            values.append(float(-10*(image-target).square().mean().clamp_min(1e-12).log10()))
    return photos, sources


def check_archived_objective(raw, clean, scene, row, clean_row, args, device):
    from .rendering import render
    camera = scene.test_cameras[0]
    view = row['views'][0]
    original = clean_row['views'][0]
    if str(camera.image_name) != original['view']:
        raise ValueError('archived clean reference uses a different camera')
    image = render(raw.to(device), camera, scene.degree, scene.white_background)
    clean_image = render(clean.to(device), camera, scene.degree, scene.white_background)
    objective = CleanPhotoDistortion('mse_ssim', args.lambda_s, args.clean_photo_weight)
    parts = objective.components(image, scene.reference.get(camera, device))
    clean_loss = float((clean_image.double()-camera.original_image[:3].to(image).double()).square().mean())
    computed = objective.with_clean(float(parts[0]), float(parts[1]), clean_loss)
    expected = view['source_mse'] + args.lambda_s*(1-view['source_ssim']) + args.clean_photo_weight*original['photo_mse']
    error = abs(computed['allocation_distortion']-expected)
    if abs(clean_loss-original['photo_mse']) > 2e-7 or abs(float(parts[0])-view['source_mse']) > 2e-7 or error > 5e-6:
        raise ValueError(f'RD objective differs from the original per-view RGB/SSIM values: {error}')
    return error


class ProgressiveTeacher(FastFirstOrderExecution):
    family = 'progressive_attribute_allocation_v1'
    load_inputs = staticmethod(codec.load_inputs)
    identity = staticmethod(codec.LayeredAttributeCodec.identity)
    meter = codec.ProgressiveCost
    prepare_decode = staticmethod(codec.prepare_decode)
    render_task = CleanPhotoRenderTask

    @staticmethod
    def image_objective(args, lambda_s):
        return CleanPhotoDistortion(args.distortion, lambda_s, args.clean_photo_weight)

    def __init__(self, args):
        super().__init__(args.candidate_batch)
        self.args = args

    @staticmethod
    def paired_noise(model, features, state, snr, kind):
        if kind != 'awgn':
            raise ValueError('the progressive teacher requires AWGN')
        with preserved_rng(features.device):
            set_rng(state, features.device)
            # Native transmit always draws the same 64 complex noise slots per point.
            return model.transmit(features.new_zeros(*features.shape[:2], model.prefix_widths[-1]), snr)

    @torch.no_grad()
    def verify(self, model, scene, snr, out):
        super().verify(model, scene, snr, out)
        args = self.args
        out = Path(out)
        identity = model.identity()
        seed = args.seed+1000
        signature = dict(codec_id=identity, scene=scene.name, scene_fingerprint=scene.fingerprint,
                         seed=seed, snr=snr, clean_photo_weight=args.clean_photo_weight, lambda_s=args.lambda_s)
        if args.resume and (out/'alignment.json').is_file():
            saved = read(out/'alignment.json')
            if saved['status'] != 'passed' or not all(saved[k] == v for k,v in signature.items()):
                raise ValueError('saved alignment belongs to another scene or codec')
            return
        meter = self.meter(model, scene, identity, snr, None)
        archived_meter = (self.meter(model, scene, identity, snr, None, position_cfg=model.cfg)
                          if hasattr(model, 'wire_position_cfg') and
                          model.wire_position_cfg.position_compression != model.cfg.position_compression else meter)
        device = next(model.parameters()).device
        archive = read(Path(args.run)/'evaluation/final'/scene.name/'summary.json')
        names = [str(c.image_name) for c in scene.test_cameras]
        checks = {}
        for tier in (1, 2, 3, 'mixed'):
            row, = (r for r in archive['rows'] if r['layer'] == tier and r['path'] == 'awgn' and r['trial'] == 0)
            if ((row['codec_id'], row['scope'], row['seed'], row['snr_db']) != (identity, 'test', seed, snr)
                    or [v['view'] for v in row['views']] != names):
                raise ValueError('archived endpoint identity, cameras or receiver noise differ')
            layouts = layout_for(scene, tier, args.seed+700001, layers=3)
            original = torch.empty(len(scene.raw), dtype=torch.long)
            original[scene.order] = torch.cat([q[ids >= 0] for q, ids in zip(layouts, scene.group_ids)])
            layouts = codec.layout_from_table(scene, original)
            cost = meter.details(original)
            original_cost = cost if archived_meter is meter else archived_meter.details(original)
            if measured_bytes(original_cost) != row['packet_measured'] or original_cost['total_channel_uses'] != row['accounting']['total_channel_uses']:
                raise ValueError(f'{tier}: teacher and archived serialized ledgers differ')
            raw, clean = teacher_raw(model, scene, layouts, snr, seed).chunk(2, dim=-1)
            photos, sources = psnrs(raw, scene, scene.test_cameras, device)
            errors = {key: max(abs(x-v[key]) for x, v in zip(vals, row['views']))
                      for key, vals in [('photo_psnr', photos), ('source_psnr', sources)]}
            if max(errors.values()) > 0.0002:
                raise ValueError(f'{tier}: archived per-camera PSNR mismatch {errors}')
            checks[str(tier)] = dict(view_count=len(names), max_errors_db=errors, total_channel_uses=cost['total_channel_uses'],
                                     photo_psnr=fmean(photos), source_psnr=fmean(sources),
                                     packet_measured=measured_bytes(cost),
                                     objective_error=check_archived_objective(raw, clean, scene, row, archive['clean'], args, device))
            print(f'Endpoint alignment {tier}: {len(names)} views, max error {max(errors.values()):.7g} dB', flush=True)
            del raw, clean
        # Exercise noncontiguous q0 holes and a completely deleted original sender batch.
        original = torch.arange(len(scene.raw)) % 4
        if len(scene.groups) > 1:
            ids = scene.group_ids[0]
            original[ids[ids >= 0]] = 0
        if not original.any():
            original[scene.order[-1]] = 3
        layouts = codec.layout_from_table(scene, original)
        cached = codec.cache_layout(model, scene, layouts)
        masked = teacher_raw(model, scene, layouts, snr, seed, with_gates=True)
        active = masked[:, -1] > 0
        masked_channel = branch_scene(masked)
        expected = masked_channel[active, :-1]
        clean, _ = decode_cached(model, scene, cached, layouts, snr, seed, clean=True)
        torch.testing.assert_close(branch_scene(masked, clean=True)[active, :-1], clean, rtol=1e-5, atol=2e-5)
        cost = meter.details(original)
        folder = out/'alignment_delivery'
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            sender, receiver = Path(temp)/'sender', Path(temp)/'receiver'
            measured, actual_cost = export_packet(model, scene, cached, layouts, snr, seed, sender)
            _, received_tiers = decode_metadata((sender/'metadata.bin').read_bytes())
            if (not torch.equal(received_tiers, original[scene.order]) or measured != measured_bytes(cost)
                    or actual_cost['total_channel_uses'] != cost['total_channel_uses']):
                raise ValueError('sparse map row order or actual file bytes differ')
            reconstructed = receive_packet(model, sender)
            torch.testing.assert_close(reconstructed, expected, rtol=1e-5, atol=2e-5)
            cameras = scene.val_cameras[:1]
            a = psnrs(reconstructed, scene, cameras, device)
            b = psnrs(masked_channel, scene, cameras, device, with_gates=True)
            clean_a = psnrs(clean, scene, cameras, device)
            clean_b = psnrs(branch_scene(masked, clean=True), scene, cameras, device, with_gates=True)
            render_error = max(abs(x[0]-y[0]) for x, y in zip(a+clean_a,b+clean_b))
            if render_error > 0.0002:
                raise ValueError(f'sparse masked and packet render PSNRs differ by {render_error} dB')
            link = deliver_packet(model, sender, receiver, folder, reconstructed, actual_cost,
                                  dict(photo_psnr=a[0][0], source_psnr=a[1][0]), args, 0)
            if link['status'] != 'success':
                raise RuntimeError('sparse preflight side delivery failed; see alignment_delivery/links')
            sparse = dict(tier_counts=torch.bincount(original,minlength=4).tolist(), tier_sha256=tier_hash(original),
                          packet_max_error=float((reconstructed-expected).abs().max()), masked_render_error_db=render_error,
                          packet_measured=measured,
                          total_channel_uses=actual_cost['total_channel_uses'], actual_delivery=link)
        json_write(out/'alignment.json', dict(status='passed', **signature, baselines=checks, sparse=sparse))
        print('Private128 packet, rendered quality and actual sparse side delivery aligned.', flush=True)

    @torch.no_grad()
    def deliver(self, model, scene, original, cost, result, folder):
        args = self.args
        folder.mkdir(parents=True, exist_ok=True)
        layouts = codec.layout_from_table(scene, original)
        cached = codec.cache_layout(model, scene, layouts)
        records = []
        for trial in range(args.trials):
            seed = args.seed+1000+trial
            trial_dir = folder/f'trial_{trial}'
            dest = trial_dir/'result.json'
            key = dict(codec_id=result['codec_id'], tier_sha256=result['tier_sha256'], seed=seed,
                       snr_db=args.snr, measured=measured_bytes(cost), total_channel_uses=cost['total_channel_uses'])
            if dest.is_file():
                saved = read(dest)
                if saved['identity'] != key:
                    raise ValueError('saved actual delivery belongs to another layout or codec')
                records.append(saved['delivery'])
                continue
            trial_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=trial_dir) as temp:
                sender, receiver = Path(temp)/'sender', Path(temp)/'receiver'
                measured, accounting = export_packet(model, scene, cached, layouts, args.snr, seed, sender)
                if measured != measured_bytes(cost) or accounting['total_channel_uses'] != cost['total_channel_uses']:
                    raise ValueError('selected map packet and RD cost ledger differ')
                packet_raw = receive_packet(model, sender)
                expected, _ = decode_cached(model, scene, cached, layouts, args.snr, seed)
                torch.testing.assert_close(packet_raw, expected, rtol=1e-5, atol=2e-5)
                views = [v for v in result['per_view_trial'] if v['trial'] == trial]
                if [v['view'] for v in views] != [str(c.image_name) for c in scene.test_cameras]:
                    raise ValueError('actual deployment and RD evaluation use different cameras')
                # Render the decoded packet: successful delivery is compared bit-for-bit with this tensor.
                device = next(model.parameters()).device
                photo, source = psnrs(packet_raw, scene, scene.test_cameras, device)
                if max(abs(x-v[k]) for vals,k in ((photo,'photo_psnr'),(source,'source_psnr'))
                       for x,v in zip(vals,views)) > 0.0002:
                    raise ValueError('deployment PSNR differs from the actual packet rendering')
                link = deliver_packet(model, sender, receiver, trial_dir, packet_raw, accounting,
                                      dict(photo_psnr=fmean(photo), source_psnr=fmean(source)), args, trial)
                json_write(dest, dict(identity=key, delivery=link))
                records.append(link)
        ok = [r['metrics'] for r in records if r['status'] == 'success']
        summary = dict(attempts=len(records), successes=len(ok), success_rate=len(ok)/len(records),
                       total_billed_channel_uses=sum(r['total_channel_uses'] for r in records),
                       channel_uses_per_attempt=cost['total_channel_uses'],
                       photo_psnr_given_success=fmean(v['photo_psnr'] for v in ok) if ok else None,
                       source_psnr_given_success=fmean(v['source_psnr'] for v in ok) if ok else None)
        json_write(folder/'summary.json', summary)
        return summary


def parser():
    p = fast.parser()
    p.description = __doc__
    p.set_defaults(window_views=32, calibration_views=32, keep_lr=.1, tier_lr=.4, tier_max_log_odds=2., early_stop=False,
                   cost_protocol=codec.PROTOCOL)
    p.add_argument('--digital-python', default=os.environ.get('DIGITAL_PYTHON'))
    return p


def main(args, max_updates=None):
    fast.previous.validate(args)
    if args.early_stop or not args.uniform_controls:
        raise ValueError('this teacher uses fixed learning rates and uniform q2/q3 deployment controls')
    teacher = ProgressiveTeacher(args)
    result = engine.main(args, max_updates=max_updates, execution=teacher, codec_backend=teacher,
                         table_factory=fast.table_factory_for(args))
    if result.get('status') == 'complete':
        fast.review(args.out, result)
    return result


if __name__ == '__main__':
    main(parser().parse_args())
