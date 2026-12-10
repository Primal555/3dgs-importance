"""Use the private128 packet and decoder for calibrated per-Gaussian allocation."""
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from comparison_baselines.side_information_accounting import side_information_cost
from .modular_config import ModularCodecConfig
from .data import to_raw
from .multiscene import manifest
from .position_delivery import MORTON_XYZ, PositionCostMeter, delivered_positions, encode_positions
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec, THREE_RATES
from .progressive_attribute_evaluation import decode_cached
from .progressive_attribute_packet import packet_metadata
from .semantic_attribute_codec import PRIVATE_ONLY, SemanticAttributeCodec
from .student_digital_cost import PROTOCOL


class AllocationCodec(LayeredAttributeCodec):
    @property
    def semantic_encoder(self):
        return self.semantic.semantic_encoder

    def forward_tier_batches(self, features, xyz, hard, snr, kind, *, paired_noise, _semantic_y=None,
                             _channel_noise=None, _clean_prediction=None):
        if kind != 'awgn' or not paired_noise or hard.shape != (*features.shape[:2], 4):
            raise ValueError('the allocation teacher uses hard q0..q3 layouts and paired AWGN')
        q = hard.argmax(-1)
        y = self.semantic.encode(features, q > 0) if _semantic_y is None else _semantic_y
        pred, recovered, wire = self.forward_cached(features, y, q, snr, channel_noise=_channel_noise)
        if _clean_prediction is None:
            _clean_prediction = self.semantic.decode(y, q > 0, delivered_positions(xyz, q, self.cfg))
        return torch.cat((pred, _clean_prediction), -1), recovered, wire

    def positive_candidate_inputs(self, actual, repeat):
        return dict(_clean_prediction=actual[..., self.attr_mean.numel()+3:].repeat(repeat, 1, 1))

    def allocation_raw_batches(self, pred, geometry):
        width = self.attr_mean.numel()+3
        return to_raw(pred.reshape(-1, width), geometry, self).reshape_as(pred)


def load_inputs(args):
    run, out = Path(args.run).resolve(), Path(args.out).resolve()
    if out.is_relative_to(run) or run.is_relative_to(out):
        raise ValueError('use separate codec and allocation directories')
    checkpoint = run/'checkpoints/final.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    complete = json.loads((run/'complete.json').read_text(encoding='utf8'))
    plan = saved['plan']
    if (saved['family'] != 'progressive_attribute_alternating_v1' or complete['version'] != saved['family']
            or complete['status'] != 'complete' or saved['progress']['step'] != complete['step']
            or not plan.get('clean_photo_supervision')):
        raise ValueError('expected the completed alternating clean-photo endpoint')
    slot = plan['semantic_slot']
    cfg = ModularCodecConfig.from_dict(slot['config'])
    channel = LayerConfig(**plan['channel'])
    if (slot['arm'] != PRIVATE_ONLY or cfg.latent_dim != 128 or channel.rates != THREE_RATES
            or cfg.rates != channel.rates or cfg.position_delivery != 'quantized' or cfg.position_bits != 16
            or channel.q2_proxy_samples or not channel.neighbor_mixed_only):
        raise ValueError('expected private128 with 0/8/24/48, XYZ16 and the mixed-neighborhood decoder')
    model = AllocationCodec(SemanticAttributeCodec(slot['arm'], cfg), channel)
    model.load_state_dict(saved['state'], strict=True)
    codec_id = model.identity()
    if codec_id != complete['codec_id'] or not bool(model.neighbor_enabled):
        raise ValueError('allocation codec differs from the completed mixed endpoint')
    ev = plan['evaluation']
    if (args.seed, args.snr, args.trials) != (ev['seed'], ev['snr'], ev['trials']):
        raise ValueError('seed, physical SNR and trial count must match the codec endpoint')
    if not plan['cost_protocol'].startswith(PROTOCOL) or args.cost_protocol != PROTOCOL:
        raise ValueError('expected three separately framed digital side files')
    if getattr(args, 'objective_reference_run', None):
        raise ValueError('derive D_ref, lambda_s and C_ref on the private128 endpoint')
    ssim_weight = plan['render_weights']['ssim_weight']
    clean = plan['clean_photo_supervision']
    if (args.distortion != 'mse_ssim' or not math.isfinite(ssim_weight) or ssim_weight <= 0
            or args.lambda_s not in (None, ssim_weight) or clean['weight'] != 1. or clean['target'] != 'original training photo'):
        raise ValueError('the allocation requires the original source SSIM and unit clean photo supervision')
    args.lambda_s = ssim_weight
    args.clean_photo_weight = clean['weight']
    if args.digital_python is None:
        args.digital_python = ev['digital_python']
    args.digital_device = ev['digital_device']
    scenes = {s['name']: s for s in plan['selected_scenes'] if s['role'] == 'train'}
    if args.scene not in scenes:
        raise ValueError('probability tables can only be fitted to a train-role scene')
    spec = scenes[args.scene]
    if args.manifest:
        spec, = (s for s in manifest(args.manifest) if (s['name'], s['role']) == (args.scene, 'train'))
    spec = dict(spec, prior='none')
    for key in ('ply', 'source'):
        if not Path(spec[key]).exists():
            raise FileNotFoundError(spec[key])
    record = plan['scene_records'][args.scene]
    if (len(record['validation_view_names']) != args.calibration_views
            or len(record['test_view_names']) != args.test_views or len(record['train_view_names']) < args.window_views):
        raise ValueError('use the recorded codec train/calibration/test cameras')
    # Scene also creates its legacy rate meter. All teacher decisions use ProgressiveCost below.
    options = SimpleNamespace(**record, net_bits_per_use=2., validation_views=args.calibration_views,
                              test_views=args.test_views)
    source = dict(checkpoint=str(checkpoint), family=saved['family'], codec_id=codec_id, step=complete['step'],
                  arm=slot['arm'], channel=channel.to_dict(), scene=args.scene, cost_protocol=PROTOCOL,
                  row_order='original PLY for tables, original Morton blocks for transmission',
                  calibration='source codec validation cameras',
                  allocation_objective=dict(channel_target='original PLY rendering', source_rgb_weight=1.,
                      source_ssim_weight=ssim_weight, clean_target='original photo, same camera and keep mask',
                      clean_weight=clean['weight'], clean_codec_photo_path=clean),
                  semantic_context='retained points in the current block')
    previous = out/'plan.json'
    fresh = not getattr(args, 'resume', False)
    if fresh or (previous.is_file() and json.loads(previous.read_text(encoding='utf8'))['source'].get('xyz_compression') == MORTON_XYZ):
        model.wire_position_cfg = replace(cfg, position_compression=MORTON_XYZ)
        source['xyz_compression'] = MORTON_XYZ
    return model, cfg, spec, record, options, source


def layout_from_table(scene, original_q):
    return [torch.where(ids >= 0, original_q[ids.clamp_min(0)], 0) for ids in scene.group_ids]


@torch.no_grad()
def cache_layout(model, scene, layouts):
    """A positive-tier change can reuse y. Any keep/drop change requires fresh semantic context."""
    model.set_scene_geometry(scene.geometry)
    device = next(model.parameters()).device
    cache = []
    for features, q in zip(scene.groups, layouts):
        f = features.to(device)
        y = model.semantic.encode(f, (q > 0).to(device))
        cache.append(torch.cat((features, y.cpu()), -1))
    return cache


def prepare_decode(model, scene, layouts):
    cached = cache_layout(model, scene, layouts)
    clean, _ = decode_cached(model, scene, cached, layouts, 10., 0, clean=True)
    return (lambda snr, seed: decode_cached(model, scene, cached, layouts, snr, seed)[0]), clean


class ProgressiveCost:
    def __init__(self, model, scene, codec_id, snr, bits, *, position_cfg=None):
        self.model, self.scene, self.codec_id, self.snr = model, scene, codec_id, snr
        units = torch.cat([f[..., :3][ids >= 0] for f, ids in zip(scene.groups, scene.group_ids)])
        self.positions = PositionCostMeter(position_cfg or getattr(model, 'wire_position_cfg', model.cfg), units)

    def details(self, original_q):
        if (original_q.dtype != torch.long or original_q.shape != (len(self.scene.raw),)
                or ((original_q < 0) | (original_q > 3)).any()):
            raise ValueError('expected a q0..q3 allocation in original PLY order')
        q = original_q.cpu()[self.scene.order]
        model, scene = self.model, self.scene
        width = model.cfg.block_size
        blocks = F.pad(q, (0, (-len(q)) % width)).reshape(-1, width)
        # A block stores one binary16 gain for each nonempty prefix up to its maximum tier.
        gains = int(blocks.amax(1).sum())
        framing_bytes = 8*len(scene.groups)
        metadata = packet_metadata(model, scene, q, self.snr, len(scene.groups[0]), self.codec_id, position_cfg=self.positions.cfg)
        xyz_bytes = self.positions.stream_bytes(q)
        if xyz_bytes is None:
            xyz_bytes = len(encode_positions(self.positions.unit, q, self.positions.cfg))
        measured = dict(payload_complex_symbols=int(torch.tensor(model.layer_config.rates)[q].sum()),
                        xyz_bytes=xyz_bytes, metadata_bytes=len(metadata),
                        scale_stream_bytes=framing_bytes+2*gains)
        accounting = side_information_cost(measured)
        streams = accounting['streams']
        return dict(**measured, scale_content_bits=16*gains, scale_framing_bytes=framing_bytes,
                    coordinate_channel_uses=streams['coordinates']['total_channel_uses'],
                    metadata_channel_uses=streams['metadata']['total_channel_uses'],
                    scale_channel_uses=streams['scales']['total_channel_uses'],
                    total_channel_uses=accounting['total_channel_uses'], comparison_accounting=accounting,
                    cost_protocol=PROTOCOL, rate_scope=accounting['rate_scope'], side_link_simulated=False)
