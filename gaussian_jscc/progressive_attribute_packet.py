"""Progressive packet boundary and actual three-file digital side accounting."""
from pathlib import Path
import json
import math
import struct

import numpy as np
import torch

from comparison_baselines.side_information_accounting import side_information_cost
from .codec import unpack
from .data import Geometry, to_raw
from .position_delivery import delivered_positions, encode_positions, decode_positions
from .progressive_attribute_channel import sender_batches
from .successive_delivery_packet import batch_layout, pad_rows
from .transport import encode_metadata, decode_metadata

def present_scales(q):
    levels = torch.arange(1, int(q.max())+1, device=q.device)
    return q.amax(1)[:, None] >= levels


def scale_frame(scales, q, *, magic=b'SCE8'):
    present = present_scales(q)
    if scales.shape != present.shape:
        raise ValueError('scale shape mismatch')
    values = scales[present].detach().cpu()
    if (not torch.isfinite(values).all() or (values <= 0).any() or
            not torch.equal(values, values.half().float())):
        raise ValueError('binary16 positive scales required')
    return magic+struct.pack('<I', len(values))+values.numpy().astype('<f2').tobytes()


def read_scale_frame(data, q, *, magic=b'SCE8'):
    present = present_scales(q)
    count = int(present.sum())
    if len(data) != 8+2*count or data[:4] != magic or struct.unpack('<I', data[4:8])[0] != count:
        raise ValueError('scale framing mismatch')
    values = torch.from_numpy(np.frombuffer(data[8:], dtype='<f2').astype(np.float32).copy()).to(q.device)
    if not torch.isfinite(values).all() or (values <= 0).any():
        raise ValueError('invalid scale values')
    result = torch.ones(present.shape, device=q.device)
    result[present] = values
    return result


def packet_metadata(model, scene, qs, condition, blocks_per_batch, identity, *, noise_variance=None):
    cfg = model.layer_config
    header = dict(packet_protocol=cfg.family, model_id=identity,
        config=dict(rates=list(model.layer_config.rates)),
        semantic_config=model.cfg.to_dict(), channel_config=model.layer_config.receiver_config(),
        arm=model.semantic.arm, count=int((qs > 0).sum()), source_count=len(qs),
        geometry=scene.geometry.to_dict(), snr_db=float(condition),
        neighbor=bool(model.neighbor_enabled), block_size=model.cfg.block_size,
        blocks_per_batch=blocks_per_batch)
    if model.symbol_power is not None or model.wire_repair is not None or model.layer_config.attribute_context:
        header['noise_variance'] = (10**(-condition/10)/2 if noise_variance is None else noise_variance)
    return encode_metadata(header, qs.numpy())


@torch.no_grad()
def export_packet(model, scene, cached, layouts, snr, seed, out, *, noiseless=False, condition_snr=None,
                  q2_proxies=None, refine_symbols=None):
    """Layouts and cached rows use scene Morton order, including original padding."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    device = next(model.parameters()).device
    model.eval(); model.set_scene_geometry(scene.geometry)
    if len(cached) != len(layouts) or len(cached) != len(scene.groups):
        raise ValueError('packet groups differ from original semantic blocks')
    qs = torch.cat([q[ids >= 0].cpu() for q, ids in zip(layouts, scene.group_ids)])
    units = torch.cat([f[..., :3][ids >= 0] for f, ids in zip(cached, scene.group_ids)]).to(device)
    cfg = model.layer_config
    magic = f'SCE{cfg.layer_count}'.encode('ascii')
    condition = snr if condition_snr is None else condition_snr
    (out/'metadata.bin').write_bytes(packet_metadata(
        model, scene, qs, condition, cached[0].shape[0], model.identity(),
        noise_variance=0. if noiseless else 10**(-snr/10)/2))
    (out/'xyz.bin').write_bytes(encode_positions(units, qs.to(device), model.cfg))
    generator = torch.Generator(device=device).manual_seed(seed)
    frames, payload = [], []
    for data, q, first_block, proxy in sender_batches(cached, layouts, q2_proxies):
        data, q = data.to(device), q.to(device)
        use_xyz = model.matcher is not None or model.layer_config.attribute_context
        side = delivered_positions(data[..., :3], q, model.cfg) if use_xyz else None
        z, gains = model.encode(data[..., 59:], q, condition, first_block=first_block, q2_proxy=proxy, xyz=side)
        if refine_symbols is not None:
            z = refine_symbols(data, q, z, gains, condition, first_block)
        r = model.transmit(z, snr, noiseless=noiseless, generator=generator)
        mask = model.symbol_mask(q, r.shape[-1])
        payload.append(r[mask].reshape(-1, 2).cpu())
        frames.append(scale_frame(gains, q, magic=magic))
    symbols = torch.cat(payload)
    np.save(out/'received.npy', symbols.numpy(), allow_pickle=False)
    (out/'scales.bin').write_bytes(b''.join(frames))
    measured = dict(payload_complex_symbols=len(symbols), xyz_bytes=(out/'xyz.bin').stat().st_size,
        metadata_bytes=(out/'metadata.bin').stat().st_size, scale_stream_bytes=(out/'scales.bin').stat().st_size)
    return measured, side_information_cost(measured)


@torch.no_grad()
def receive_packet(model, packet, *, filter_received=None, context_mode='full', context_focus=None):
    """The receiver accepts only shared weights and the received packet files."""
    packet = Path(packet)
    h, q = decode_metadata((packet/'metadata.bin').read_bytes())
    cfg = model.layer_config
    expected = json.loads(json.dumps(cfg.receiver_config()))
    if (h.get('packet_protocol') != cfg.family or h['model_id'] != model.identity() or
            h['channel_config'] != expected or h['semantic_config'] != json.loads(json.dumps(model.cfg.to_dict())) or
            h['config']['rates'] != list(cfg.rates) or
            h['arm'] != model.semantic.arm or h['neighbor'] != bool(model.neighbor_enabled) or
            h['block_size'] != model.cfg.block_size):
        raise ValueError('receiver model/packet identity mismatch')
    receiver_options = {}
    if context_mode == 'self':
        receiver_options['neighbor'] = False
    elif context_mode != 'full':
        receiver_options.update(context_mode=context_mode, context_focus=context_focus)
    if model.symbol_power is not None or model.wire_repair is not None or model.layer_config.attribute_context:
        noise = h['noise_variance']
        if not math.isfinite(noise) or noise < 0:
            raise ValueError('invalid per-real-component noise variance')
        receiver_options['noise_variance'] = noise
    device = next(model.parameters()).device
    geometry = Geometry(**h['geometry'])
    model.eval(); model.set_scene_geometry(geometry)
    side = decode_positions((packet/'xyz.bin').read_bytes(), q.to(device), model.cfg)
    symbols = np.load(packet/'received.npy', mmap_mode='r', allow_pickle=False)
    rates = torch.tensor(cfg.rates)
    total = int(rates[q].sum())
    if symbols.dtype != np.float32 or symbols.shape != (total, 2) or not np.isfinite(symbols).all():
        raise ValueError('invalid analogue payload')
    scales = (packet/'scales.bin').read_bytes()
    magic = f'SCE{cfg.layer_count}'.encode('ascii')
    rows = []; offset = symbol_offset = scale_offset = 0
    for lengths in batch_layout(len(q), model.cfg.block_size, h['blocks_per_batch']):
        n = sum(lengths)
        tiers = pad_rows(q[offset:offset+n], lengths).to(device)
        xyz = pad_rows(side[offset:offset+n], lengths)
        count = int(rates[q[offset:offset+n]].sum())
        length = 8+2*int(present_scales(tiers).sum())
        gains = read_scale_frame(scales[scale_offset:scale_offset+length], tiers, magic=magic)
        z = torch.from_numpy(np.array(symbols[symbol_offset:symbol_offset+count], copy=True)).to(device)
        signal = unpack(z, tiers.flatten(), cfg.rates).reshape(*tiers.shape, model.prefix_widths[-1])
        signal = signal[..., :model.prefix_widths[int(tiers.max())]]
        if filter_received is not None:
            signal = filter_received(signal, tiers)
        y, _ = model.receive(signal, gains, tiers, xyz, h['snr_db'], **receiver_options)
        pred = model.semantic.decode(y, tiers > 0, xyz)
        rows.append(to_raw(pred[tiers > 0], geometry, model).cpu())
        offset += n; symbol_offset += count; scale_offset += length
    if symbol_offset != total or scale_offset != len(scales):
        raise ValueError('trailing or missing packet bytes')
    return torch.cat(rows)
