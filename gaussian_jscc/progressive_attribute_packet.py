"""Progressive packet boundary and actual three-file digital side accounting."""
from pathlib import Path
from dataclasses import replace
import json
import math
import struct

import numpy as np
import torch

from comparison_baselines.side_information_accounting import side_information_cost
from .codec import unpack
from .data import Geometry, to_raw
from .position_delivery import MORTON_XYZ, delivered_positions, encode_positions, decode_positions
from .progressive_attribute_channel import evaluation_batches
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


def packet_metadata(model, scene, qs, condition, blocks_per_batch, identity, *, noise_variance=None, position_cfg=None):
    cfg = model.layer_config
    header = dict(packet_protocol=cfg.family, model_id=identity,
        config=dict(rates=list(model.layer_config.rates)),
        semantic_config=model.cfg.to_dict(), channel_config=model.layer_config.receiver_config(),
        arm=model.semantic.arm, count=int((qs > 0).sum()), source_count=len(qs),
        geometry=scene.geometry.to_dict(), snr_db=float(condition),
        neighbor=bool(model.neighbor_enabled), block_size=model.cfg.block_size,
        blocks_per_batch=blocks_per_batch)
    wire_cfg = position_cfg or getattr(model, 'wire_position_cfg', model.cfg)
    if wire_cfg.position_compression != model.cfg.position_compression:
        header['xyz_compression'] = wire_cfg.position_compression
    if model.symbol_power is not None or model.wire_repair is not None or model.layer_config.attribute_context:
        header['noise_variance'] = (10**(-condition/10)/2 if noise_variance is None else noise_variance)
    return encode_metadata(header, qs.numpy())


@torch.no_grad()
def export_packet(model, scene, cached, layouts, snr, seed, out, *, noiseless=False, condition_snr=None,
                  q2_proxies=None, refine_symbols=None, geometry_delivery=None):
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
    geometry_symbols = 0
    context_xyz = None
    if geometry_delivery is None:
        (out/'xyz.bin').write_bytes(encode_positions(units, qs.to(device), getattr(model, 'wire_position_cfg', model.cfg)))
    else:
        (out/'xyz.bin').write_bytes(geometry_delivery.frame)
        context_xyz = geometry_delivery.base.to(device)/65535
        geometry_symbols = len(geometry_delivery.received)
        if geometry_symbols:
            np.save(out/'geometry_received.npy', geometry_delivery.received, allow_pickle=False)
    generator = torch.Generator(device=device).manual_seed(seed)
    frames, payload = [], []
    grouped = evaluation_batches(model, cached, layouts, q2_proxies,
                                 separate=geometry_delivery is not None or refine_symbols is not None)
    for group, (data, q, first_block, proxy, chunks) in enumerate(grouped):
        data, q = data.to(device), q.to(device)
        use_xyz = model.matcher is not None or model.layer_config.attribute_context
        side = delivered_positions(data[..., :3], q, model.cfg) if use_xyz else None
        if use_xyz and context_xyz is not None:
            start = first_block*model.cfg.block_size
            valid = scene.group_ids[group] >= 0
            side = data.new_zeros(*q.shape, 3)
            side[valid.to(device)] = context_xyz[start:start+int(valid.sum())]
        z, gains = model.encode(data[..., 59:], q, condition, first_block=first_block, q2_proxy=proxy, xyz=side)
        if refine_symbols is not None:
            z = refine_symbols(data, q, z, gains, condition, first_block)
        r = model.transmit(z, snr, noiseless=noiseless, generator=generator, chunks=chunks)
        mask = model.symbol_mask(q, r.shape[-1])
        payload.append(r[mask].reshape(-1, 2).cpu())
        if chunks is None:
            frames.append(scale_frame(gains, q, magic=magic))
        else:
            # 仅合并网络前向。每个原批次仍写入自己的尺度帧。
            frames.extend(scale_frame(g, t, magic=magic) for g, t in zip(gains.split(chunks), q.split(chunks)))
    symbols = torch.cat(payload)
    np.save(out/'received.npy', symbols.numpy(), allow_pickle=False)
    (out/'scales.bin').write_bytes(b''.join(frames))
    measured = dict(payload_complex_symbols=len(symbols)+geometry_symbols, xyz_bytes=(out/'xyz.bin').stat().st_size,
        metadata_bytes=(out/'metadata.bin').stat().st_size, scale_stream_bytes=(out/'scales.bin').stat().st_size)
    accounting = side_information_cost(measured)
    if geometry_symbols:
        accounting.update(attribute_complex_symbols=len(symbols), geometry_complex_symbols=geometry_symbols,
            rate_scope='attribute and geometry complex symbols + three separately framed digital files; shared weights preinstalled')
    return measured, accounting


@torch.no_grad()
def receive_packet(model, packet, *, filter_received=None, context_mode='full', context_focus=None, geometry_models=None):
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
    frame = (packet/'xyz.bin').read_bytes()
    if frame.startswith(b'GJR1'):
        if geometry_models is None:
            raise ValueError('experimental geometry frame requires the geometry receiver')
        from .geometry_jscc import recover
        file = packet/'geometry_received.npy'
        wire = np.load(file, mmap_mode='r', allow_pickle=False) if file.exists() else np.empty((0, 2), np.float32)
        side, centers = recover(frame, q, wire, geometry_models or {}, device)
    else:
        wire_cfg = model.cfg
        if 'xyz_compression' in h:
            if h['xyz_compression'] != MORTON_XYZ:
                raise ValueError('unknown XYZ packet encoding')
            wire_cfg = replace(model.cfg, position_compression=MORTON_XYZ)
        side = decode_positions(frame, q.to(device), wire_cfg)
        centers = side
    symbols = np.load(packet/'received.npy', mmap_mode='r', allow_pickle=False)
    rates = torch.tensor(cfg.rates)
    total = int(rates[q].sum())
    if symbols.dtype != np.float32 or symbols.shape != (total, 2) or not np.isfinite(symbols).all():
        raise ValueError('invalid analogue payload')
    scales = (packet/'scales.bin').read_bytes()
    magic = f'SCE{cfg.layer_count}'.encode('ascii')
    rows = []; offset = symbol_offset = scale_offset = 0
    groups = getattr(model, 'spatial_eval_groups', 1) if filter_received is None and centers is side else 1
    pending = []

    def decode():
        signal, gains, tiers, xyz = pending[0] if len(pending) == 1 else map(torch.cat, zip(*pending))
        y, _ = model.receive(signal, gains, tiers, xyz, h['snr_db'], **receiver_options)
        pred = model.decode_received(y, tiers, xyz, receiver_options.get('noise_variance'))
        if centers is not side:
            pred = torch.cat((pad_rows(centers[offset:offset+n], lengths), pred[..., 3:]), -1)
        rows.append(to_raw(pred[tiers > 0], geometry, model).cpu())
        pending.clear()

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
        if pending and signal.shape[1:] != pending[0][0].shape[1:]:
            decode()
        pending.append((signal, gains, tiers, xyz))
        if len(pending) == groups:
            decode()
        offset += n; symbol_offset += count; scale_offset += length
    if pending:
        decode()
    if symbol_offset != total or scale_offset != len(scales):
        raise ValueError('trailing or missing packet bytes')
    return torch.cat(rows)
