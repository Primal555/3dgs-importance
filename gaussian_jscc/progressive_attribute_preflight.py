"""Small real-device prefix/packet checks before any optimizer updates."""
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch

from .optimization import preserved_rng
from .position_delivery import delivered_positions
from .progressive_attribute_evaluation import decode_cached
from .progressive_attribute_packet import export_packet, receive_packet


@torch.no_grad()
def verify_execution(model, scene, cached, args, out, *, max_layer=None):
    device = next(model.parameters()).device
    model.eval(); model.set_scene_geometry(scene.geometry)
    data = cached[0][:2]
    ids = scene.group_ids[0][:2]
    active = ids >= 0
    layers = model.layer_config.layer_count if max_layer is None else max_layer
    q = torch.zeros_like(ids)
    # Even a tiny fixture must exercise the highest stage.
    q[active] = torch.arange(int(active.sum())) % layers+1
    if model.layer_config.attribute_context:
        from .attribute_context_layout import masked_batch
        q[active & (torch.arange(q.shape[1])[None] % 7 == 2)] = 0
    last_row, last_col = active.nonzero()[-1]
    q[last_row, last_col] = layers
    if model.layer_config.attribute_context:
        data = masked_batch(model, data, q)
    sample = SimpleNamespace(groups=[data[..., :59]], group_ids=[ids], geometry=scene.geometry,
                             raw=scene.raw[:int(active.sum())], name=scene.name)
    y = data[..., 59:].to(device); q_device = q.to(device)
    errors = []
    with preserved_rng(device):
        xyz = delivered_positions(data[..., :3].to(device), q_device, model.cfg)
        full, full_scales = model.encode(y, q_device, args.snr, xyz=xyz)
        for layer in range(1, layers+1):
            opts = dict(delivery_plan=q_device) if model.layer_config.joint_direction else {}
            z, scales = model.encode(y, q_device.clamp_max(layer), args.snr, xyz=xyz, **opts)
            prefix = full[..., :model.prefix_widths[layer]]
            torch.testing.assert_close(z, prefix, atol=2e-6, rtol=1e-6)
            if opts:
                # 截断接收的前缀时仍然使用同一份交付计划，包括原物理块的行序。
                checked = model.undo_protection(prefix, plan=q_device, variance=0.)
                torch.testing.assert_close(checked, model.undo_protection(full, plan=q_device, variance=0.)[
                    ..., :model.prefix_widths[layer]], atol=2.e-6, rtol=1.e-6)
            torch.testing.assert_close(scales, full_scales[:, :layer], atol=0, rtol=0)
            errors.append(float((z-prefix).abs().max()))
        with tempfile.TemporaryDirectory(prefix='execution-', dir=out) as directory:
            folder = Path(directory)/'packet'
            _, cost = export_packet(model, sample, [data], [q], args.snr, args.seed+991, folder)
            recovered = receive_packet(model, folder)
            original, _ = decode_cached(model, sample, [data], [q], args.snr, args.seed+991)
            torch.testing.assert_close(recovered, original, atol=2e-5, rtol=1e-5)
    scope = ('fixed q1 delivery; source-free received-file reconstruction' if layers == 1 else
             'same fixed mixed delivery plan; cap received prefix; source-free received-file reconstruction')
    return dict(status='passed', device=str(device), layers=layers,
        maximum_prefix_error=max(errors), packet_max_error=float((recovered-original).abs().max()),
        actual_packet_complex_uses=cost['total_channel_uses'], scope=scope)
