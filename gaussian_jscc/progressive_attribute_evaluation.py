"""Paired prefix evaluation, serialized accounting and actual side delivery."""
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import tempfile

import torch

from comparison_baselines.digital_link import LinkConfig
from comparison_baselines.side_information_accounting import side_information_cost
from comparison_baselines.run import _execute
from .data import to_raw
from .digital_side_delivery import transmit_sides
from .modular_experiment import json_write
from .position_delivery import delivered_positions
from .progressive_attribute_channel import sender_batches
from .progressive_attribute_packet import export_packet, packet_metadata, receive_packet
from .progressive_attribute_supervision import assess_attributes, summarize_attribute_recovery
from .render_objective import image_metrics
from .semantic_attribute_metrics import save_image


def layout_for(scene, layer, seed, *, layers=8):
    # Draw once in Morton order: evaluation layouts survive batching changes.
    g = torch.Generator().manual_seed(seed)
    values = (torch.randint(1, layers+1, (len(scene.raw),), generator=g) if layer == 'mixed'
              else torch.full((len(scene.raw),), int(layer), dtype=torch.long))
    rows, offset = [], 0
    for ids in scene.group_ids:
        valid = ids >= 0; n = int(valid.sum())
        q = torch.zeros_like(ids)
        q[valid] = values[offset:offset+n]; offset += n
        rows.append(q)
    return rows


@torch.no_grad()
def decode_cached(model, scene, cached, layouts, snr, seed, *, noiseless=False, clean=False, neighbor=True,
                  record_symbols=False, condition_snr=None, q2_proxies=None):
    if record_symbols and (clean or not noiseless):
        raise ValueError('symbol statistics require a uniform finite noiseless prefix')
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    model.eval(); model.set_scene_geometry(scene.geometry)
    rows, squared, count, energy, symbols = [], 0., 0, 0., 0
    wire_sse, wire_count = 0., 0
    symbol_sum, symbol_products, symbol_points = 0., 0., 0
    rates = torch.as_tensor(model.layer_config.rates, device=device)
    for data, q, first_block, proxy in sender_batches(cached, layouts, q2_proxies):
        data, q = data.to(device), q.to(device)
        f, y, active = data[..., :59], data[..., 59:], q > 0
        if clean:
            yh = y
            pred = model.semantic.decode(y, active, delivered_positions(f[..., :3], q, model.cfg))
        else:
            pred, yh, wire = model.forward_cached(f, y, q, snr, noiseless=noiseless,
                                                  generator=generator, neighbor=neighbor, condition_snr=condition_snr,
                                                  first_block=first_block, q2_proxy=proxy)
            n = int(rates[q].sum())
            energy += float(wire['transmitted_power'])*n; symbols += n
            if 'restored' in wire:
                tier = int(q.max())
                lo, hi = model.prefix_widths[tier-1:tier+1] if tier else (0, 0)
                active_segment = q == tier
                diff = (wire['restored'][..., lo:hi]-wire['transmitted'][..., lo:hi])[active_segment]
                wire_sse += float(diff.square().sum())
                wire_count += diff.numel()
            if record_symbols:
                z = wire['received'][active].double()
                if z.numel() != 2*n:
                    raise ValueError('symbol statistics require a uniform finite noiseless prefix')
                symbol_sum = symbol_sum + z.sum(dim=0)
                symbol_products = symbol_products + z.T @ z
                symbol_points += len(z)
        squared += float((yh[active]-y[active]).square().sum()); count += int(active.sum())*y.shape[-1]
        rows.append(to_raw(pred[active], scene.geometry, model).cpu())
    diagnostics = dict(latent_mse=squared/max(1, count), transmitted_power=energy/max(1, symbols))
    if wire_count:
        diagnostics['increment_wire_mse'] = wire_sse/wire_count
    if record_symbols:
        # Every consecutive pair belongs to one transmitted complex symbol.
        mean = symbol_sum.cpu()/symbol_points
        second_moment = symbol_products.cpu()/symbol_points
        covariance = second_moment - torch.outer(mean, mean)
        spectrum = torch.linalg.eigvalsh(covariance).clamp_min(0).flip(0)
        fractions = spectrum/spectrum.sum().clamp_min(torch.finfo(spectrum.dtype).tiny)
        positive = fractions[fractions > 0]
        diagnostics['symbols'] = dict(
            points=symbol_points,
            mean_power_by_symbol=second_moment.diag().reshape(-1, 2).sum(1).tolist(),
            centered_power_by_symbol=covariance.diag().clamp_min(0).reshape(-1, 2).sum(1).tolist(),
            real_covariance_eigenvalues=spectrum.tolist(),
            real_covariance_effective_rank=float((-(positive*positive.log()).sum()).exp()) if positive.numel() else 0.)
    return torch.cat(rows), diagnostics


@torch.no_grad()
def render_metrics(raw, model, scene, cameras, perceptual, image_dir=None, *, extra_references=None):
    from .rendering import render
    device = next(model.parameters()).device
    raw = raw.to(device)
    if not torch.isfinite(raw).all():
        raise RuntimeError('nonfinite reconstructed Gaussian attributes')
    references = {name: target.to(device) for name, target in (extra_references or {}).items()}
    views = []
    for index, camera in enumerate(cameras):
        image = render(raw, camera, scene.degree, scene.white_background)
        source = scene.reference.get(camera, device)
        photo = camera.original_image[:3].to(device)
        row = dict(view=str(camera.image_name))
        for prefix, target in [('source', source), ('photo', photo)]:
            m = image_metrics(image, target)
            if perceptual is not None:
                m['lpips'] = perceptual(image, target)
            row.update({prefix+'_'+k: v for k, v in m.items()})
        for prefix, reference in references.items():
            target = render(reference, camera, scene.degree, scene.white_background)
            row[prefix+'_mse'] = float((image-target).square().mean())
        views.append(row)
        if image_dir is not None and index in (0, len(cameras)//2):
            save_image(Path(image_dir)/f'{index:03d}.png', image)
            save_image(Path(image_dir)/f'{index:03d}_source.png', source)
            save_image(Path(image_dir)/f'{index:03d}_photo.png', photo)
    return dict(views=views, **{k: sum(v[k] for v in views)/len(views) for k in views[0] if k != 'view'})


def deliver_packet(model, sender, receiver, folder, packet_raw, cost, metrics, args, trial):
    config = LinkConfig(device=args.digital_device)

    def runner(src, dst, report, link_seed):
        params = ['transmit', '--source', src, '--destination', dst, '--report', report,
                  '--snr-db', args.snr, '--seed', link_seed]
        params += [item for k, v in asdict(config).items() for item in ('--'+k.replace('_', '-'), v)]
        _execute(args.digital_python, 'comparison_baselines.digital_link', params, folder/'link.log')
        return json.loads(Path(report).read_text(encoding='utf8'))

    link = transmit_sides(sender, receiver, folder/'links', config, args.snr, args.seed+100000+3*trial, runner)
    if link['side_channel_uses'] != cost['side_channel_uses']:
        raise RuntimeError('actual side usage differs from serialized cost')
    delivered = dict(status=link['status'], total_channel_uses=cost['total_channel_uses'],
                     side_link_simulated=True, streams=link['streams'], metrics=None)
    if link['status'] == 'success':
        shutil.copyfile(sender/'received.npy', receiver/'received.npy')
        recovered = receive_packet(model, receiver)
        torch.testing.assert_close(recovered, packet_raw, atol=0, rtol=0)
        delivered['metrics'] = {k: v for k, v in metrics.items() if k.startswith(('source_', 'photo_'))}
        delivered['quality_basis'] = 'received-file decode equals the rendered packet tensor exactly'
    return delivered


def assess(model, scene, cached, args, out, *, scope, layers, perceptual=None,
           actual=False, core_comparison=False, detailed_attributes=False, condition_snr=None,
           paths=('finite_noiseless', 'awgn'), frozen_rows=None, q2_proxies=None,
           paired_reconstruction=False, wire_ablation=False):
    if frozen_rows and (scope != 'validation' or actual or core_comparison or detailed_attributes):
        raise ValueError('frozen-prefix reuse is only supported for staged validation')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cameras = scene.val_cameras if scope == 'validation' else scene.test_cameras
    rows = []
    identity = model.identity()
    record_symbols = getattr(args, 'record_symbol_diagnostics', False)
    record_attributes = args.grouped_attribute_supervision or record_symbols or detailed_attributes
    if paired_reconstruction and (frozen_rows or paths != ('finite_noiseless', 'awgn')):
        raise ValueError('paired reconstruction requires both receive paths in order')
    device = next(model.parameters()).device
    # Only frozen semantics can reuse a clean render across optimizer updates.
    clean_cache = getattr(scene, '_progressive_clean_metrics', {})
    frozen_semantics = not any(p.requires_grad for p in model.semantic.parameters())
    clean_metrics = clean_cache.get(scope) if frozen_semantics else None
    clean_raw = None
    if clean_metrics is None or paired_reconstruction or (detailed_attributes and
                                 'details' not in clean_metrics.get('attribute_errors', {})):
        clean, _ = decode_cached(model, scene, cached, layout_for(scene, 1, args.seed), args.snr,
                                 args.seed+1000, clean=True)
        clean_metrics = render_metrics(clean, model, scene, cameras, perceptual)
        if record_attributes:
            clean_metrics['attribute_errors'] = assess_attributes(clean, scene.raw, cameras, device,
                                                                  detailed=detailed_attributes)
        if frozen_semantics:
            clean_cache[scope] = clean_metrics
            scene._progressive_clean_metrics = clean_cache
        if paired_reconstruction:
            clean_raw = clean
        del clean
    json_write(out/'clean.json', dict(scene=scene.name, scope=scope, **clean_metrics))
    for layer in layers:
        layouts = layout_for(scene, layer, args.seed+700001, layers=model.layer_config.layer_count)
        symbols = layer if layer == 'mixed' else model.layer_config.rates[layer]
        previous = frozen_rows.get(layer) if frozen_rows else None
        if previous:
            # The compressed metadata includes the full model ID and the mixed-neighbor flag.
            qs = torch.full((len(scene.raw),), layer, dtype=torch.long)
            metadata = packet_metadata(model, scene, qs, condition_snr, cached[0].shape[0], identity)
        finite_raw = None
        for path in paths:
            trials = 1 if path == 'finite_noiseless' else args.trials
            for trial in range(trials):
                folder = out/str(layer)/path/str(trial)
                folder.mkdir(parents=True, exist_ok=True)
                result = folder/'result.json'
                seed = args.seed+1000+trial
                if result.exists():
                    import json
                    row = json.loads(result.read_text(encoding='utf8'))
                    condition = args.snr if condition_snr is None else condition_snr
                    if (row['codec_id'] != identity or row['snr_db'] != args.snr or
                            row.get('condition_snr_db', row['snr_db']) != condition or
                            actual and path == 'awgn' and 'actual_delivery' not in row or
                            paired_reconstruction and 'versus_clean_mse' not in row):
                        raise ValueError('evaluation resume model, SNR or delivery mode changed')
                    if detailed_attributes and 'details' not in row.get('attribute_errors', {}):
                        # Old checkpoints may have completed this trial before detailed logging was added.
                        with tempfile.TemporaryDirectory(prefix='attribute-', dir=folder) as tmp:
                            packet = Path(tmp)/'sender'
                            export_packet(model, scene, cached, layouts, args.snr, seed, packet,
                                          noiseless=path == 'finite_noiseless', condition_snr=condition_snr,
                                          q2_proxies=q2_proxies)
                            raw = receive_packet(model, packet)
                        measured_attrs = assess_attributes(raw, scene.raw, cameras, device, detailed=True)
                        if 'attribute_errors' in row:
                            row['attribute_errors']['details'] = measured_attrs['details']
                        else:
                            row['attribute_errors'] = measured_attrs
                        json_write(result, row)
                        del raw
                    if paired_reconstruction and path == 'finite_noiseless':
                        finite_raw, _ = decode_cached(model, scene, cached, layouts, args.snr, seed,
                            noiseless=True, condition_snr=condition_snr, q2_proxies=q2_proxies)
                    rows.append(row)
                    continue
                if previous:
                    old = previous[path, trial]
                    measured = dict(old['packet_measured'], metadata_bytes=len(metadata))
                    row = dict(old, codec_id=identity, packet_measured=measured,
                               accounting=side_information_cost(measured))
                    json_write(result, row)
                    rows.append(row)
                    continue
                raw, diagnostics = decode_cached(model, scene, cached, layouts, args.snr,
                    seed, noiseless=path == 'finite_noiseless', condition_snr=condition_snr,
                    record_symbols=record_symbols and path == 'finite_noiseless' and layer != 'mixed',
                    q2_proxies=q2_proxies)
                with tempfile.TemporaryDirectory(prefix='packet-', dir=folder) as tmp:
                    sender, receiver = Path(tmp)/'sender', Path(tmp)/'receiver'
                    measured, cost = export_packet(model, scene, cached, layouts, args.snr, seed, sender,
                                                  noiseless=path == 'finite_noiseless', condition_snr=condition_snr,
                                                  q2_proxies=q2_proxies)
                    packet_raw = receive_packet(model, sender)
                    torch.testing.assert_close(packet_raw, raw, atol=2e-5, rtol=1e-5)
                    extra = {}
                    if paired_reconstruction:
                        extra['versus_clean'] = clean_raw
                        if path == 'finite_noiseless':
                            finite_raw = packet_raw
                        else:
                            extra['versus_finite'] = finite_raw
                    row = dict(scene=scene.name, scope=scope, layer=layer, path=path, trial=trial,
                        seed=seed, snr_db=args.snr, codec_id=identity, diagnostics=diagnostics,
                        accounting=cost, packet_measured=measured,
                        packet_max_error=float((packet_raw-raw).abs().max()),
                        **render_metrics(packet_raw, model, scene, cameras, perceptual,
                            folder/'images' if scope == 'test' and trial == 0 and path == 'awgn' else None,
                            **({'extra_references': extra} if extra else {})))
                    if wire_ablation and path == 'awgn':
                        row['wire_ablation'] = {}
                        try:
                            for mode in ('raw', 'pointwise'):
                                model.wire_repair.mode = mode
                                alternative, diag = decode_cached(model, scene, cached, layouts, args.snr, seed,
                                                                  condition_snr=condition_snr)
                                quality = render_metrics(alternative, model, scene, cameras, None)
                                row['wire_ablation'][mode] = dict(diagnostics=diag, source_psnr=quality['source_psnr'],
                                                                  photo_psnr=quality['photo_psnr'])
                        finally:
                            model.wire_repair.mode = 'full'
                    if record_attributes:
                        row['attribute_errors'] = assess_attributes(packet_raw, scene.raw, cameras, device,
                                                                    detailed=detailed_attributes)
                    if condition_snr is not None:
                        row['condition_snr_db'] = condition_snr
                    if actual and path == 'awgn':
                        row['actual_delivery'] = deliver_packet(model, sender, receiver, folder, packet_raw,
                                                                cost, row, args, trial)
                    if core_comparison and bool(model.neighbor_enabled):
                        core, _ = decode_cached(model, scene, cached, layouts, args.snr, seed,
                            noiseless=path == 'finite_noiseless', neighbor=False, condition_snr=condition_snr,
                            q2_proxies=q2_proxies)
                        row['core_metrics'] = render_metrics(core, model, scene, cameras, perceptual)
                json_write(result, row); rows.append(row)
                print(f'{scope} {scene.name} k={symbols} '
                      f'{path} trial={trial}: PSNR={row["source_psnr"]:.4f}, '
                      f'photo={row["photo_psnr"]:.4f}, cost={cost["total_channel_uses"]/1e6:.5f}M', flush=True)
    json_write(out/'summary.json', dict(rows=rows, clean=clean_metrics, scope=scope,
        quality_conditioning='main metrics assume reliable side files; actual_delivery reports successes and failures separately'))
    if detailed_attributes:
        recovery = summarize_attribute_recovery(clean_metrics['attribute_errors'], rows, actual)
        json_write(out/'attribute_recovery.json', dict(scene=scene.name, scope=scope, codec_id=identity,
                                                       snr_db=args.snr, **recovery))
    return rows
