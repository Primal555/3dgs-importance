"""Evaluate in-band tier association and XYZ on a frozen mixed-tier deployment."""
import argparse
import hashlib
import importlib.util
import json
import math
import struct
import zlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from comparison_baselines.side_information_accounting import side_information_cost
from . import xyz_lossless
from .data import Geometry, load_tiers, morton_order, read_ply, to_features
from .modular_config import ModularCodecConfig
from .position_delivery import delivered_positions
from .progressive_attribute_packet import packet_metadata, scale_frame
from .progressive_attribute_channel import LayerConfig, LayeredAttributeCodec
from .semantic_attribute_codec import SemanticAttributeCodec
from .sibling_center_positions import (CenterProfile, CenterRanges, center_schedule, decode_center_phases,
                                       pack_directory as pack_center_directory)
from .sibling_control import LayoutWaveform, control_uses
from .sibling_delivery import make_directory, noisy_control, pack_attributes, receive
from .sibling_geometry import BLOCK, decode_layout, encode_layout, group_starts, join_centers
from .sibling_local_positions import LocalProfile, LocalRanges, TAIL_QUANTILE, schedule, wrap_directory
from .sibling_position_channel import RATES, ROOT_PAGE, PositionProfile, analyze, complex_noise, tree_sizes
from .transport import decode_metadata


def calibration(ply, seed, *, local=False, centers=False):
    vertex = PlyData.read(str(ply))['vertex'].data
    xyz = torch.from_numpy(np.stack([vertex[a] for a in ('x', 'y', 'z')], axis=1).astype(np.float32))
    geom = Geometry.fit(xyz, 16)
    grid = geom.quantize(xyz).numpy()
    unit = grid[morton_order(grid)] / 65535.
    counts = np.minimum(BLOCK, len(unit) - np.arange(0, len(unit), BLOCK))
    bands = analyze(unit, counts)
    base = PositionProfile.fit([bands], seed)
    if not local and not centers:
        return base
    fine = LocalProfile.fit(base, bands, counts, geom.span.numpy(), seed+40121)
    return CenterProfile.fit(fine, bands, counts, geom.span.numpy(), seed+50231) if centers else fine


def endpoint(run, teacher):
    saved = torch.load(run/'checkpoints/final.pt', map_location='cpu', weights_only=True)
    plan = saved['plan']
    slot = plan['semantic_slot']
    model = LayeredAttributeCodec(SemanticAttributeCodec(slot['arm'], ModularCodecConfig.from_dict(slot['config'])),
                                  LayerConfig(**plan['channel']))
    model.load_state_dict(saved['state'])
    identity = model.identity()
    expected = json.loads((teacher/'plan.json').read_text(encoding='utf8'))['source']['codec_id']
    if identity != expected or tuple(model.layer_config.rates) != (0, 8, 24, 48):
        raise ValueError('teacher and frozen attribute codec differ')
    return model.eval().requires_grad_(False), plan, identity


def teacher_tiers(teacher, count, identity, record):
    file = teacher/'deployment/selected_tiers.npy'
    q = load_tiers(file, count).numpy()
    digest = hashlib.sha256(q.astype(np.uint8).tobytes()).hexdigest()
    archived = json.loads((teacher/'evaluation/selected/metrics.json').read_text(encoding='utf8'))['identity']
    if (archived['codec_id'] != identity or archived['tier_sha256'] != digest
            or archived['views'] != record['test_view_names']):
        raise ValueError('archived tier map, model or evaluation cameras differ')
    return q, dict(tier_sha256=digest, tier_map_sha256=hashlib.sha256(file.read_bytes()).hexdigest())


@torch.inference_mode()
def source_symbols(raw, model, geometry, q, batch, *, retained_only=False):
    features, _ = to_features(raw, geometry, model)
    padding = (-len(q)) % BLOCK
    features = F.pad(features, (0, 0, 0, padding)).reshape(-1, BLOCK, features.shape[-1])
    tiers = F.pad(torch.from_numpy(q.astype(np.int64)), (0, padding)).reshape(-1, BLOCK)
    symbols = np.zeros((len(q) + padding, 48), np.complex64)
    gains = np.ones((len(tiers), 3), np.float32)
    model.set_scene_geometry(geometry)
    for ib in range(0, len(tiers), batch):
        features_b, tiers_b = features[ib:ib+batch], tiers[ib:ib+batch]
        if not tiers_b.any():
            continue
        # The historical receiver's encoder caches y before the teacher selects the q0 rows.
        slots = torch.arange(len(tiers_b) * BLOCK).reshape(-1, BLOCK) + ib * BLOCK
        y = model.semantic.encode(features_b, tiers_b > 0 if retained_only else slots < len(q))
        unit = delivered_positions(features_b[..., :3], tiers_b, model.cfg)
        z, scale = model.encode(y, tiers_b, 10., first_block=ib, xyz=unit)
        zz = z.contiguous().numpy().view(np.complex64).reshape(len(y) * BLOCK, -1)
        symbols[ib*BLOCK:(ib+len(y))*BLOCK, :zz.shape[-1]] = zz
        gains[ib:ib+len(y), :scale.shape[1]] = scale.numpy()
    return symbols[:len(q)], gains


@torch.inference_mode()
def inspect_attributes(received, model, source, ids, sample, variance):
    # The decoder uses only packet positions, symbols, gains and group boundaries.
    # Source indices below are evaluator-only; they identify matched rows for scoring.
    counts, tiers = received.counts, received.tiers
    geom = Geometry(received.bounds[:3], received.bounds[3:], 16)
    model.set_scene_geometry(geom)
    starts = np.cumsum(counts) - counts
    selected = np.linspace(0, len(counts) - 1, min(len(counts), sample), dtype=int)
    records = []
    for ib in selected:
        n = int(counts[ib])
        if not n:
            continue
        rows = slice(starts[ib], starts[ib] + n)
        q = torch.from_numpy(tiers[rows].astype(np.int64))[None]
        k = int(q.max())
        z = received.attributes[rows, :[0, 8, 24, 48][k]].copy().view(np.float32)
        gain = torch.from_numpy(received.gains[ib:ib+1, :k])
        xyz = torch.from_numpy(received.unit[rows].astype(np.float32))[None]
        y, _ = model.receive(torch.from_numpy(z)[None], gain, q, xyz, 10., noise_variance=variance)
        output = model.semantic.decode(y, q > 0, xyz)[0, :, 3:]
        target = (source[ids[rows], 3:] - model.attr_mean) / model.attr_std
        records.append((output - target).square().mean(-1).numpy())
    errors = np.concatenate(records)
    return dict(blocks=len(records), points=len(errors), standardized_attribute_mse=float(errors.mean()))


def cameras(source, record):
    # Load COLMAP math directly, so a CPU audit does not import the CUDA rasterizer.
    path = Path(__file__).resolve().parents[1]/'scene/colmap_loader.py'
    spec = importlib.util.spec_from_file_location('sibling_colmap_io', path)
    colmap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(colmap)
    sparse = source/'sparse/0'
    intr = colmap.read_intrinsics_binary(sparse/'cameras.bin')
    images = {Path(img.name).stem: img for img in colmap.read_extrinsics_binary(sparse/'images.bin').values()}
    result = {}
    for name in record['test_view_names']:
        img = images[name]
        camera = intr[img.camera_id]
        if camera.model not in ('PINHOLE', 'SIMPLE_PINHOLE'):
            raise ValueError('projection audit requires undistorted pinhole RGB')
        path = source/(record.get('images') or 'images')/Path(img.name).name
        with Image.open(path) as photo:
            size = photo.size
        result[name] = evaluation_camera(camera, img, size, record['resolution'], path)
    return result


def evaluation_camera(camera, img, photo_size, resolution, path):
    from utils.graphics_utils import getProjectionMatrix, getProjectionMatrixCenterShift, getWorld2View2
    fx, fy = camera.params[:2] if camera.model == 'PINHOLE' else (camera.params[0],) * 2
    cx, cy = camera.params[-2:]
    w, h = photo_size
    if resolution in (1, 2, 4, 8):
        scale = resolution
        width, height = round(w / scale), round(h / scale)
    else:
        scale = max(1., w / 1600.) if resolution == -1 else w / resolution
        width, height = int(w / scale), int(h / scale)
    fovx, fovy = 2 * math.atan(camera.width / (2*fx)), 2 * math.atan(camera.height / (2*fy))
    if .3 < cx/scale/width < .7 and .3 < cy/scale/height < .7:
        projection_matrix = getProjectionMatrixCenterShift(.01, 100., cx/scale, cy/scale, fx/scale, fy/scale,
                                                           width, height)
    else:
        projection_matrix = getProjectionMatrix(.01, 100., fovx, fovy)
    rotation = img.qvec2rotmat()
    view = torch.from_numpy(getWorld2View2(rotation.T, img.tvec)).T
    return SimpleNamespace(image_width=width, image_height=height, FoVx=fovx, FoVy=fovy, photo_path=path,
                           world_view_transform=view, full_proj_transform=view @ projection_matrix.T,
                           camera_center=view.inverse()[3, :3], rotation=rotation, translation=img.tvec,
                           focal=np.array([width*projection_matrix[0, 0].item(), height*projection_matrix[1, 1].item()])*.5,
                           principal=(np.array([width, height])*(1+projection_matrix[:2, 2].numpy())-1)*.5)


def projection(source, estimate, views):
    out = []
    for name, camera in views.items():
        width, height = camera.image_width, camera.image_height
        def project(xyz):
            p = xyz @ camera.rotation.T + camera.translation
            depth = p[:, 2]
            xy = p[:, :2] / np.maximum(depth, 1e-12)[:, None] * camera.focal + camera.principal
            inside = (depth > .2) & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
            return xy, inside, depth > .2

        xy, visible, _ = project(source)
        recovered, inside, front = project(estimate)
        both = visible & front
        error = np.linalg.norm(recovered[both] - xy[both], axis=1)
        out.append(dict(view=name, width=width, height=height, in_frustum=int(visible.sum()), behind=int((visible & ~front).sum()),
                        outside=int((visible & ~inside).sum()), over_one_pixel=int((error > 1).sum()),
                        p99_pixels=float(np.quantile(error, .99)) if len(error) else None))
    return dict(views=out, worst_view_p99_pixels=max(v['p99_pixels'] for v in out if v['p99_pixels'] is not None),
                fraction_over_one_pixel_or_behind=sum(v['over_one_pixel'] + v['behind'] for v in out)
                / sum(v['in_frustum'] for v in out))


def geometry_error_components(delta, counts):
    """Orthogonal squared errors on the same received burst; weighted by actual point count."""
    groups, pages = tree_sizes(counts)
    gstart = np.cumsum(groups) - groups
    pstart = np.cumsum(pages) - pages
    grouped = np.add.reduceat(delta, gstart, axis=0) / groups[:, None]
    weights = np.add.reduceat(groups, pstart)
    centers = np.add.reduceat(grouped * groups[:, None], pstart, axis=0) / weights[:, None]
    local = delta - np.repeat(grouped, groups, axis=0)
    between = grouped - np.repeat(centers, pages, axis=0)
    components = (np.sum(local ** 2), np.sum(groups[:, None] * between ** 2),
                  np.sum(weights[:, None] * centers ** 2))
    total = float(np.sum(delta ** 2))
    if not np.isclose(sum(components), total, rtol=1e-9, atol=1e-25):
        raise RuntimeError('position-error decomposition inconsistent with total SSE')
    return dict(zip(('within_sibling_group', 'between_groups_in_page', 'whole_page_translation'),
                    [float(x / total) if total else 0. for x in components]))


def digital_reference(grid, q, geometry, model, gains, batch, identity):
    """Serialize all three comparison streams; the ledger is not a digital-link simulation."""
    tier_tensor = torch.from_numpy(q)
    cfg = replace(model.cfg, position_compression='morton_xor_lzma')
    full = packet_metadata(model, SimpleNamespace(geometry=geometry), tier_tensor, 10., batch, identity,
                           position_cfg=cfg)
    header, archived_tiers = decode_metadata(full)
    np.testing.assert_array_equal(archived_tiers.numpy(), q)
    ordered, ids = encode_layout(q, siblings=False)
    head = json.dumps(header, sort_keys=True, separators=(',', ':')).encode()
    raw = struct.pack('<I', len(head)) + head + zlib.decompress(ordered[4:])
    compact = b'SGC1' + struct.pack('<I', zlib.crc32(raw)) + zlib.compress(raw, 9)
    coordinates = xyz_lossless.encode(grid[ids], 'morton_xor_lzma')
    np.testing.assert_array_equal(xyz_lossless.decode(coordinates, len(ids)), grid[ids])
    blocks = F.pad(tier_tensor, (0, (-len(q)) % BLOCK)).reshape(-1, BLOCK)
    scale_rows = torch.from_numpy(gains)
    scale_bytes = b''.join(scale_frame(scale_rows[i:i+batch, :int(blocks[i:i+batch].max())], blocks[i:i+batch])
                           for i in range(0, len(blocks), batch))
    uses = sum(int((q >= tier).sum()) * width for tier, width in ((1, 8), (2, 16), (3, 24)))
    return {name: side_information_cost(dict(payload_complex_symbols=uses, xyz_bytes=len(coordinates),
                                             metadata_bytes=len(meta), scale_stream_bytes=len(scale_bytes)))
            for name, meta in (('full_morton', full), ('compact_ordered', compact))}


def score(received, source_unit, ids, true_q, views):
    counts = received.counts
    xyz = source_unit[ids] * received.bounds[3:] + received.bounds[:3]
    got = received.unit * received.bounds[3:] + received.bounds[:3]
    error = np.linalg.norm(got - xyz, axis=1)
    starts = group_starts(counts)
    left = np.concatenate([(rows[:, None] + np.arange(0, w, 2)).ravel() for w, rows in starts.items() if w > 1])
    left = left[true_q[ids[left]] != true_q[ids[left + 1]]]
    d, dhat = xyz[left] - xyz[left + 1], got[left] - got[left + 1]
    distinct = np.any(d != 0, axis=1)
    flip = ((d * dhat).sum(axis=1) <= 0) & distinct
    # Score local donor sets on a fixed, spread-out sample of original blocks.
    offsets = np.cumsum(counts) - counts
    matched = total = 0
    for b in np.linspace(0, len(counts)-1, min(64, len(counts)), dtype=int):
        n = counts[b]
        if n < 2:
            continue
        sl = slice(offsets[b], offsets[b] + n)
        k = min(16, n)
        neighbors = [cKDTree(positions[sl]).query(positions[sl], k=k)[1] for positions in (xyz, got)]
        for lhs, rhs in zip(*neighbors):
            matched += len(set(lhs) & set(rhs))
        total += n * k
    return dict(tier_mismatches=int(np.count_nonzero(received.tiers != true_q[ids])),
                xyz16_exact=received.exact_xyz16, xyz16_points_changed=int(np.any(
                    np.rint(received.unit * 65535) != np.rint(source_unit[ids] * 65535), axis=1).sum()),
                world_rmse=float(np.sqrt(np.mean(error**2))), world_p99=float(np.quantile(error, .99)),
                world_p999=float(np.quantile(error, .999)), world_max=float(error.max()),
                world_squared_error_fraction=geometry_error_components(got - xyz, counts),
                distinct_mixed_pairs=int(distinct.sum()), tied_mixed_pairs=int((~distinct).sum()),
                reversed_mixed_pairs=int(flip.sum()), neighbor_overlap_16_including_self=matched / total,
                screen=projection(xyz, got, views))


def fine_error_rows(bands, recovered, counts, span, tail_ranges):
    got = analyze(recovered, counts)
    details = []
    for level, increments in enumerate(tail_ranges.increments):
        long = (increments > 0).any(axis=1)
        error = (((got[level] - bands[level]) * span) ** 2).sum(axis=1)
        lengths = np.linalg.norm(bands[level] * span, axis=1)
        outlier = lengths >= np.quantile(lengths, .99) if len(lengths) else np.empty(0, bool)
        details.append(dict(vectors=len(error), flagged_vectors=int(long.sum()),
                            flagged_axes=int((increments > 0).sum()), ordinary_sse=float(error[~long].sum()),
                            flagged_sse=float(error[long].sum()), longest_one_percent_sse=float(error[outlier].sum())))
    return details


def group_center_diagnosis(source, recovered, counts, bounds, views):
    """Offline substitutions using source XYZ to separate translation and internal shape on screen."""
    groups, _ = tree_sizes(counts)
    delta = (recovered-source) * bounds[3:]
    starts = np.cumsum(groups)-groups
    means = np.add.reduceat(delta, starts, axis=0)/groups[:, None]
    translation = np.repeat(means, groups, axis=0)
    reference = source*bounds[3:] + bounds[:3]
    result = {}
    for name, error in (('perfect_group_centers', delta-translation), ('perfect_within_groups', translation)):
        screen = projection(reference, reference+error, views)
        result[name] = dict(world_rmse=float(np.sqrt(np.mean((error**2).sum(axis=1)))),
                            over_one_pixel_or_behind=screen['fraction_over_one_pixel_or_behind'])
    return result


def center_error(source, received, counts, span):
    """Measure common translation of real point groups and each transmitted center layer."""
    groups, pages = tree_sizes(counts)
    delta = received - source
    means = np.add.reduceat(delta, np.cumsum(groups)-groups, axis=0)/groups[:, None]
    lengths = np.linalg.norm(means*span, axis=1)
    center_bands = analyze(delta, counts)[3:]
    center_bands[-1] += 1.  # analyze maps absolute position zero to -1.
    zero = [np.zeros_like(b) for b in center_bands]
    layers = []
    for i, b in enumerate(center_bands):
        one = zero.copy()
        one[i] = b*.5
        shift = join_centers(one[-1], one[:-1], pages, ROOT_PAGE)*span
        layers.append(float(np.sqrt(np.average(np.sum(shift**2, axis=1), weights=groups))))
    return dict(group_count=len(groups), point_weighted_rmse=float(np.sqrt(np.average(lengths**2, weights=groups))),
                median_group_shift=float(np.median(lengths)), p99_group_shift=float(np.quantile(lengths, .99)),
                per_band_point_weighted_rmse=layers), np.repeat(means, groups, axis=0)


def center_receiver_diagnosis(profile, signal, counts, ranges, keep, source, bounds, views):
    """Replay the reference center symbols with only the receiver's phase search changed."""
    got = profile.receive(signal, counts, ranges, keep, center_decoder=decode_center_phases)
    stats, _ = center_error(source, got, counts, bounds[3:])
    xyz = source*bounds[3:] + bounds[:3]
    delta = (got-source)*bounds[3:]
    screen = projection(xyz, xyz+delta, views)
    return dict(centers=stats, world_rmse=float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
                over_one_pixel_or_behind=screen['fraction_over_one_pixel_or_behind'])


def check_reference(path, report, trials, base, *, arm='siblings', fine=None):
    archived = json.loads(path.read_text(encoding='utf8'))
    for key in ('scene', 'tier_sha256', 'codec_id', 'snr_db', 'seed', 'source_points', 'live_points'):
        if archived[key] != report[key]:
            raise ValueError('reference audit differs in ' + key)
    prior = archived['paths'][arm]
    if archived['status'] != 'complete' or len(prior['trials']) != trials + 1:
        raise ValueError('incomplete or unmatched reference trials')
    with np.load(path.parent/'position_profile.npz') as shared:
        for key in ('scales', 'ratios'):
            np.testing.assert_array_equal(shared[key], getattr(base, key))
        if fine is not None:
            np.testing.assert_array_equal(shared['local_alpha'], fine.alpha)
            np.testing.assert_array_equal(shared['local_ratios'], fine.ratios)
    return prior


def run(args):
    if args.calibration_ply.resolve() == args.ply.resolve():
        raise ValueError('fit the geometry code on a separate scene')
    if args.trials < 1 or args.attribute_blocks < 1 or args.threads < 1:
        raise ValueError('positive trials, attribute sample and CPU thread count required')
    centers = args.center_reference is not None
    reference = args.center_reference if centers else args.local_reference
    local = reference is not None
    if args.render_all_noise and (not centers or not args.render_views):
        raise ValueError('paired rendering across noise trials requires a center reference and test views')
    if local and (args.out/'audit.json').resolve() == reference.resolve():
        raise ValueError('local range audit requires a separate result directory')
    if args.render_views and not local:
        raise ValueError('paired finite-geometry rendering needs a local-range reference run')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        profile = calibration(args.calibration_ply, args.seed, local=local, centers=centers)
        fine = profile.local if centers else profile
        base = fine.base if local else profile
        extras = dict(local_alpha=fine.alpha, local_ratios=fine.ratios) if local else {}
        if centers:
            extras.update(center_alpha=profile.alpha, center_ratios=profile.ratios)
        np.savez(args.out/'position_profile.npz', scales=base.scales, ratios=base.ratios, **extras)
        model, plan, identity = endpoint(args.run, args.teacher)
        raw, degree = read_ply(args.ply)
        geom = Geometry.fit(raw[:, :3], 16)
        record = plan['scene_records'][args.scene]
        if geom.to_dict() != record['geometry'] or len(raw) != record['source_gaussians']:
            raise ValueError('scene geometry differs from endpoint')
        grid = geom.quantize(raw[:, :3]).numpy()
        order = morton_order(grid)
        unit = grid[order] / 65535.
        raw = raw[torch.from_numpy(order)]
        original_q, tier_identity = teacher_tiers(args.teacher, len(raw), identity, record)
        q = original_q[order]
        bounds = np.r_[geom.lower.numpy(), geom.span.numpy()]
        views = cameras(args.source, record)
        print('Encoding frozen attribute endpoint', flush=True)
        symbols, gains = source_symbols(raw, model, geom, q, record['blocks_per_batch'])
        control = LayoutWaveform()
        report = dict(scene=args.scene, status='running', **tier_identity,
                      codec_id=identity, source_points=len(raw), live_points=int(np.count_nonzero(q)),
                      snr_db=args.snr, seed=args.seed, paths={}, calibration_ply=str(args.calibration_ply),
                      grid_reference='source Morton XYZ16', strict_rule='global received XYZ16 SHA256',
                      geometry_profile='one held-out calibration scene; fixed 10 dB phase JSCC',
                      projection_scope='all archived test frusta; actual photo resizing and runtime camera projection; includes occluded centers',
                      control_channel='synchronous complex AWGN, unit energy, no ARQ; shared models preinstalled')
        report['digital_reference'] = digital_reference(grid[order], q, geom, model, gains,
                                                       record['blocks_per_batch'], identity)
        arms = [('local_range', True), ('local_escape', True)] if local else [('siblings', True), ('ordered', False)]
        if local:
            prior = check_reference(reference, report, args.trials, base, arm='local_escape' if centers else 'siblings',
                                    fine=fine if centers else None)
            cap = min(prior['uses']['total'], report['digital_reference']['compact_ordered']['total_channel_uses'])
            report.update(reference_audit=str(reference), total_use_cap=cap, tail_quantile=TAIL_QUANTILE,
                          local_alpha=fine.alpha.tolist(), local_ratios=fine.ratios.tolist(),
                          geometry_profile='shared Playroom phase fit; received per-block fine ranges')
        if centers:
            arms = [('protected_centers', True)]
            report.update(geometry_profile='Playroom fit; in-band ranges per 32 center details; joint phase-turn search',
                          center_alpha=profile.alpha.tolist(), center_ratios=profile.ratios.tolist(),
                          comparison_arm='local_escape', center_band_order='adjacent group pairs through page root')
        probe = None
        if args.render_views:
            from .sibling_render_probe import PairedRender
            print('Rendering original PLY on', args.render_views, 'test cameras', flush=True)
            probe = PairedRender(raw, views, degree, record['white_background'], args.render_views,
                                 args.archived_images)
            report['render_probe'] = dict(seed=args.seed+1000, source_png_checks=probe.anchor_checks,
                                          views=args.render_views, arms={}, cost_scope='diagnostic only',
                                          metric='mean per-view PSNR of unclipped RGB, paired attribute noise',
                                          source_photo_psnr=probe.source_photo_psnr)
            if centers and not args.render_all_noise:
                archived = json.loads(reference.read_text(encoding='utf8'))['render_probe']
                names = [item[0] for item in probe.targets]
                if (archived['seed'] != args.seed+1000 or [v['view'] for v in archived['arms']['local_escape']['views']] != names
                        or not np.isclose(probe.source_photo_psnr, archived['source_photo_psnr'], rtol=0, atol=1e-6)):
                    raise ValueError('paired rendering cameras or source images differ from center reference')
                for name in ('local_escape', 'exact_xyz'):
                    report['render_probe']['arms'][name] = archived['arms'][name]
        for name, sibling in arms:
            layout, ids = encode_layout(q, siblings=sibling)
            counts, tiers = decode_layout(layout)
            payload = make_directory(layout, bounds, gains, identity, base, unit[ids])
            bands = analyze(unit[ids], counts)
            clean_attrs = pack_attributes(symbols[ids], tiers)
            geo_uses = sum(3 * n * r for n, r in zip(map(len, bands), RATES))
            range_fields = {}
            if centers:
                ranges = CenterRanges.from_source(bands, counts)
                tail_ranges = ranges.fine
                old_payload = wrap_directory(payload, tail_ranges, fine, cap)
                old_control = control_uses(len(old_payload))
                old_keep, old_geo = schedule(tail_ranges, counts, cap-old_control-len(clean_attrs))
                if (old_control, old_geo, len(clean_attrs)) != tuple(prior['uses'][k] for k in ('control', 'xyz', 'attributes')):
                    raise ValueError('center reference ledger differs')
                directory_bytes = len(payload)
                payload, fine_bytes = pack_center_directory(payload, ranges, profile, cap)
                control_length = control_uses(len(payload))
                low, high, geo_uses = center_schedule(ranges, counts, cap, directory_bytes, fine_bytes,
                                                       control_length, len(clean_attrs))
                for a, b in zip(low, old_keep):
                    np.testing.assert_array_equal(a, b)
                keep = low, high
                fine_uses = old_geo - sum(3*len(b)*k for b, k in zip(bands[3:], RATES[3:]))
                range_fields = dict(extra_control_uses=control_length-old_control, retained_fine_uses=fine_uses,
                                    last_center_observations_removed=[int((~m).sum()) for m in high],
                                    center_range_bytes=len(ranges.serialize()))
            elif local:
                if control_uses(len(payload)) + geo_uses + len(clean_attrs) != prior['uses']['total']:
                    raise ValueError('reference source geometry or control ledger changed')
                ranges = LocalRanges.from_source(bands, counts, split=name == 'local_escape')
                tail_ranges = ranges if ranges.split else LocalRanges.from_source(bands, counts, split=True)
                payload = wrap_directory(payload, ranges, profile, cap)
                keep, geo_uses = schedule(ranges, counts, cap - control_uses(len(payload)) - len(clean_attrs))
                range_fields = dict(extra_control_uses=control_uses(len(payload))-prior['uses']['control'],
                                    extra_coarse_repeats=sum(int((v > 0).sum()) for v in ranges.increments),
                                    ordinary_third_observations_removed=sum(int((~k).sum()) for k in keep))
            pilot = control.transmit(payload)
            use = (len(pilot), geo_uses, len(clean_attrs))
            path = report['paths'][name] = dict(directory_bytes=len(payload), layout_bytes=len(layout),
                                                uses=dict(control=use[0], xyz=use[1], attributes=use[2],
                                                          total=sum(use)), trials=[], **range_fields)
            for trial in range(-1, args.trials):
                seed = args.seed + 1000 * (trial + 1)
                finite = trial < 0
                options = dict(snr=args.snr, seed=seed+19, noiseless=finite, paired_ids=ids)
                sig = profile.transmit(bands, counts, ranges, keep, **options) if local else base.transmit(
                    bands, counts, **options)
                attr = clean_attrs
                if not finite:
                    # Attribute innovations are paired by original point and complex-symbol index.
                    noise = complex_noise((len(q), 48), seed+31, args.snr)
                    attr = attr + pack_attributes(noise[ids], tiers)
                    del noise
                wire = np.concatenate((noisy_control(pilot, seed+7, args.snr, finite), sig, attr))
                row = dict(mode='finite' if finite else 'awgn', seed=seed, transmitted_uses=len(wire))
                if len(wire) != sum(use):
                    raise RuntimeError('waveform and charged ledger differ')
                try:
                    rec = receive(wire, control, profile, identity, diagnostic=True)
                except ValueError as exc:
                    row.update(status='rejected', error=str(exc))
                else:
                    row.update(status='verified' if rec.exact_xyz16 else 'withheld_xyz',
                               erased_pages=rec.erased_control_pages, **score(rec, unit, ids, q, views))
                    if local:
                        row['fine_error'] = fine_error_rows(bands, rec.unit, counts, bounds[3:], tail_ranges)
                        if centers:
                            old_sig = fine.transmit(bands, counts, tail_ranges, old_keep, **options)
                            np.testing.assert_array_equal(sig[:fine_uses], old_sig[:fine_uses])
                            old = fine.receive(old_sig, counts, tail_ranges, old_keep)
                            if finite:
                                old = np.rint(old*65535)/65535.
                            ref = prior['trials'][trial+1]
                            rmse = np.sqrt(np.mean(np.sum(((old-unit[ids])*bounds[3:])**2, axis=1)))
                            if ref['seed'] != seed or not np.isclose(rmse, ref['world_rmse'], rtol=1e-8, atol=1e-10):
                                raise ValueError('could not reproduce reference geometry with paired noise')
                            old_metrics, old_shift = center_error(unit[ids], old, counts, bounds[3:])
                            new_metrics, new_shift = center_error(unit[ids], rec.unit, counts, bounds[3:])
                            np.testing.assert_allclose(rec.unit-new_shift, old-old_shift, rtol=0, atol=1e-12)
                            row['centers'] = dict(reference=old_metrics, received=new_metrics)
                            row['paired_reference_screen'] = ref['screen']['fraction_over_one_pixel_or_behind']
                            if not finite:
                                row['receiver_only_on_reference_symbols'] = center_receiver_diagnosis(
                                    fine, old_sig, counts, tail_ranges, old_keep, unit[ids], bounds, views)
                            del old_sig
                        if name == 'local_escape' and not finite:
                            row['offline_group_center_diagnosis'] = group_center_diagnosis(
                                unit[ids], rec.unit, counts, bounds, views)
                        if name == 'local_range' and not finite:
                            ref = prior['trials'][trial+1]
                            old = base.receive(base.transmit(bands, counts, **options), counts)
                            error = np.linalg.norm((old-unit[ids]) * bounds[3:], axis=1)
                            if ref['seed'] != seed or not np.isclose(np.sqrt(np.mean(error**2)), ref['world_rmse']):
                                raise ValueError('reference geometry innovations or seed differ')
                            row['prior_fine_error'] = fine_error_rows(bands, old, counts, bounds[3:], tail_ranges)
                            row['prior_screen_corrected'] = projection(unit[ids]*bounds[3:]+bounds[:3],
                                                                       old*bounds[3:]+bounds[:3], views)
                    variance = 0. if finite else .5 * 10 ** (-args.snr / 10)
                    attr_score = inspect_attributes(rec, model, raw, ids, args.attribute_blocks, variance)
                    # Offline paired diagnosis. The actual receiver never has these source coordinates.
                    anchored = attr_score if rec.exact_xyz16 else inspect_attributes(
                        replace(rec, unit=unit[ids]), model, raw, ids, args.attribute_blocks, variance)
                    attr_score['same_symbols_exact_xyz_mse'] = anchored['standardized_attribute_mse']
                    row['frozen_attributes'] = attr_score
                    if probe is not None and args.render_all_noise and not finite:
                        print('Rendering both center waveforms for paired noise seed', seed, flush=True)
                        baseline = probe.measure(replace(rec, unit=old), model, variance)
                        if trial == 0:
                            archived = json.loads(reference.read_text(encoding='utf8'))['render_probe']
                            original = {v['view']: v for v in archived['arms']['local_escape']['views']}
                            for v in baseline['views']:
                                for key in ('photo_psnr', 'source_psnr'):
                                    if not np.isclose(v[key], original[v['view']][key], rtol=0, atol=1e-5):
                                        raise ValueError('paired subset did not reproduce the reference rendering')
                        pair = dict(seed=seed, local_escape=baseline, protected_centers=probe.measure(rec, model, variance))
                        report['render_probe'].setdefault('paired_noise_trials', []).append(pair)
                    elif probe is not None and trial == 0:
                        images = report['render_probe']['arms']
                        if 'exact_xyz' not in images:
                            old = base.receive(base.transmit(bands, counts, **options), counts)
                            for arm, positions in (('exact_xyz', unit[ids]), ('global_range', old)):
                                print('Rendering', arm, flush=True)
                                images[arm] = probe.measure(replace(rec, unit=positions), model, variance)
                        if centers:
                            print('Rendering offline exact group centers with received internal positions', flush=True)
                            images['offline_exact_group_centers'] = probe.measure(replace(rec, unit=rec.unit-new_shift),
                                                                                 model, variance)
                        print('Rendering', name, flush=True)
                        images[name] = probe.measure(rec, model, variance)
                    del rec
                path['trials'].append(row)
                print(name, row['mode'], row['status'], 'uses', len(wire), 'mixed reversals',
                      row.get('reversed_mixed_pairs'), flush=True)
                if name == arms[-1][0] and trial == args.trials - 1:
                    report['status'] = 'complete'
                temporary = args.out/'audit.json.tmp'
                with temporary.open('w', encoding='utf8') as f:
                    json.dump(report, f, indent=2, allow_nan=False)
                temporary.replace(args.out/'audit.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('ply', 'source', 'calibration-ply', 'run', 'teacher', 'out'):
        p.add_argument('--' + flag, type=Path, required=True)
    p.add_argument('--scene', default='truck')
    p.add_argument('--snr', type=float, default=10.)
    p.add_argument('--seed', type=int, default=1211)
    p.add_argument('--trials', type=int, default=4)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--attribute-blocks', type=int, default=64)
    references = p.add_mutually_exclusive_group()
    references.add_argument('--local-reference', type=Path,
                            help='prior sibling audit.json; compare two in-band local-range arms at the tighter total cap')
    references.add_argument('--center-reference', type=Path,
                            help='prior local-range audit.json; protect center layers at the local_escape total cap')
    p.add_argument('--render-views', type=int, default=0,
                   help='evaluate on this many evenly spaced test cameras')
    p.add_argument('--render-all-noise', action='store_true',
                   help='render both center designs on the same cameras for every paired AWGN realization')
    p.add_argument('--archived-images', type=Path, help='verify CPU source renders against archived CUDA PNGs')
    run(p.parse_args())
