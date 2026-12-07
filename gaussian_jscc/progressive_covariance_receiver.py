"""Paired, frozen-receiver evaluation of shared codeword covariance at 10 dB."""
import argparse
import gc
from functools import partial
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

import torch

from .cli import seed_all
from .modular_experiment import json_write
from .progressive_attribute_evaluation import deliver_packet, layout_for, render_metrics
from .progressive_attribute_experiment import cache_scene
from .progressive_attribute_packet import export_packet, receive_packet
from .progressive_attribute_snr_check import endpoint_scene
from .progressive_photo_transfer import read, stage
from .progressive_receiver_trials import ALTERNATING_Q3, checkpoint


MODES = ('baseline', 'scalar', 'covariance')


def fit_prior(model, parent, cfg, out):
    """Pool equal scene masses. Uniform q1/q2 are exact prefixes of the q3 sender."""
    device = next(model.parameters()).device
    means, seconds, counts = [], [], {}
    for spec in parent['selected_scenes']:
        if spec['role'] != 'train':
            continue
        scene = endpoint_scene(spec, parent, model, out, stream_images=True)
        cached = cache_scene(model, scene)['batches']
        layouts = layout_for(scene, 3, cfg.seed, layers=3)
        width = model.prefix_widths[3]
        total = torch.zeros(width, dtype=torch.float64, device=device)
        product = total.new_zeros(width, width)
        count = 0
        for data, tiers in zip(cached, layouts, strict=True):
            q = tiers.to(device)
            signal, _ = model.encode(data[..., 59:].to(device), q, cfg.snr)
            z = signal[q > 0].double()
            total += z.sum(0)
            product.addmm_(z.T, z)
            count += len(z)
        means.append(total.cpu()/count)
        seconds.append(product.cpu()/count)
        counts[scene.name] = count
        print(f'fit {scene.name}: {count} codewords', flush=True)
        del cached, scene
    mean = torch.stack(means).mean(0)
    cov = torch.stack(seconds).mean(0) - torch.outer(mean, mean)
    return dict(mean=mean, covariance=cov, training_points=counts)


def coefficients(prior, width, variance, device):
    mean = prior['mean'][:width]
    cov = prior['covariance'][:width, :width]
    eigen, axes = torch.linalg.eigh(cov)
    eigen = eigen.clamp_min(0)
    gain = eigen/(eigen+variance)
    scalar = eigen.mean()/(eigen.mean()+variance)
    return tuple(x.to(device=device, dtype=torch.float32) for x in
                 (mean, scalar, (axes*gain) @ axes.T))


def filter_symbols(signal, tiers, *, mode, coeff, noiseless):
    if noiseless or mode == 'baseline':
        return signal
    mean, scalar, matrix = coeff
    centered = signal-mean
    estimate = centered*scalar if mode == 'scalar' else centered @ matrix
    return (estimate+mean).masked_fill((tiers == 0)[..., None], 0.)


def verify_baseline(metrics, archive, tier, path, seed):
    row, = [r for r in archive['rows'] if (r['layer'], r['path'], r['seed']) == (tier, path, seed)]
    if ([v['view'] for v in metrics['views']] != [v['view'] for v in row['views']]
            or any(abs(metrics[k]-row[k]) > .001 for k in ('source_psnr', 'photo_psnr'))):
        raise ValueError(f'baseline differs from archived {tier=} {path=} {seed=}')


def summarize(trials):
    passed = [r['modes'] for r in trials if r['delivery']['status'] == 'success']
    return dict(attempts=len(trials), successes=len(passed),
                total_uses=[r['delivery']['total_channel_uses'] for r in trials],
                means={mode: {key: fmean(r[mode][key] for r in passed)
                              for key in ('source_psnr', 'photo_psnr', 'versus_finite_mse')}
                       for mode in MODES} if passed else {})


def evaluate_tier(model, scene, cached, cfg, tier, prior, dest, scratch, archive):
    layouts = layout_for(scene, tier, cfg.seed, layers=3)
    device = next(model.parameters()).device
    coeff = coefficients(prior, model.prefix_widths[tier], 10**(-cfg.snr/10)/2, device)
    first_seed = cfg.seed+1000
    def receiver(packet, mode, noiseless=False):
        return receive_packet(model, packet, filter_received=partial(
            filter_symbols, mode=mode, coeff=coeff, noiseless=noiseless))
    with TemporaryDirectory(dir=scratch) as tmp:
        packet = Path(tmp)/'finite'
        export_packet(model, scene, cached, layouts, cfg.snr, first_seed, packet, noiseless=True)
        finite = receive_packet(model, packet)
        for mode in MODES[1:]:
            torch.testing.assert_close(receiver(packet, mode, True), finite, atol=0, rtol=0)
    cameras = scene.test_cameras
    quality = render_metrics(finite, model, scene, cameras, None)
    verify_baseline(quality, archive, tier, 'finite_noiseless', first_seed)
    json_write(dest/'finite.json', dict(identical_modes=list(MODES), **quality))
    trials = []
    for trial in range(cfg.trials):
        seed = first_seed+trial
        folder = dest/f'trial_{trial}'
        folder.mkdir(parents=True, exist_ok=True)
        done = folder/'result.json'
        if not done.exists():
            with TemporaryDirectory(dir=scratch) as tmp:
                sender, received = Path(tmp)/'sender', Path(tmp)/'receiver'
                measured, cost = export_packet(model, scene, cached, layouts, cfg.snr, seed, sender)
                raw = receive_packet(model, sender)
                baseline = render_metrics(raw, model, scene, cameras, None, extra_references={'versus_finite':finite})
                verify_baseline(baseline, archive, tier, 'awgn', seed)
                link = deliver_packet(model, sender, received, folder, raw, cost, baseline, cfg, trial)
                del raw
                modes = {}
                if link['status'] == 'success':
                    modes['baseline'] = baseline
                    for mode in MODES[1:]:
                        pred = receiver(received, mode)
                        modes[mode] = render_metrics(pred, model, scene, cameras, None,
                                                     extra_references={'versus_finite':finite})
                        del pred
                json_write(done, dict(seed=seed, measured=measured, delivery=link, modes=modes))
        trials.append(read(done))
        print(f'{scene.name} q{tier} trial {trial}: {trials[-1]["delivery"]["status"]}', flush=True)
    result = summarize(trials)
    json_write(dest/'summary.json', result)
    return result


@torch.no_grad()
def main(run, out, scratch):
    run, out = run.resolve(), out.resolve()
    if run.is_relative_to(out) or out.is_relative_to(run):
        raise ValueError('use a separate evaluation directory')
    pl, complete = read(run/'plan.json'), read(run/'complete.json')
    if pl['arm'] != ALTERNATING_Q3 or complete['step'] != 500:
        raise ValueError('expected completed shallow alternating q3 run')
    parent_run = Path(pl['source_run'])
    model, parent, _ = stage(parent_run, 'mixed')
    saved = checkpoint(run, 'final')
    model.load_state_dict(saved['state'])
    del saved
    if model.identity() != complete['codec_id'] or model.layer_config.q2_proxy_samples or model.matcher:
        raise ValueError('expected the archived deterministic progressive encoder')
    cfg = argparse.Namespace(**pl['evaluation'])
    torch.set_num_threads(cfg.cpu_threads)
    seed_all(cfg.seed)
    model.cuda().eval().requires_grad_(False)
    meta = dict(codec_id=complete['codec_id'], source=str(run), snr_db=cfg.snr, trials=cfg.trials,
                calibration='equal mass per training scene, active clean transmitted codewords',
                fit_scenes=[s['name'] for s in parent['selected_scenes'] if s['role']=='train'],
                rates=[8,24,48], modes=list(MODES), protocol=pl['cost_protocol'])
    manifest = out/'plan.json'
    if out.exists() and (not manifest.exists() or read(manifest) != meta):
        raise ValueError('evaluation directory does not match the source and settings')
    json_write(manifest, meta)
    prior_file = out/'prior.pt'
    if not prior_file.exists():
        prior = fit_prior(model, parent, cfg, out)
        temp = out/'prior.tmp'
        torch.save(prior, temp)
        temp.replace(prior_file)
    prior = torch.load(prior_file, map_location='cpu', weights_only=True)
    results = {}
    for spec in parent['selected_scenes']:
        scene = endpoint_scene(spec, parent, model, out, stream_images=True)
        cached = cache_scene(model, scene)['batches']
        results[scene.name] = {}
        for tier in (1, 2, 3):
            source = run/'evaluation/test' if tier == 3 else parent_run/'evaluation/final'
            archive = read(source/scene.name/'summary.json')
            results[scene.name][tier] = evaluate_tier(model, scene, cached, cfg, tier, prior,
                out/scene.name/f'q{tier}', scratch, archive)
        del scene, cached
        gc.collect()
    json_write(out/'summary.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    args = parser.parse_args()
    main(args.run, args.out, args.scratch)
