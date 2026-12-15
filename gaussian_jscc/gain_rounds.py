"""A progressive neural JSCC for block gains trained on the frozen attribute sender."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .center_detail import detail_network
from .center_full_link import gain_decode, gain_signal, gain_tensor
from .center_link import noise, pilot
from .center_screen_experiment import load
from .geometry_rounds import check_wave
from .lower_jscc import DisplacementCurve
from .range_experiment import ENDPOINT, TEACHER, TRAIN, scene_data, tier_vector, write
from .sibling_geometry import BLOCK
from .sibling_geometry_audit import endpoint, source_symbols


class GainPrior(nn.Module):
    """Fit a log-gain distribution per attribute layer, using training blocks only."""
    def __init__(self, mean, std):
        super().__init__()
        if (mean.shape != (3,) or std.shape != (3,) or not torch.isfinite(mean).all()
                or not ((std > 0.) & torch.isfinite(std)).all()):
            raise ValueError('invalid training gain variance')
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)

    @torch.no_grad()
    def receive(self, y, curve, table, power):
        return self.receive_tensor(y, curve, table, power).cpu().numpy()

    def receive_tensor(self, y, curve, table, power):
        if y.ndim != 3 or y.shape[1] not in (1, 2, 3) or y.shape[2] != 4 or not torch.isfinite(y).all():
            raise ValueError('invalid received gain symbols')
        if power == 0.:
            return gain_tensor(y, curve, table, power)
        if power < 0.:
            raise ValueError('positive gain noise power required')
        # Midpoint quadrature on the original encoder coordinate u = sigmoid(log2 gain).
        # The Jacobian converts the fitted log-gain density into density per unit u.
        u = (torch.arange(1024, device=y.device)+.5)/1024.
        logs = u.logit()
        # 交付前缀时，收发双方只处理实际存在的段，不补发 q3 的增益。
        n = y.shape[1]
        prior = -.5*((logs-self.mean[:n, None])/self.std[:n, None]).square() - (u*(1-u)).log()
        ref = curve.encode(u, table)
        score = (y @ ref.T)*(2./power) + prior
        return (score.softmax(-1) @ logs).exp2()


def calibrated(samples):
    train = torch.cat([samples[name][:512] for name in TRAIN])
    std, mean = torch.std_mean(train.log2(), dim=0)
    return GainPrior(mean, std)


class GainCode(nn.Module):
    """Two complex symbols per description. Jointly rank all log-gain candidates."""
    def __init__(self):
        super().__init__()
        self.mapping = DisplacementCurve(6, 128)
        self.mapping.chunks = (2, 2, 2)

    def send(self, gains, db, seed, rounds):
        if rounds not in (1, 2, 3) or (gains <= 0).any() or not torch.isfinite(gains).all():
            raise ValueError('invalid gain or description count')
        z = self.mapping.encode(gains.log2().sigmoid(), self.mapping.dictionary())
        parts = z.chunk(3, -1)
        return torch.cat([(part+noise(part, draw, db)).reshape(-1, 2)
                          for part, draw in zip(parts[:rounds], (seed+37,seed+33,seed+34))])

    def receive(self, wave, shape, power, rounds):
        if rounds not in (1, 2, 3):
            raise ValueError('invalid gain description count')
        n = int(np.prod(shape))
        check_wave(wave, n*2*rounds)
        obs = wave.view(rounds, n, 4).transpose(0, 1).reshape(n, 4*rounds)
        net = self.mapping
        table = net.dictionary()
        if power:
            ref, u = net.references(table)
            estimate = net.estimate(obs, table, power, (ref[:, :4*rounds], u))
        else:
            # The first four real components are a complete, fixed-energy curve.
            t = net.continuous(obs[:, :4], table[:, :4])
            estimate = net.from_uniform(t, net.knots())
        gain = estimate.logit().exp2().reshape(shape)
        if not torch.isfinite(gain).all() or (gain <= 0).any():
            raise ValueError('invalid decoded gain')
        return gain


@torch.no_grad()
def gain_samples(root, name, model, seed):
    raw, _, geom, grid, order = scene_data(root, name)
    q = tier_vector(root, grid, geom, order, 3, seed)
    # Draw complete blocks without replacement. Keep disjoint blocks for validation.
    chosen = np.random.default_rng(seed).choice(len(order)//BLOCK, 640, replace=False)
    ids = (chosen[:,None]*BLOCK + np.arange(BLOCK)).ravel()
    _, gains = source_symbols(raw[order[ids]], model, geom, q[ids], 8, retained_only=True)
    return torch.from_numpy(gains)


def distortion(model, source, db, seed, rounds):
    wave = model.send(source, db, seed, rounds)
    estimate = model.receive(wave, source.shape, pilot(source, seed, db), rounds)
    error = (estimate.log2()-source.log2()).abs()
    # Large multiplicative errors affect a complete attribute block.
    return error.square().mean() + .05*error.flatten().topk(max(1, error.numel()//50)).values.square().mean()


def fit(root, out, steps=1200):
    run = out/'gains'
    run.mkdir(parents=True, exist_ok=False)
    sender, _, identity = endpoint(root/'output'/ENDPOINT, root/'output'/TEACHER)
    samples = {}
    for i, name in enumerate((*TRAIN, 'drjohnson')):
        samples[name] = gain_samples(root, name, sender, 7321+i)
        print('sampled', name, flush=True)
    torch.save(samples, run/'samples.pt')
    torch.manual_seed(6737)
    net = GainCode()
    train = torch.cat([samples[name][:512] for name in TRAIN])
    net.mapping.initialize(train.flatten().log2().sigmoid())
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=0.)
    write(run/'plan.json', dict(steps=steps, scenes=TRAIN, seed=6737, block_seeds=[7321,7322,7323],
          blocks_per_scene=512, validation_blocks=128, attribute_model=identity, symbols=[2,4,6],
          objective='squared log2 gain error plus .05 times worst 2% mean squared error',
          selection='mean log validation distortion across scenes, SNRs and lengths'))
    cases = [(samples[name][512:], db, 92000000+1024*i+64*j)
             for i,name in enumerate(TRAIN) for j,db in enumerate((5.,8.37,10.,15.))]
    best, history = float('inf'), []
    for step in range(1,steps+1):
        batch = train[torch.randint(len(train), (128,))]
        db = 5.+10.*torch.rand(()).item()
        opt.zero_grad(set_to_none=True)
        loss = distortion(net, batch, db, 91000000+64*step, 1+(step-1)%3)
        loss.clamp_min(1.e-12).log().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 300 and step != steps:
            continue
        with torch.no_grad():
            scores = torch.stack([distortion(net, *case, n) for case in cases for n in (1,2,3)])
        score = float(scores.clamp_min(1.e-12).log().mean())
        history.append(dict(step=step, score=score))
        print(history[-1], flush=True)
        if score < best:
            best, selected = score, step
            torch.save(net.state_dict(), run/'best.pt')
    write(run/'complete.json', dict(selected=selected, trace=history))


def gain_metrics(pred, source):
    e = (pred.log2()-source.log2()).abs()
    factor = e.exp2()
    return dict(log_rmse=float(e.square().mean().sqrt()), worst_factor=float(factor.max()),
                over_twice=int((factor>2.).sum()), over_three=int((factor>3.).sum()),
                p99=float(torch.quantile(factor,.99)))


@torch.no_grad()
def audit(out, archive, *, calibration=False):
    run = out/'gains'
    model = GainCode()
    model.load_state_dict(load(run/'best.pt'))
    rx = copy.deepcopy(model)
    old = detail_network()
    old.load_state_dict(load(archive/'details/final.pt'))
    curve = old[0]
    table = curve.dictionary()
    samples = load(run/'samples.pt')
    prior = calibrated(samples)
    if calibration:
        torch.save(prior.state_dict(), run/'prior.pt')
    # Fixed teacher deployment and an unseen scene. Neither is used for selection.
    with np.load(archive/'attribute_cache.npz') as stored:
        sources = dict(truck=torch.from_numpy(stored['gains']), drjohnson=samples['drjohnson'])
    rows = []
    for name, gains in sources.items():
        for db in (5., 8.37, 10., 15.):
            # Reserve independent noise for the receiver calibration study.
            for draw in (range(2321, 2337) if calibration else range(2211, 2227)):
                seed = draw*64
                power = pilot(gains, seed, db)
                observations = [gain_signal(gains, curve, table, seed+s, db) for s in (37,33,34)]
                row = dict(scene=name, snr=db, seed=draw, count=gains.numel())
                for n in (1,2,3):
                    y = sum(observations[:n])/n
                    prev = torch.from_numpy(gain_decode(y, curve, table, power/n))
                    row[f'repeat_{n}'] = gain_metrics(prev, gains)
                    if calibration:
                        est = torch.from_numpy(prior.receive(y, curve, table, power/n))
                        row[f'prior_{n}'] = gain_metrics(est, gains)
                    else:
                        wave = model.send(gains, db, seed, n)
                        if wave.numel() != y.numel()*n:
                            raise ValueError('gain symbol count mismatch')
                        pred = rx.receive(wave, gains.shape, power, n)
                        row[f'learned_{n}'] = gain_metrics(pred, gains)
                rows.append(row)
    write(run/('calibration.json' if calibration else 'holdout.json'), dict(rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--archive', type=Path, default=Path('output/center_full_render_truck_20261212'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--calibration', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not args.calibration:
        fit(args.root, args.out)
    audit(args.out, args.archive, calibration=args.calibration)
