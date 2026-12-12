"""Predict the value of moving a Gaussian from the local to the candidate receiver."""
import torch
from torch import nn
from torch.nn import functional as F


def motion_features(x, candidates, proposal, rows, weights, scale, chunk=8192):
    """Pool received evidence along the signed reconstruction path of each point.

    Each leaf has at most eight splits on each of three axes. A split's contribution
    to the final move d is its projection onto d. Keep the dominant observation and
    an average over the path, weighted by absolute contribution. Scale is twice the
    received displacement range times the received scene span.
    """
    if (rows.shape != weights.shape or rows.ndim != 2 or rows.shape[1] != 8
            or scale.shape != (len(proposal)//3, 3) or x.shape != (len(proposal), 28)
            or candidates.shape != (len(proposal), 4) or proposal.shape != (len(x),)):
        raise ValueError('incompatible candidate or path dimensions')
    if not len(x):
        return x.new_zeros(len(rows), PointValue.width), x.new_zeros(len(rows), 3)

    shifts = proposal - candidates[:, 0]
    signed = torch.where(shifts < 0, -1., 1.)[:, None]
    # Align the sign of means and mode offsets to the proposed change on this axis.
    stats = x.clone()
    for i in (0, 3, 5, 8, 10, 13, 15, 18):
        stats[:, i] *= signed[:, 0]
    changes = torch.cat((candidates[:, 1:] - candidates[:, :1], shifts[:, None]), 1)
    stats = torch.cat((stats, (128.*changes*signed).asinh()/4.), 1)
    node_move = shifts.view(-1, 3)*scale
    # Invert the log1p(128*sigma)/4 descriptor of the local posterior.
    node_var = (scale * (4.*x[:, 1]).expm1().view(-1, 3)/128.).square()
    axes = torch.arange(3, device=x.device)
    output, moves = [], []
    for ids, coefficients in zip(rows.split(chunk), weights.split(chunk)):
        parts = node_move[ids]*coefficients[:, :, None]
        d = parts.sum(1)
        q = d.square().sum(1)
        proj = (parts*d[:, None]).flatten(1)
        mass = proj.abs().sum(1).clamp_min(1.e-30)
        relevance = proj.abs()/mass[:, None]
        entry = (3*ids[:, :, None]+axes).flatten(1)
        biggest = entry.gather(1, relevance.argmax(1, keepdim=True)).squeeze(1)
        mean = torch.bmm(relevance[:, None], stats[entry]).squeeze(1)
        variance = (node_var[ids]*coefficients[:, :, None].square()).sum((1, 2))
        summary = torch.stack((relevance.amax(1), relevance.square().sum(1), q/mass,
                               torch.log1p(q/variance.clamp_min(1.e-20))/4.), 1)
        features = torch.cat((stats[biggest], mean, summary), 1)
        output.append(torch.where((q > 0)[:, None], features, 0.))
        moves.append(d)
    return torch.cat(output), torch.cat(moves)


def outcomes(local_error, move):
    """Training labels only. Compute the signed difference before any averaging."""
    q = move.square().sum(1)
    benefit = -2.*(local_error*move).sum(1)-q
    return q, torch.stack((benefit.relu(), (-benefit).relu()), 1)


def value_loss(ratios, q, targets, normalizer):
    """Fit two nonnegative conditional means in units of squared proposed movement.

    The Poisson mean loss q*r - target*log(r) avoids dividing labels by tiny q.
    Balance windows by local MSE and soften the influence of exceptionally long moves.
    The normalizer is training-only and never enters predictions.
    """
    denom = (normalizer*(normalizer+q)).sqrt().clamp_min(1.e-20)
    return ((q[:, None]*ratios - targets*ratios.log()).sum(1)/denom).mean()


def optimal_fraction(ratios):
    """For t in [0,1], expected gain is q*(t*(gain-harm) + t*(1-t))."""
    return ((1. + ratios[:, 0] - ratios[:, 1])*.5).clamp(0., 1.)


def same_motion_fraction(move, fraction):
    """A constant fraction with the same total squared movement, using no labels."""
    q = move.double().square().sum(1)
    scale = (q*fraction.double().square()).sum()/q.sum().clamp_min(1.e-30)
    return scale.sqrt().to(fraction)


class PointValue(nn.Module):
    width = 2*(28 + 4) + 4

    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(self.width))
        self.register_buffer('std', torch.ones(self.width))
        self.net = nn.Sequential(nn.Linear(self.width, 48), nn.SiLU(),
                                 nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 2))

    def forward(self, features):
        z = (features-self.mean)/self.std
        values = F.softplus(self.net(z)) + 1.e-8
        return optimal_fraction(values), values
