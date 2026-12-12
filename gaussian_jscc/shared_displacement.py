"""Receiver-only decisions on shared XYZ tree splits, before leaf reconstruction."""
import torch
from torch import nn

from .point_correction_value import motion_features


def footprint(rows, weights, size):
    """Count actual leaves, including asymmetric splits and unpaired tails."""
    if weights.shape != rows.shape or rows.ndim != 2 or rows.shape[1] != 8:
        raise ValueError('invalid coordinate tree paths')
    active = weights != 0
    ids, w = rows[active], weights[active]
    sums = w.new_zeros(size, 3)
    sums.index_add_(0, ids, torch.stack((torch.ones_like(w), w.square(), w), 1))
    n, energy, signed = sums.unbind(1)
    if (n < 2).any():
        raise ValueError('missing leaves of a transmitted split')
    return torch.stack((n.log2(), energy.log1p(), signed/n), 1)


def split_features(x, c, proposal, support, scale):
    """Use receiver observations, relatives, split footprint and candidate disagreement."""
    if (x.shape != (len(c), 82) or c.shape != (len(proposal), 4)
            or scale.shape != support.shape or scale.shape != (len(c)//3, 3)):
        raise ValueError('unmatched receiver evidence')
    shift = proposal-c[:, 0]
    sigma = (4.*x[:, 1]).expm1()/128.
    delta = torch.cat((c[:, 1:]-c[:, :1], shift[:, None]), 1)
    uncertainty = (shift.abs()/(sigma+1.e-5)).log1p()
    span = (shift.abs()*scale.flatten()).log1p()
    return torch.cat((x, support.repeat_interleave(3, 0), (128.*delta).asinh(),
                      uncertainty[:, None], span[:, None]), 1)


class SplitTrust(nn.Module):
    """One continuous fraction per shared displacement component, common to all its leaves."""
    width = 82 + 3 + 4 + 2

    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(self.width))
        self.register_buffer('std', torch.ones(self.width))
        self.net = nn.Sequential(nn.Linear(self.width, 48), nn.SiLU(),
                                 nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 1.4)

    def forward(self, features):
        return self.net(((features-self.mean)/self.std).asinh()).flatten().sigmoid()


def reconstructed_error(error, change, rows, weights, fraction):
    """Apply all accepted splits jointly, preserving signs and cancellation across levels."""
    accepted = change*fraction.reshape(-1, 3)
    return error + (accepted[rows]*weights[:, :, None]).sum(1)


@torch.no_grad()
def decide(x, c, support, scale, ranker, model):
    """The frozen ranker sees exactly its original 28 features."""
    proposal = ranker(x[:, :28].contiguous(), c)[0]
    gate = model(split_features(x, c, proposal, support, scale))
    screened = c[:, 0] + gate*(proposal-c[:, 0])
    return proposal, screened, gate


@torch.no_grad()
def residual_fractions(point_model, x, c, screened, rows, weights, scale):
    """Re-evaluate the frozen leaf model on the displacement left after screening."""
    features, move = motion_features(x[:, :28], c, screened, rows, weights, scale)
    fraction = torch.cat([point_model(block)[0] for block in features.split(16384)])
    return fraction, move
