"""Receiver-only posterior checks for three independent neural descriptions."""
import torch
from torch import nn

from .geometry_rounds import check_wave, range_refs


def variance_from_copies(copies):
    """Unbiased complex noise estimate. Subtracting the sample mean eliminates the unknown IQ."""
    if (copies.ndim < 2 or len(copies) < 2 or not copies.numel() or
            copies.shape[-1] % 2 or not torch.isfinite(copies).all()):
        raise ValueError('expected multiple complete copies of the same signal')
    # Reduce all centered components together. The correction restores the R-1
    # degrees of freedom, and the factor of two combines I and Q.
    x = copies.double()
    return float((x-x.mean(0)).square().mean()*(2*len(x)/(len(x)-1)))


def individual_scores(y, refs, widths, power):
    """AWGN log likelihood per message, including the candidate-independent residual."""
    if power <= 0. or sum(widths) != y.shape[1] or refs.shape[1] != y.shape[1]:
        raise ValueError('invalid likelihood inputs')
    for msg, code in zip(y.split(widths,1), refs.split(widths,1)):
        # Each chunk has unit mean energy per complex symbol.
        yield (2*(msg @ code.T)-msg.square().sum(1,keepdim=True)-msg.shape[1]/2)/power


def robust_scores(y, refs, widths, power):
    """Ablation: integrate an independent noise multiplier for each description."""
    total = 0.
    for score, width in zip(individual_scores(y, refs, widths, power), widths):
        # Inverse-gamma(3,2) has unit mean. Extreme residuals get less influence.
        total = total - (3.+width/2)*torch.log1p((-score/2).clamp_min(0.))
    return total


def estimates(scores, values):
    """Mean and median of the same posterior, including separated modes."""
    mass = scores.softmax(-1)
    i = (mass.cumsum(1)<.5).sum(1).clamp_max(len(values)-1)
    return mass @ values, values[i]


def range_data(ranges, scale, third, power, first, second, last):
    """The receiver uses the physical power estimate to reproduce the first sender's curves."""
    grid, ab = range_refs(ranges, scale, power)
    refs = torch.cat((ab, third.encode(grid, third.curve.dictionary())), dim=1)
    n = first.numel()//10
    check_wave(second, n*3)
    check_wave(last, n*5)
    obs = torch.cat((first.reshape(-1,10),second.reshape(-1,6),last.reshape(-1,10)),1)
    if not torch.isfinite(obs).all():
        raise ValueError('nonfinite range observations')
    return obs, refs, grid


def adjacent(x, group, direction):
    """A missing neighbor contributes zero features, never a wraparound from the next group."""
    ids = torch.arange(len(x), device=x.device)+direction
    bounded = ids.clamp(0,len(x)-1)
    ok = (bounded == ids) & (group == group[bounded])
    return torch.where(ok.reshape(-1,*([1]*(x.ndim-1))), x[bounded], 0.)


def other_axes(x):
    return torch.cat((x.roll(1,1), x.roll(-1,1)), -1)


def range_features(coarse, confidence, levels, sizes, prior):
    """Condition on peer axes and adjacent groups only. Exclude the current scalar observation."""
    mu, std = prior['mean'][levels], prior['std'][levels]
    z = torch.stack(((coarse-mu)/std, confidence, torch.ones_like(coarse)), -1)
    rows = torch.cat((other_axes(z),adjacent(z,levels,-1).flatten(1)[:,None].expand(-1,3,-1),
                      adjacent(z,levels,1).flatten(1)[:,None].expand(-1,3,-1)), -1)
    meta = torch.stack((mu/16.,std/4.,levels[:,None].expand_as(mu)/7.,
                        sizes[:,None].expand_as(mu).float().log2()/8.),-1)
    return torch.cat((rows,meta),-1).reshape(-1,28), mu.flatten(), std.flatten()


class ScaleContext(nn.Module):
    """A conditional Gaussian prior. The learned shift and width apply before fusing IQ samples."""
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(28,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,2))
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)

    def forward(self, x):
        shift, width = self.model(x).unbind(-1)
        return shift, .1 + .9*width.clamp(-5.,2.).exp()


def range_moments(obs, refs, grid, power, mu, std, *, variance):
    score = (obs @ refs.T)*(2./power) - .5*((grid-mu[:,None])/std[:,None]).square()
    mass = score.softmax(1)
    mean = mass @ grid
    if not variance:
        return mean
    var = (mass*(grid-mean[:,None]).square()).sum(1)
    return torch.stack((mean,torch.log1p(128.*var)/8.),1)


def preliminary(obs, refs, grid, power, levels, sizes, prior, *, moments=range_moments):
    flat = []
    mu, std = prior['mean'][levels].flatten(), prior['std'][levels].flatten()
    for i in range(0,len(obs),384):
        s = slice(i,i+384)
        flat.append(moments(obs[s], refs, grid, power, mu[s], std[s], variance=True))
    mean, uncertainty = torch.cat(flat).view(-1,3,2).unbind(-1)
    return range_features(mean, uncertainty, levels, sizes, prior)


@torch.no_grad()
def resolve_ranges(data, power, levels, sizes, prior, context, *, audit=False, median=False):
    obs, refs, grid = data
    x, mu, std = preliminary(obs, refs, grid, power, levels, sizes, prior)
    shift, spread = context(x)
    local_mean, local_std = mu+std*shift, std*spread
    result = {}
    for i in range(0,len(obs),384):
        s = slice(i,i+384)
        score = (obs[s] @ refs.T)*(2./power)
        local = score - .5*((grid-local_mean[s,None])/local_std[s,None]).square()
        if audit or median:
            mean, mid = estimates(local, grid)
            result.setdefault('context_median', []).append(mid)
        else:
            mean = local.softmax(1) @ grid
        result.setdefault('context', []).append(mean)
        if audit:
            old = -.5*((grid-mu[s,None])/std[s,None]).square()
            for tag, logits in [('original',score+old),
                                ('robust',robust_scores(obs[s],refs,(10,6,10),power)+old)]:
                mean, mid = estimates(logits,grid)
                result.setdefault(tag,[]).append(mean)
                result.setdefault(tag+'_median',[]).append(mid)
    return {k:torch.cat(v).view(-1,3) for k,v in result.items()}
