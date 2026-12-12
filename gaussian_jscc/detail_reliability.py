"""Use received siblings and peer axes to weigh competing displacement candidates."""
import torch
from torch import nn

from .center_detail import unpack_details
from .geometry_reliability import adjacent, estimates, robust_scores
from .geometry_rounds import supplement_refs, unpack_rounds


class DetailContext(nn.Module):
    """Learn a distribution over the whole displacement curve, excluding the target observation."""
    classes = 34

    def __init__(self):
        super().__init__()
        self.register_buffer('marginal',torch.zeros(8,self.classes))
        self.layers = nn.Sequential(nn.Linear(31,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                                    nn.Linear(64,self.classes))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        return self.layers(features)

    @staticmethod
    def labels(t):
        # Reserve two categories for the two possible signed group extrema.
        bins = 1+(t*32).long().clamp(0,31)
        return torch.where(t<=0.,0,torch.where(t>=1.,33,bins))


def peer_features(preview, sizes, logs, level, power):
    """Use only other displacements in the current range group. Both tails can be incomplete."""
    n = len(preview)
    group = torch.repeat_interleave(torch.arange(len(sizes),device=sizes.device),sizes,output_size=n)
    if preview.shape != (n,3,3) or n != len(group) or logs.shape != (len(sizes),3):
        raise ValueError('mismatched displacement context')
    ids = torch.arange(n,device=sizes.device)
    pos = ids-(sizes.cumsum(0)-sizes)[group]
    sibling = ids+1-2*(pos%2)
    valid = (pos^1)<sizes[group]
    pair = torch.where(valid[:,None,None],preview[sibling.clamp_max(n-1)],0.)
    peer = (preview.roll(1,1),preview.roll(-1,1),pair,
            adjacent(preview,group,-1),adjacent(preview,group,1))
    length = sizes[group,None].expand(-1,3)
    # Exclude the queried scalar even when it was the largest provisional value.
    absolute = preview[:,:,0].abs()
    sums = preview.new_zeros(len(sizes),3).index_add_(0,group,absolute)
    mean = (sums[group]-absolute)/(length-1).clamp_min(1)
    index = group[:,None].expand_as(absolute)
    peak = preview.new_zeros(len(sizes),3).scatter_reduce_(0,index,absolute,'amax')
    hit = absolute==peak[group]
    ties = torch.zeros_like(peak).index_add_(0,group,hit.float())
    second = torch.zeros_like(peak).scatter_reduce_(0,index,absolute.masked_fill(hit,0.),'amax')
    maximum = torch.where(hit & (ties[group]==1),second[group],peak[group])
    s = logs[group]/16.
    axis = torch.eye(3,device=sizes.device).expand(n,3,3)
    depth = torch.eye(8,device=sizes.device)[level].expand(n,3,8)
    info = torch.stack((mean,maximum,s,length.float().log2()/8.,s.new_full(s.shape,power)),2)
    return torch.cat((*peer,info,axis,depth),2).reshape(-1,31)


def messages(net, heads, wire, counts, extra):
    if len(extra) != 2:
        raise ValueError('two complementary displacement messages required')
    parts = unpack_rounds(extra,counts,(1,)*8)
    for j,sizes,_,y in unpack_details(wire,counts):
        curve = net[j]
        refs, values = supplement_refs(curve,heads[j],2,1,False)
        obs = torch.cat((y,parts[j]),-1).flatten(0,1)
        yield j,sizes,obs,refs,values,curve.log_prior


def provisional(obs, refs, values, prior, power):
    parts = []
    for part in obs.split(2048):
        logits = (part @ refs.T)*(2./power)+prior
        mass = logits.softmax(-1)
        mean = mass @ values
        var = (mass*(values-mean[:,None]).square()).sum(1)
        parts.append(torch.stack((2.*mean-1.,mass.amax(1),torch.log1p(4096.*var)/8.),1))
    return torch.cat(parts).view(-1,3,3)


def offset_classes(grid):
    return DetailContext.labels(torch.linspace(0.,1.,len(grid),device=grid.device))


@torch.no_grad()
def resolve_details(net, heads, wire, counts, extra, logs, power, model, *, audit=False,
                    mode='context'):
    """The prior correction is a likelihood ratio, so the marginal is not counted twice."""
    if power <= 0.:
        raise ValueError('noiseless delivery uses the continuous inverse')
    if mode not in ('context','context_median'):
        raise ValueError('unsupported displacement estimate')
    names = ('context','original','robust')
    keys = (*names,*(k+'_median' for k in names)) if audit else (mode,)
    result = {k:[] for k in keys}
    for j,sizes,obs,refs,values,prior in messages(net,heads,wire,counts,extra):
        bounds = logs[j]
        if bounds.shape != (len(sizes),3) or not torch.isfinite(bounds).all():
            raise ValueError('invalid received scale')
        if not len(obs):
            for bands in result.values():
                bands.append(bounds.new_empty(0,3).numpy())
            continue
        initial = provisional(obs,refs,values,prior,power)
        features = peer_features(initial,sizes,bounds,j,power)
        labels = offset_classes(values)
        codes = torch.cat([model(part) for part in features.split(32768)])
        width = (obs.shape[1]-4,2,2)
        predictions = {}
        for start in range(0,len(obs),2048):
            sl = slice(start,start+2048)
            scores = (obs[sl] @ refs.T)*(2./power)+prior
            options = {'context': scores + codes[sl][:,labels]}
            if audit:
                options.update(original=scores,robust=robust_scores(obs[sl],refs,width,power)+prior)
            for name, candidate in options.items():
                if audit or mode.endswith('_median'):
                    mean, median = estimates(candidate, values)
                    predictions.setdefault(name+'_median',[]).append(median)
                else:
                    mean = candidate.softmax(1) @ values
                predictions.setdefault(name,[]).append(mean)
        scale = torch.repeat_interleave(bounds.exp2()/65535.,sizes,dim=0)
        for name,parts in predictions.items():
            if audit or name==mode:
                unit = torch.cat(parts).view(-1,3)
                result[name].append(((2*unit-1.)*scale).numpy())
    return result
