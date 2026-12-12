"""Learn how much to trust the third waveform and the tree on a disputed coordinate."""
import torch
from torch import nn

from .detail_reliability import offset_classes
from .tree_reliability import observations


class ObservationTrust(nn.Module):
    """A convex combination of four estimates, all computed at the receiver."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4*5+4+4,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),
                                    nn.Linear(32,5))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        with torch.no_grad():
            self.layers[-1].bias[0] = 2.5

    def forward(self, features, candidates):
        logits = self.layers(features)
        # The fifth head predicts whether adding the last observation helps the local decoder.
        weights = logits[:,:4].softmax(1)
        estimate = candidates[:,0]+((candidates-candidates[:,:1])*weights).sum(1)
        return estimate,logits[:,4],weights


def summarize(scores, likelihood, values):
    mass = scores.softmax(1)
    mean = mass @ values
    peak,index = mass.max(1)
    variance = (mass*(values-mean[:,None]).square()).sum(1)
    # A saturated posterior can have zero variance. Keep its exact forward
    # value while avoiding an infinite square-root derivative in online training.
    sigma = torch.where(variance > 0, variance.clamp_min(1.e-30).sqrt(), variance)
    gap = likelihood.amax(1)-likelihood.gather(1,index[:,None]).squeeze(1)
    return mean, (2*mean-1.,torch.log1p(sigma*128.)/4.,peak,
                  values[index]-mean,torch.log1p(gap.clamp_min(0.)))


def round_support(obs, refs, values, power, local_scores, tree_scores):
    """Compare both modal estimates against each received round, also holding that round out."""
    widths = (obs.shape[1]-4, 2, 2)
    if widths[0] <= 0 or power <= 0:
        raise ValueError('expected three noisy displacement messages')
    local_mode, tree_mode = local_scores.argmax(1), tree_scores.argmax(1)
    features = []
    for y, code in zip(obs.split(widths, 1), refs.split(widths, 1)):
        likelihood = (y @ code.T)*(2./power)
        a = (local_scores-likelihood).argmax(1)
        b = (tree_scores-likelihood).argmax(1)
        idx = torch.stack((local_mode, tree_mode, a, b), 1)
        left, right, held_local, held_tree = likelihood.gather(1, idx).unbind(1)
        features.extend(((right-left).asinh(), (held_tree-held_local).asinh(),
                         (likelihood.amax(1)-left).log1p(), (likelihood.amax(1)-right).log1p(),
                         (values[a]-values[local_mode]).abs(), (values[b]-values[tree_mode]).abs()))
    return torch.stack(features, 1)


def choices(obs, refs, values, prior, power, local, tree, x, log_scale, level, *, shared=False):
    """Each model sees all of the same neighbors. Only the queried scalar loses round three."""
    labels = offset_classes(values)
    likelihood = (obs @ refs.T)*(2./power)
    two = (obs[:,:-2] @ refs[:,:-2].T)*(2./power)
    bias = local(x[:,:31])[:,labels]+prior
    original = likelihood+bias
    scores = (original, original+tree(x)[:,labels], likelihood+prior, two+bias)
    descriptions = [summarize(score,likelihood,values) for score in scores]
    means = torch.stack([d[0] for d in descriptions],1)
    features = [u for _,parts in descriptions for u in parts]
    delta = means-means[:,:1]
    features.extend((log_scale/16.,x[:,15],x[:,16],x[:,18]))
    # Continuous noise input; the same weights are used at all channel conditions.
    features += [x[:,19],log_scale.new_full(log_scale.shape,level/7.),
                 delta[:,1].abs().mul(128.).log1p()/4.,delta[:,3].abs().mul(128.).log1p()/4.]
    features = torch.stack(features,1)
    if shared:
        support = round_support(obs, refs, values, power, original, scores[1])
        features = torch.cat((features, support, x[:,31:]), 1)
    return features,means


@torch.no_grad()
def candidate_rows(net,heads,wire,counts,extra,logs,power,local,tree,*,shared=False):
    for j,sizes,obs,refs,values,prior,x,scale in observations(net,heads,wire,counts,extra,logs,power):
        features,means = [],[]
        log_scale = torch.repeat_interleave(logs[j],sizes,dim=0).flatten()
        for start in range(0,len(obs),1024):
            s = slice(start,start+1024)
            a,b = choices(obs[s],refs,values,prior,power,local,tree,x[s],log_scale[s],j,shared=shared)
            features.append(a)
            means.append(b)
        if features:
            yield j,sizes,scale,torch.cat(features),torch.cat(means)
        else:
            yield j,sizes,scale,obs.new_empty(0,82 if shared else 28),obs.new_empty(0,4)


@torch.no_grad()
def decode_trust(net,heads,wire,counts,extra,logs,power,local,tree,model,*,diagnostic=None):
    outputs = {name:[] for name in (('trust','context','tree') if diagnostic else ('trust',))}
    for j,sizes,scale,x,means in candidate_rows(net,heads,wire,counts,extra,logs,power,local,tree):
        pred,benefit,weights = model(x,means)
        result = dict(trust=pred,context=means[:,0],tree=means[:,1])
        for tag in outputs:
            outputs[tag].append(((2*result[tag].view(-1,3)-1)*scale).numpy())
        if diagnostic and len(x):
            diagnostic(j,sizes,means[:,3],result,benefit.sigmoid(),weights)
    return outputs
