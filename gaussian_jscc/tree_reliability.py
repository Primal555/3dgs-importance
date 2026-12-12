"""Receiver priors from the actual lower coordinate tree, including irregular tails."""
import numpy as np
import torch
from torch import nn

from .detail_reliability import DetailContext, messages, offset_classes, peer_features, provisional
from .sibling_position_channel import tree_sizes


def relatives(counts):
    """Global row indices for parent, grandparent, sibling, left and right. Missing rows are -1."""
    groups, _ = tree_sizes(counts)
    children = []
    offset = 0

    def reduce_nodes(nodes, lengths):
        nonlocal offset
        while nodes.shape[1] > 1:
            valid = np.arange(nodes.shape[1]//2)[None, :] < lengths[:, None]//2
            left = nodes[:, ::2].copy()
            children.append(np.stack((left[valid], nodes[:, 1::2][valid]), axis=1))
            n = len(children[-1])
            left[valid] = np.arange(offset, offset+n)
            offset += n
            # A tail without a partner keeps the identity of its last real split.
            nodes, lengths = left, (lengths+1)//2
        return nodes[:, 0]

    roots = reduce_nodes(np.full((len(groups), 8), -1, np.int64), groups)
    sizes = np.minimum(32, len(groups)-np.arange(0, len(groups), 32))
    pages = np.full((len(sizes),32), -1, np.int64)
    pages.ravel()[:len(groups)] = roots
    reduce_nodes(pages, sizes)
    child = np.concatenate(children)
    parent, sibling, side = np.full((3, offset), -1, np.int64)
    for j in (0, 1):
        valid = child[:,j] >= 0
        row = child[valid,j]
        parent[row] = np.flatnonzero(valid)
        sibling[row] = child[valid,1-j]
        side[row] = j
    grand = np.r_[parent,-1][parent]
    links = np.column_stack((parent,grand,sibling,child))
    return torch.from_numpy(links), torch.from_numpy(side)


def tree_features(previews, scales, counts):
    """Compare offsets in common XYZ16 units. No decoded target coordinate enters its own prior."""
    links, side = relatives(counts)
    raw, logs = torch.cat(previews), torch.cat(scales)
    links, side = links.to(raw.device), side.to(raw.device)
    if raw.shape != (len(links),3,3) or logs.shape != raw.shape[:2]:
        raise ValueError('observations do not match the public tree')
    delta = raw[:,:,0]*logs.exp2()
    magnitude = torch.log2(1.+delta.abs())
    norm = torch.log2(1.+delta.norm(dim=1,keepdim=True)).expand_as(delta)
    values = torch.stack((delta.asinh()/6., magnitude, norm, logs, raw[:,:,1], raw[:,:,2]),2)
    # Gather one relation at a time. Missing relatives must not link to the last row.
    edges = []
    for ids in links.T:
        v = values[ids.clamp_min(0)].clone()
        v[:,:,1:4] = (v[:,:,1:4]-logs[:,:,None])/4.
        edges.append(torch.where((ids>=0)[:,None,None],v,0.))
    valid = (links>=0).float()
    branch = torch.where(side>=0,1-2*side,0).float()
    meta = torch.cat((valid,branch[:,None]),1)
    return torch.cat((*edges,meta[:,None].expand(-1,3,-1)),2).split([len(x) for x in previews])


class TreePrior(nn.Module):
    """Residual log odds over the frozen local prior. The control hides all tree information."""
    def __init__(self, local_only=False):
        super().__init__()
        self.local_only = local_only
        self.net = nn.Sequential(nn.Linear(31+36,80),nn.SiLU(),nn.Linear(80,80),nn.SiLU(),
                                 nn.Linear(80,DetailContext.classes))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        if self.local_only:
            x = torch.cat((x[:,:31],torch.zeros_like(x[:,31:])),1)
        return self.net(x)


@torch.no_grad()
def observations(net, heads, wire, counts, extra, logs, power):
    if power <= 0. or len(logs)!=8:
        raise ValueError('expected a noisy eight-band observation')
    fields = list(messages(net,heads,wire,counts,extra))
    previews, scales = [], []
    for j,sizes,obs,refs,values,prior in fields:
        if logs[j].shape != (len(sizes),3) or not torch.isfinite(logs[j]).all():
            raise ValueError('invalid received scale')
        previews.append(provisional(obs,refs,values,prior,power))
        scales.append(torch.repeat_interleave(logs[j],sizes,dim=0))
    tree = tree_features(previews,scales,counts)
    for j,sizes,obs,refs,values,prior in fields:
        local = peer_features(previews[j],sizes,logs[j],j,power)
        features = torch.cat((local,tree[j].reshape(-1,36)),dim=1)
        yield j,sizes,obs,refs,values,prior,features,scales[j].exp2()/65535.


@torch.no_grad()
def decode_tree(net, heads, wire, counts, extra, logs, power, local, models, *, diagnostic=None):
    """Compare receiver variants on exactly the same IQ samples, including the archived receiver."""
    outputs = {name:[] for name in models}
    for j,sizes,obs,refs,values,prior,x,scale in observations(net,heads,wire,counts,extra,logs,power):
        labels = offset_classes(values)
        base = torch.cat([local(part[:,:31]) for part in x.split(16384)])
        estimates = {name:[] for name in models}
        for start in range(0,len(obs),2048):
            sl = slice(start,start+2048)
            likelihood = (obs[sl] @ refs.T)*(2./power)+prior
            for name, model in models.items():
                bias = base[sl] if model is None else base[sl]+model(x[sl])
                estimates[name].append((likelihood+bias[:,labels]).softmax(1) @ values)
        flat = {}
        for name,parts in estimates.items():
            pred = torch.cat(parts) if parts else obs.new_empty(0)
            flat[name] = pred
            outputs[name].append(((2*pred.view(-1,3)-1)*scale).numpy())
        if diagnostic is not None and len(obs):
            first = ((obs[:,:-2] @ refs[:,:-2].T)*(2./power)+prior+base[:,labels]).softmax(1) @ values
            diagnostic(j,sizes,first,flat)
    return outputs
