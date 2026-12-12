"""Differentiable correction of a received XYZ tree in scene coordinates."""
from dataclasses import dataclass

import numpy as np
import torch

from .center_detail import reconstruct
from .sibling_position_channel import tree_sizes


def leaf_paths(counts):
    """Return one signed coefficient per split and leaf in the eight transmitted bands."""
    groups, _ = tree_sizes(counts)
    group = np.repeat(np.arange(len(groups)), groups)
    if not len(group):
        raise ValueError('empty tree')
    slot = np.arange(len(group)) - (groups.cumsum()-groups)[group]
    pages = np.minimum(32, len(groups)-np.arange(0,len(groups),32))
    rows, weights, offset = [], [], 0
    for lengths, owners, pos, depth in ((groups,group,slot,3),(pages,group//32,group%32,5)):
        for j in range(depth):
            step = 1 << j
            pairs = (lengths+step-1)//(2*step)
            which = pos//(2*step)
            right = (lengths[owners]-which*2*step-step).clip(0,step)
            left_child = (pos%(step*2))<step
            # Unpaired nodes pass through. At upper levels mass counts groups, not leaves.
            row = offset+(pairs.cumsum()-pairs)[owners]+which
            weight = np.where(left_child,right,-step)/(step+right)
            rows.append(np.where(right>0,row,0))
            weights.append(np.where(right>0,weight,0.))
            offset += int(pairs.sum())
    return torch.from_numpy(np.stack(rows,1)),torch.from_numpy(np.stack(weights,1))


@dataclass
class WorldCorrection:
    rows: torch.Tensor
    weights: torch.Tensor
    scale: torch.Tensor
    reference: torch.Tensor
    normalizer: torch.Tensor

    def errors(self, shift):
        """Shift is in the network's [0,1] coordinate relative to the local three-copy estimate."""
        move = shift.reshape(-1,3)*self.scale
        return self.reference+(move[self.rows]*self.weights[:,:,None]).sum(1)

    def losses(self, shift):
        before = self.reference.square().sum(1)
        after = self.errors(shift).square().sum(1)
        harm = (after-before).relu()
        return after.mean()/self.normalizer, harm.mean()/self.normalizer

    def subset(self, start, end):
        """Slice complete subtrees without detaching shared ancestor gradients."""
        weights = self.weights[start:end]
        rows = self.rows[start:end].clone()
        if not weights.any():
            raise ValueError('no transmitted displacement in batch')
        rows[weights==0] = rows[weights!=0][0]
        ids, index = torch.unique(rows,return_inverse=True)
        return ids,WorldCorrection(index,weights,self.scale[ids],self.reference[start:end],self.normalizer)


def world_correction(counts, units, candidates, centers, bounds, target):
    """Freeze the received centers and world frame, retaining their errors in each leaf loss."""
    rows, weights = leaf_paths(counts)
    local = candidates[:,0].reshape(-1,3)
    units = tuple(units)
    bands = [((2*v-1)*s).numpy() for v,s in zip(local.split([len(u) for u in units]),units)]
    point = reconstruct(centers,bands,counts)
    error = point*bounds[3:]+bounds[:3]-target
    if error.shape != (len(rows),3) or not np.isfinite(error).all():
        raise ValueError('invalid world-space target')
    reference = torch.tensor(error,dtype=local.dtype)
    scale = 2*torch.cat(units)*torch.as_tensor(bounds[3:],dtype=local.dtype)
    normalizer = reference.square().sum(1).mean().clamp_min(1.e-12)
    return WorldCorrection(rows,weights.to(local),scale,reference,normalizer)


def correction_metrics(before, after):
    """Compare squared distances before averaging, so improvements cannot hide regressions."""
    original = np.square(np.asarray(before,dtype=np.float64)).sum(1)
    updated = np.square(np.asarray(after,dtype=np.float64)).sum(1)
    delta = updated-original
    harm = delta.clip(min=0.)
    return dict(points=len(delta),baseline_rmse=float(original.mean()**.5),
                rmse=float(updated.mean()**.5),p99=float(np.quantile(np.sqrt(updated),.99)),
                maximum=float(updated.max()**.5),harm_sum=float(harm.sum()),
                improvement_sum=float((-delta).clip(min=0.).sum()),baseline_sum=float(original.sum()),
                max_extra_squared=float(harm.max()),worst_point=int(harm.argmax()),
                harm_ratio=float(harm.sum()/max(original.sum(),1.e-20)))
