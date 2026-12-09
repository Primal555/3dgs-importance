"""Match genuine cross-tier edges and stratify them using source attributes only for evaluation."""
import torch

from .attribute_neighborhood import diagnostic_edge
from .pointnet_context import gather
from .position_delivery import delivered_positions
from .progressive_attribute_supervision import assess_attributes
from .semantic_attribute_codec import log_shape


@torch.no_grad()
def edge_cohorts(model, scene, layouts, cap, target, retained_q):
    device = next(model.parameters()).device
    cohorts = {(a, lower): [] for a in range(1, cap+1) for lower in (True, False)
               if (a > 1 if lower else a < cap)}
    offset = 0
    for features, q in zip(scene.groups, layouts):
        q = q.to(device)
        active = q > 0
        xyz = delivered_positions(features[..., :3].to(device), q, model.cfg)
        ids, valid, _ = model.neighbor.neighborhood(xyz, active)
        valid = valid & (ids != torch.arange(q.shape[1], device=device)[None, :, None])
        retained_id = active.flatten().long().cumsum(0).reshape_as(q) - 1 + offset
        donor_id = gather(retained_id, ids)
        for (tier, lower), parts in cohorts.items():
            edge = diagnostic_edge(q, ids, valid, tier, lower=lower)
            parts.append(torch.stack((retained_id[edge.any(-1)], donor_id[edge])).cpu())
        offset += int(active.sum())
    result = {}
    for key, parts in cohorts.items():
        recipients, donors = torch.cat(parts, 1)
        if not len(recipients):
            continue
        sample = torch.linspace(0, len(recipients)-1, min(4096, len(recipients)), dtype=torch.double).long()
        a, b = recipients[sample], donors[sample]
        dc = (target[a, 11:14] - target[b, 11:14]).square().mean(1)
        shape = (log_shape(target[a])-log_shape(target[b])).square().mean((1, 2))
        strata = dict(all=a, similar=a[(dc <= dc.median()) & (shape <= shape.median())],
                      dc_discontinuity=a[dc > dc.quantile(.75)], shape_discontinuity=a[shape > shape.quantile(.75)])
        result[key] = (recipients, torch.bincount(retained_q[donors], minlength=4).tolist(), strata)
    return result


def cohort_errors(raw, target, strata, cameras, device):
    return {name: assess_attributes(raw[ids], target[ids], cameras, device)
            for name, ids in strata.items() if len(ids)}
