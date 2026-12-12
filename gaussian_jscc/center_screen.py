"""Camera supervision for shared displacements of the upper JSCC tree."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .center_link import Section, subcenters
from .local_response import rotation_matrix
from .pair_frame import source_order
from .range_experiment import ENDPOINT, TRAIN, scene_data, tier_vector, write
from .sibling_geometry_audit import cameras


def camera_metrics(xyz, factor, camera):
    """Accumulate J'J and J'(J Sigma J' + 0.3 I)^-1 J, using the rasterizer pixel floor."""
    r = torch.as_tensor(camera.rotation).to(xyz)
    p = xyz @ r.T + torch.as_tensor(camera.translation).to(xyz)
    f = torch.as_tensor(camera.focal).to(xyz)
    uv = p[:, :2] / p[:, 2:].clamp_min(.2)
    pixel = uv*f + torch.as_tensor(camera.principal).to(xyz)
    live = ((p[:, 2] > .2) & (pixel >= 0).all(1) & (pixel[:, 0] < camera.image_width)
            & (pixel[:, 1] < camera.image_height))
    i = live.nonzero().flatten()
    j = (r[:2] - uv[i, :, None]*r[2]) * (f/p[i, 2:])[:, :, None]
    shape = j @ factor[i]
    # Solve by a 2x2 Cholesky factor. Use double for very thin, elongated splats.
    c = shape.double()
    a = (c[:, 0].square().sum(1) + .3).sqrt()
    b = (c[:, 0]*c[:, 1]).sum(1)/a
    d = (c[:, 1].square().sum(1) + .3 - b.square()).sqrt()
    row = j[:, 0]/a[:, None]
    whitened = torch.stack((row, (j[:, 1]-row*b[:, None])/d[:, None]), 1).to(xyz)
    return i, j.transpose(1, 2) @ j, whitened.transpose(1, 2) @ whitened


@torch.no_grad()
def point_metrics(raw, views):
    factor = rotation_matrix(raw[:, 7:11]) * raw[:, None, 4:7].clamp(-20, 10).exp()
    metrics = raw.new_zeros(len(raw), 2, 3, 3)
    for camera in views.values():
        for start in range(0, len(raw), 65536):
            sl = slice(start, start+65536)
            i, plane, size = camera_metrics(raw[sl, :3], factor[sl], camera)
            metrics[sl, 0][i] += plane
            metrics[sl, 1][i] += size
    return metrics/len(views)


def aggregate(metrics, ids, counts):
    # All descendants of one subcenter translate by the same world-space vector.
    if len(ids) != int(counts.sum()):
        raise ValueError('incorrect point multiplicities')
    start = np.cumsum(counts.numpy())-counts.numpy()
    sums = np.add.reduceat(metrics.numpy()[ids], start, axis=0, dtype=np.float64)
    return torch.from_numpy(sums).float()


def prepare(root, out):
    out.mkdir(parents=True, exist_ok=False)
    saved = torch.load(root/'output'/ENDPOINT/'checkpoints/final.pt', map_location='cpu', weights_only=True)
    scenes = json.loads((Path(__file__).resolve().parents[1]/'configs/attribute_context_three_scenes.json')
                        .read_text(encoding='utf8'))['scenes']
    meta = {}
    for index, name in enumerate(TRAIN):
        rec = saved['plan']['scene_records'][name]
        src = next(s['source'] for s in scenes if s['name'] == name)
        raw, _, geom, grid, order = scene_data(root, name)
        for split, n, tiers in (('train', 16, range(4)), ('validation', 8, [4])):
            names = rec[split+'_view_names']
            selected = [names[i*len(names)//n] for i in range(n)]
            if set(selected) & set(rec['test_view_names']):
                raise ValueError('test camera in supervision')
            views = cameras(root/src, dict(rec, test_view_names=selected))
            metrics = point_metrics(raw[:, :11], views)
            meta[name+'_'+split] = selected
            for tier in tiers:
                q = tier_vector(root, grid, geom, order, min(tier, 3), 42+index*100+tier)
                x, sizes, counts = subcenters(grid, q)
                ids, _, _ = source_order(q)
                mat = aggregate(metrics, order[ids], counts)
                key = f'{name}_{tier}'
                meta[key] = hashlib.sha256(q.tobytes()).hexdigest()
                torch.save(dict(x=x, sizes=sizes, counts=counts, matrix=mat, span=geom.span,
                                lower=geom.lower), out/(key+'.pt'))
                print('screen metrics', key, len(mat), flush=True)
    write(out/'views.json', meta)


def windows(data, width=32):
    for i in range(0, len(data['x']), width):
        section = Section(data['sizes'][i:i+width])
        sl = slice(i*4, (i+width)*4)
        yield (data['x'][i:i+width], section, data['span'], data['lower'],
               data['counts'][sl].float(), data['matrix'][sl])


def distortions(delta, counts, matrix):
    """Return per-center squared shifts with point multiplicity already included."""
    world = delta.square().sum(1)*counts
    image = (delta[:, None, :]*(matrix @ delta[:, None, :, None]).squeeze(-1)).sum(2)
    return torch.cat((world[:, None], image.clamp_min(0)), 1)/counts.mean()
