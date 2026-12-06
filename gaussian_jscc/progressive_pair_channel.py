"""Code q3 enhancements in a pairwise spatial Haar basis on delivered coordinates."""
from collections import OrderedDict
from dataclasses import replace
import hashlib
import math

import numpy as np
import torch
from torch import nn

from .successive_channel import ChannelMapping


class BandMapping(ChannelMapping):
    """A shared nonlinear projection with a learned offset for the detail band."""
    def __init__(self, inputs, outputs, hidden, **kwargs):
        super().__init__(inputs, outputs, hidden, **kwargs)
        self.detail_offset = nn.Parameter(torch.zeros(inputs))

    def forward(self, value, snr, high):
        return super().forward(value + high[..., None] * self.detail_offset, snr)


class PairLayout:
    def __init__(self, partners):
        self.partner = partners
        indices = torch.arange(partners.shape[1], device=partners.device)
        self.high = partners < indices
        self.paired = partners != indices

    def transform(self, value):
        """The normalized sum and difference occupy the original two rows; H=H.inverse()."""
        other = value.gather(1, self.partner[..., None].expand_as(value))
        combined = torch.where(self.high[..., None], other-value, value+other) * math.sqrt(.5)
        return torch.where(self.paired[..., None], combined, value)


def nearest_pairs(coords, span):
    # Each round commits all reciprocal nearest neighbors. They cannot compete
    # with each other and would also be chosen by a stable shortest-edge greedy pass.
    world = coords.astype(np.float64) * span
    delta = world[:, None] - world[None, :]
    distance = np.einsum('ijk,ijk->ij', delta, delta)
    np.fill_diagonal(distance, np.inf)
    remaining = np.arange(len(world))
    result = remaining.copy()
    while len(remaining) > 1:
        closest = distance.argmin(axis=1)
        mutual = closest[closest] == np.arange(len(remaining))
        paired = remaining[mutual]
        result[paired] = remaining[closest[mutual]]
        remaining = remaining[~mutual]
        distance = distance[~mutual][:, ~mutual]
    return result


class PairMatcher:
    def __init__(self, mode):
        self.mode = mode
        self.cache = OrderedDict()
        self.span = None

    def set_geometry(self, geometry):
        self.span = geometry.span.numpy().astype(np.float64)
        self.span_key = self.span.tobytes()

    def layout(self, xyz, q):
        if self.span is None or xyz is None or xyz.shape != (*q.shape, 3):
            raise ValueError('q3 matching requires the delivered XYZ and scene geometry')
        # Matching exclusively uses the integer XYZ16 grid and packet donor rows.
        # Hash each original block so randomized training minibatches and packet
        # batches share their cached topology. Padded lengths may differ.
        coords = (xyz.detach()*65535).round().to(dtype=torch.int32, device='cpu').numpy()
        donors = (q == 3).cpu().numpy()
        partners = np.broadcast_to(np.arange(q.shape[1], dtype=np.int64), tuple(q.shape)).copy()
        for i, mask in enumerate(donors):
            ids = np.flatnonzero(mask)
            if len(ids) < 2:
                continue
            selected = coords[i, ids].astype('<u2')
            key = (self.span_key, ids.astype('<u4').tobytes(), selected.tobytes())
            matched = self.cache.get(key)
            if matched is None:
                if self.mode == 'nearest':
                    matched = nearest_pairs(selected, self.span)
                else:
                    digest = hashlib.blake2b(b''.join(key), digest_size=8).digest()
                    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, 'little')))
                    order = rng.permutation(len(ids))[:len(ids)//2*2].reshape(-1, 2)
                    matched = np.arange(len(ids))
                    matched[order[:, 0]], matched[order[:, 1]] = order[:, 1], order[:, 0]
                self.cache[key] = matched
                if len(self.cache) > 32768:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(key)
            partners[i, ids] = ids[matched]
        return PairLayout(torch.from_numpy(partners).to(q.device))


def make_pair_codec(base, mode, seed=42):
    from .progressive_attribute_channel import LayeredAttributeCodec, THREE_RATES
    if mode not in ('pointwise', 'random', 'nearest') or base.layer_config.rates != THREE_RATES:
        raise ValueError('expected a three-tier codec and pointwise, random, or nearest mode')
    if base.layer_config.pair_mode != 'none' or base.layer_config.q2_proxy_samples:
        raise ValueError('q3 training requires the original pointwise prefix')
    cfg = replace(base.layer_config, pair_mode='none' if mode == 'pointwise' else mode)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = LayeredAttributeCodec(base.semantic, cfg)
    # Give all arms identical new base projections and copy every frozen
    # parameter and buffer, including the mixed-only receiver flag.
    new = ('encoders.2.', 'decoders.2.')
    inherited = {key: value for key, value in base.state_dict().items() if not key.startswith(new)}
    missing, extra = model.load_state_dict(inherited, strict=False)
    if extra or set(missing) != {key for key in model.state_dict() if key.startswith(new)}:
        raise RuntimeError('q3 pair model did not exactly inherit the frozen modules')
    return model.eval()
