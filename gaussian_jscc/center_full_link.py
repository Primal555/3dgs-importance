"""Full retained-point geometry and attribute signals for a fixed public tier layout."""
from types import SimpleNamespace

import numpy as np
import torch

from .center_detail import reconstruct, transmit_details, receive_details
from .center_link import Section, noise, pilot, send, subcenters, transmit
from .center_reliability import evidence, third_round
from .center_reliability_evaluation import ledger
from .pair_frame import source_order
from .sibling_position_channel import analyze, complex_noise


def world_signal(bounds, curve, table, seed, snr):
    """Use the learned root encoder at world and local resolution, six repetitions each."""
    v = torch.as_tensor(bounds, dtype=torch.float64)
    if v.shape != (6,) or not torch.isfinite(v).all() or (v[3:] <= 0).any():
        raise ValueError('invalid world frame')
    # Normalize the bounding box without sending a scene-dependent normalization scale.
    u = torch.sigmoid(v/64.)
    local = (u*128).frac()
    z = curve.encode(torch.stack((u, local)).float(), table)
    copies = z[None].expand(6,-1,-1,-1)
    return copies + noise(copies, seed, snr)


@torch.no_grad()
def world_decode(wave, curve, table, power):
    return world_tensor(wave, curve, table, power).cpu().numpy()


def world_tensor(wave, curve, table, power):
    if wave.shape != (6,2,6,24) or not torch.isfinite(wave).all():
        raise ValueError('invalid frame waveform')
    coarse, fine = wave.double().mean(0).float()
    # Match each subinterval of the global neural curve at the received local position.
    if power:
        # The local coordinate has a much narrower likelihood after combining.
        grid = torch.linspace(0.,1.,32769,device=wave.device)
        scores = fine @ curve.encode(grid,table).T
        offset = (scores.double()*(12./power)).softmax(-1) @ grid.double()
        offset = offset.float()
    else:
        offset = curve.decode(fine, table, 0.)[:,0]
    candidates = (torch.arange(128, device=wave.device) + offset[:,None])/128.
    codes = curve.encode(candidates, table)
    i = (codes*coarse[:,None,:]).sum(-1).argmax(-1)
    u = (i.double()+offset.double())/128.
    frame = (64.*torch.logit(u)).float()
    if not torch.isfinite(frame).all() or (frame[3:] <= 0).any():
        raise ValueError('invalid received frame')
    return frame


def gain_signal(gains, curve, table, seed, snr):
    values = torch.as_tensor(gains, dtype=torch.float32)
    if (values <= 0).any() or not values.isfinite().all():
        raise ValueError('invalid block gain')
    z = curve.encode(values.log2().sigmoid(), table)
    return z + noise(z, seed, snr)


@torch.no_grad()
def gain_decode(y, curve, table, power):
    return gain_tensor(y, curve, table, power).cpu().numpy()


def gain_tensor(y, curve, table, power):
    u = curve.decode(y, table, power)[...,0]
    gains = torch.logit(u).exp2()
    if not gains.isfinite().all() or (gains <= 0).any():
        raise ValueError('invalid received block gain')
    return gains


def attribute_observations(clean, ids, n, tiers, seed, snr):
    """Pair the original noise by retained ID. Only occupied complex slots are sent."""
    mask = np.arange(48)[None,:] < np.array([0,8,24,48])[tiers,None]
    wire = clean[mask]
    if snr is not None:
        wire += complex_noise((n,48),seed+31,snr)[ids][mask]
    z = np.zeros_like(clean)
    z[mask] = wire
    return z, len(wire)


def received_scene(unit, bounds, gains, counts, tiers, attributes):
    if (unit.shape != (len(tiers),3) or not np.isfinite(unit).all()
            or len(gains) != len(counts) or sum(counts) != len(tiers)):
        raise ValueError('coordinate and attribute layouts differ')
    return SimpleNamespace(unit=unit, bounds=bounds, gains=gains, counts=counts,
                           tiers=tiers, attributes=attributes)


@torch.no_grad()
def geometry(grid, q, frame, sender, receiver, head, snr, seed):
    """Compare upper-center interventions over exactly one lower-level observation."""
    ids, _, counts = source_order(q)
    exact = grid[ids]/65535.
    x, sizes, _ = subcenters(grid, q)
    page, remote = Section(sizes), Section(sizes.clone())
    target = x[page.valid].numpy()
    low = analyze(exact, counts)[:8]
    if not np.allclose(reconstruct(target, low, counts), exact, atol=1.e-7, rtol=0.):
        raise ValueError('lower tree does not invert the source order')
    tx, tx_ranges, tx_low = sender
    rx, rx_ranges, rx_low = receiver
    tx_tables, rx_tables = tx.tables(), rx.tables()
    draw = seed*64
    power = pilot(x, draw, snr)
    upper = transmit(tx, tx_ranges, page, x, tx_tables, snr)
    y = send(page, upper, 'joint', 9, True, draw, snr)
    extra = third_round(page, upper, 9, draw, snr)
    counts_upper = ledger(page, upper, 9)
    if len(y)+len(extra)+32 != sum(counts_upper.values()):
        raise ValueError('upper waveform mismatch')
    w = world_signal(frame, tx.root, tx_tables[0], draw+36, snr)
    bounds = world_decode(w, rx.root, rx_tables[0], power)
    z = transmit_details(tx_low, tx_ranges, low, counts, snr, draw+16)
    details = receive_details(rx_low, rx_ranges, z, counts, power)
    positions = dict(xyz16=(exact, frame), ideal_upper=(reconstruct(target, details, counts), bounds))
    for label, additional in (('two',None),('three',extra)):
        obs = evidence(rx, rx_ranges, remote, rx_tables, y, power, 9, additional)
        for variant, model in (('original',None),('checked',head)):
            centers, _ = obs.fuse(model)
            positions[label+'_'+variant] = (reconstruct(centers.numpy(), details, counts), bounds)
    uses = dict(pilot=32, upper_two=len(y), third=len(extra), lower=len(z), frame=w.numel()//2)
    return positions, uses, power
