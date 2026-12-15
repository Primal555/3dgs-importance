"""Exact JSCC payload changes for a single PLY-row action with all other tiers fixed.

The current geometry experiment treats tier order and block lengths as public.
All values here are complex channel uses under that same assumption.
"""
import numpy as np

from .progressive_allocation_codec import checked_tiers
from .progressive_attribute_channel import THREE_RATES
from .sibling_geometry import BLOCK
from .sibling_position_channel import RATES, ROOT_PAGE


def _block_terms(n):
    """Leaves, three local detail counts and their occupied per-block ranges."""
    pairs = n[..., None] // np.array([2, 4, 8])
    return np.concatenate((n[..., None], pairs, (pairs > 0).sum(-1, keepdims=True)), axis=-1)


def _geometry(terms):
    # The binary tail is local to each Morton block. The remaining group centers
    # share the upper tree across blocks, including its last partially filled page.
    kept, d0, d1, d2, ranges = np.moveaxis(terms, -1, 0)
    groups = kept-d0-d1-d2
    centers = (groups+31)//32
    pages = (groups+ROOT_PAGE-1)//ROOT_PAGE
    # Same odd-tail rule as sibling_position_channel.band_rows.
    upper = [(groups+s-1)//(2*s) for s in (1, 2, 4, 8, 16, 32, 64)]
    details = [d0, d1, d2, *upper[:5]]
    ranges = ranges + sum((d+31)//32 for d in upper[:5])
    top_ranges = 15*sum((d+31)//32 for d in upper[5:])
    # center_link.pack(joint, 9, True) and the repeated second round.
    extra = (9+27)*centers
    return dict(pilot=32*(kept > 0), frame=864*(kept > 0),
                upper_two=36*pages+24*(centers-pages)+2*top_ranges+extra,
                upper_third=top_ranges+extra, refinement=18*centers,
                lower=15*ranges+3*sum(d*k for d, k in zip(details, RATES[:8])),
                range_refinement=9*ranges, range_third=15*ranges,
                detail_round_2=3*sum(details), detail_round_3=3*sum(details))


class AllocationUses:
    """Whole-layout ledger and counterfactual q0..qK costs, in original PLY order."""

    def __init__(self, scene, original_q, through):
        self.tiers = checked_tiers(original_q, len(scene.raw), through).numpy()
        self.rates = np.asarray(THREE_RATES[:through+1], dtype=np.int64)
        self.blocks = np.empty(len(self.tiers), dtype=np.int64)
        self.blocks[scene.order] = np.arange(len(self.tiers))//BLOCK
        # A q3 point needs all three gains, even with no q1-only or q2-only rows.
        n = (len(self.tiers)+BLOCK-1)//BLOCK
        histogram = np.bincount(self.blocks*(through+1)+self.tiers, minlength=n*(through+1))
        histogram = histogram.reshape(n, through+1)[:, 1:]
        self.donors = np.cumsum(histogram[:, ::-1], axis=1)[:, ::-1]
        level = self.donors[:, 0]
        total = _block_terms(level).sum(0)
        fields = _geometry(total)
        self.fields = {key: int(x) for key, x in fields.items()}
        self.fields.update(attributes=int(self.rates[self.tiers].sum()),
                           gain=6*int((self.donors > 0).sum()))
        # A single keep/drop edit has only BLOCK possible starting occupancies.
        # Recalculate global tail and range sizes even when just one block changes.
        before = np.arange(BLOCK+1)
        self.geometry_changes = {}
        for shift in (-1, 1):
            after = (before+shift).clip(0, BLOCK)
            changed = _geometry(total+_block_terms(after)-_block_terms(before))
            self.geometry_changes[shift] = sum(changed.values())-sum(fields.values())

    def changes(self, rows):
        """Signed deltas. Each candidate is applied to the original layout independently."""
        rows = np.asarray(rows)
        if (rows.ndim != 1 or rows.dtype.kind not in 'iu' or
                (rows < 0).any() or (rows >= len(self.tiers)).any()):
            raise ValueError('需要有效的 PLY 行号')
        old = self.tiers[rows, None]
        counts = self.donors[self.blocks[rows]]
        keep = counts[:, 0]
        tiers = np.arange(len(self.rates))[None]
        # Remove this point, then restore each possible prefix including q0.
        needed = (counts-(old >= tiers[:, 1:]) > 0).sum(1, keepdims=True)
        gains = 6*(np.maximum(needed, tiers)-(counts > 0).sum(1, keepdims=True))
        xyz = np.where((old > 0) & (tiers == 0), self.geometry_changes[-1][keep, None],
                       np.where((old == 0) & (tiers > 0), self.geometry_changes[1][keep, None], 0))
        return self.rates[None]-self.rates[old]+gains+xyz

    def histogram(self):
        """Count signed single-point changes, including candidates for q0 reactivation."""
        result = {}
        for old in range(len(self.rates)):
            rows = np.flatnonzero(self.tiers == old)
            if not len(rows):
                continue
            delta = self.changes(rows)
            for new in range(len(self.rates)):
                if new != old:
                    values, counts = np.unique(delta[:, new], return_counts=True)
                    result[f'q{old}_to_q{new}'] = {str(v): int(n) for v, n in zip(values, counts)}
        return result
