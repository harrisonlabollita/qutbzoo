"""Deliberately symmetry-broken models for tests.

The zoo's lattices are all inversion symmetric, which makes H(k) and H(-k)
isospectral -- so eigenvalue comparisons alone cannot see a flipped phase, a
transposed block, or a hole sector built with a transpose where a conjugate
belongs. These models break that degeneracy on purpose.
"""

import numpy as np

from qutbzoo import chain, honeycomb


def complex_chain():
    """Chain with a complex third-neighbour hopping; inversion broken."""
    return chain(t=1.0).add_hopping((2, 0, 0), [[0.3 + 0.4j]])


def haldane_like():
    """Honeycomb with complex, sublattice-staggered second-neighbour hopping:
    time reversal broken and multi-site, so a transposed block shows up."""
    m = honeycomb(t=1.0)
    t2 = np.array([[0.2j, 0.0], [0.0, -0.2j]])
    for R in [(1, 0, 0), (0, 1, 0), (-1, 1, 0)]:
        m = m.add_hopping(R, t2)
    return m
