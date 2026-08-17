"""Supercell tests.

The load-bearing one is band folding: a supercell spectrum at ``K`` must be
exactly the union of the primitive spectra at the ``|det M|`` momenta that
fold onto it. That single invariant constrains the coset enumeration, the
displacement formula, the M convention and the completeness of the hopping
expansion simultaneously -- a supercell that drops or misplaces any hopping
fails it.

The folding partners are found here by an independent brute-force search,
deliberately *not* by reusing ``coset_representatives``, so the test does not
check the library against itself.
"""

import itertools

import numpy as np
import pytest

from _models import complex_chain, folding_partners, haldane_like
from qutbzoo import chain, honeycomb, square, triangular
from qutbzoo.supercell import coset_representatives, normalize_supercell_matrix

RNG = np.random.default_rng(8161)


@pytest.mark.parametrize(
    "model, spec",
    [
        (chain(t=1.0), (2,)),
        (chain(t=1.0), (3,)),
        (square(t=1.0, tp=-0.3), (2, 2)),
        (square(t=1.0), (2, 1)),
        (triangular(t=1.0), ([[2, 1], [-1, 1]],)),   # sqrt3 x sqrt3, det 3
        (triangular(t=1.0), ([[1, -1], [1, 2]],)),   # a different det-3 cell
        (honeycomb(t=1.0), (2, 2)),
        (honeycomb(t=0.8), ([[1, 1], [-1, 1]],)),    # det 2, non-orthogonal
        (complex_chain(), (2,)),                     # inversion broken
        (complex_chain(), (3,)),
        (haldane_like(), (2, 2)),                    # TR broken, multi-site
        (haldane_like(), ([[2, 1], [-1, 1]],)),
    ],
)
def test_bands_fold(model, spec):
    M = normalize_supercell_matrix(spec, model.dimension)
    sc = model.supercell(*spec)
    n_cells = abs(int(round(np.linalg.det(M))))
    assert sc.layout.n_sites == n_cells * model.layout.n_sites

    for _ in range(6):
        K = RNG.uniform(-0.5, 0.5, size=3)
        K[model.dimension:] = 0.0
        partners = folding_partners(M, K)
        assert len(partners) == n_cells
        primitive = np.concatenate([model.bands([k]).ravel() for k in partners])
        assert np.allclose(np.sort(sc.bands([K]).ravel()), np.sort(primitive), atol=1e-10)


@pytest.mark.parametrize(
    "model, n_bonds",
    [
        (square(t=1.0), 16),      # 4 sites x 4 neighbours
        (honeycomb(t=1.0), 24),   # 8 sites x 3 neighbours
    ],
)
def test_supercell_hoppings_match_site_geometry(model, n_bonds):
    """Spectra are invariant under basis permutation and transposition, so
    no eigenvalue test can verify that matrix index p *means* site p. This
    ties index -> position -> hopping directly: T(S)[p, q] must be -t exactly
    when sites p and q sit one bond length apart across the supercell
    translation S, and zero otherwise.
    """
    t = 1.0
    sc = model.supercell(2, 2)
    n = sc.layout.dim
    A = sc.units
    found = 0
    for S in itertools.product(range(-2, 3), range(-2, 3), [0]):
        T = sc.hoppings.get(S, np.zeros((n, n), dtype=complex))
        shift = np.asarray(S, dtype=float) @ A
        for p in range(n):
            for q in range(n):
                d = sc.site_positions[q] + shift - sc.site_positions[p]
                is_bond = np.isclose(np.linalg.norm(d), 1.0)
                expected = -t if is_bond else 0.0
                assert np.isclose(T[p, q], expected), (
                    f"S={S} p={p} q={q} separation={np.linalg.norm(d):.4f} "
                    f"got {T[p, q]} expected {expected}"
                )
                found += is_bond
    assert found == n_bonds


def test_site_ordering_is_cell_major():
    """Relabelling sites is physically a no-op -- index and geometry move
    together -- but the cell-major order is public: downstream code (the
    irrep basis, cluster partitioning, obe shells) reads it. So pin it.

    Cell-major means consecutive runs of ``n_sites`` belong to one primitive
    cell, hence every such run repeats the primitive intra-cell geometry.
    """
    prim = honeycomb(t=1.0)
    sc = prim.supercell(2, 2)
    n_site = prim.layout.n_sites
    ab = prim.site_positions[1] - prim.site_positions[0]
    for cell in range(sc.layout.n_sites // n_site):
        block = sc.site_positions[cell * n_site : (cell + 1) * n_site]
        assert np.allclose(block[1] - block[0], ab)


def test_identity_supercell_is_a_no_op_spectrally():
    m = square(t=1.0, tp=-0.2)
    sc = m.supercell(1, 1)
    assert sc.layout.dim == m.layout.dim
    ks = RNG.uniform(-0.5, 0.5, size=(8, 3))
    assert np.allclose(sc.bands(ks), m.bands(ks))


def test_supercells_compose():
    """Doubling twice must equal quadrupling."""
    m = chain(t=1.0)
    ks = RNG.uniform(-0.5, 0.5, size=(8, 1))
    twice = m.supercell(2).supercell(2)
    quad = m.supercell(4)
    assert np.allclose(np.sort(twice.bands(ks), axis=1), np.sort(quad.bands(ks), axis=1))


def test_site_positions_tile_the_supercell():
    m = square(t=1.0).supercell(2, 2)
    got = {tuple(np.round(r, 9)) for r in m.site_positions}
    want = {(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)}
    assert got == want
    assert np.allclose(m.units[:2, :2], [[2.0, 0.0], [0.0, 2.0]])


def test_triangular_K_point_folds_to_gamma():
    """The sqrt3 x sqrt3 cell exists precisely to make 120-degree order
    commensurate: K must land on Gamma, so the supercell spectrum at Gamma
    contains the primitive spectrum at K."""
    m = triangular(t=1.0)
    # K = (1/3, -1/3) is the zone corner; [[2,-1],[1,1]] is the det-3 cell it
    # is commensurate with. [[2,1],[-1,1]] is *not* -- it folds (1/3, 1/3),
    # which is a generic point rather than K.
    M = normalize_supercell_matrix(([[2, -1], [1, 1]],), 2)
    K = np.array([1 / 3, -1 / 3, 0.0])
    assert np.allclose(M @ K, np.rint(M @ K))          # K folds onto Gamma
    sc = m.supercell([[2, -1], [1, 1]])
    at_K = m.bands([K]).ravel()[0]
    assert np.any(np.isclose(sc.bands([[0.0, 0.0, 0.0]]).ravel(), at_K, atol=1e-10))


@pytest.mark.parametrize(
    "M, n_expected",
    [
        (np.diag([2, 2, 1]), 4),
        (np.diag([3, 1, 1]), 3),
        (np.array([[2, 1, 0], [-1, 1, 0], [0, 0, 1]]), 3),
        (np.array([[1, 1, 0], [-1, 1, 0], [0, 0, 1]]), 2),
    ],
)
def test_coset_representatives_are_complete_and_distinct(M, n_expected):
    reps = coset_representatives(M)
    assert len(reps) == n_expected
    Minv = np.linalg.inv(M)
    keys = {tuple(np.round((r @ Minv) % 1.0, 6) % 1.0) for r in reps}
    assert len(keys) == n_expected      # no two representatives share a class
    for r in reps:                      # and each lies inside the supercell
        f = r @ Minv
        assert np.all(f > -1e-9) and np.all(f < 1.0 - 1e-9), f"{r} -> frac {f}"


def test_every_primitive_cell_maps_to_exactly_one_representative():
    """Completeness the other way round: a scan of primitive translations
    must each be reachable as ``s @ M + c`` for exactly one ``c``."""
    M = np.array([[2, 1, 0], [-1, 1, 0], [0, 0, 1]])
    reps = coset_representatives(M)
    Minv = np.linalg.inv(M)
    for n in itertools.product(range(-4, 5), range(-4, 5), [0]):
        hits = [
            c for c in reps
            if np.allclose((np.array(n) - c) @ Minv, np.rint((np.array(n) - c) @ Minv))
        ]
        assert len(hits) == 1, f"cell {n} matched {len(hits)} representatives"


def test_rejects_bad_supercell_specs():
    m = square()
    with pytest.raises(ValueError, match="singular"):
        m.supercell([[1, 1], [2, 2]])
    with pytest.raises(ValueError, match="integer"):
        m.supercell([[1.5, 0], [0, 1]])
    with pytest.raises(ValueError, match="repeat factors"):
        m.supercell(2, 2, 2)          # only two periodic directions
    with pytest.raises(ValueError, match="non-periodic direction"):
        chain().supercell([[2, 0, 0], [0, 2, 0], [0, 0, 1]])
