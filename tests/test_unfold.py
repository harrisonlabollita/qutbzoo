"""Band-unfolding tests.

Two exact statements do most of the work here, so almost nothing is checked
against a tolerance chosen by eye:

* an **unperturbed** supercell must unfold to weight exactly 1 on one
  primitive momentum and exactly 0 on the other ``|det M| - 1``, with the
  weight-1 energies equal to the primitive band energies;
* for **any** supercell, the weights of the ``|det M|`` momenta folding onto
  one supercell momentum sum to 1, and the total weight at a single momentum
  is the primitive basis dimension.

The non-diagonal supercell is not decoration. ``K = M k``, and ``M k`` equals
``M^T k`` for every diagonal cell -- so a transposed supercell matrix passes
every 2x2 test and fails only here. That is exactly the bug this module had.
"""

import numpy as np
import pytest

from qutbzoo import honeycomb, square
from qutbzoo.unfold import unfold, unfolded_spectral_function

SQRT3 = [[2, -1], [1, 1]]           # a genuinely non-diagonal supercell


def momenta(n=6, seed=3):
    rng = np.random.default_rng(seed)
    return rng.uniform(-0.5, 0.5, (n, 3)) * np.array([1, 1, 0])


def folding_partners(M, K):
    """The |det M| primitive momenta that fold onto ``K``."""
    M = np.asarray(M, dtype=float)
    n = abs(int(round(np.linalg.det(M))))
    out = []
    for g in np.ndindex(3, 3, 1):
        k = np.linalg.solve(M, K + np.array(g, dtype=float))     # k = M^-1 K
        key = tuple(np.round(k % 1.0, 9) % 1.0)
        if key not in {tuple(np.round(p % 1.0, 9) % 1.0) for p in out}:
            out.append(k)
    return out[:n] if len(out) >= n else out


def matrix_of(spec, dimension=2):
    from qutbzoo.supercell import normalize_supercell_matrix
    from qutbzoo.unfold import _as_spec

    return normalize_supercell_matrix(_as_spec(spec), dimension)


# --- the exact cases --------------------------------------------------------


@pytest.mark.parametrize("spec", [(2, 2), (3, 1), SQRT3])
@pytest.mark.parametrize("build", [square, honeycomb])
def test_unperturbed_supercell_unfolds_to_zero_or_one(build, spec):
    model = build(t=1.0)
    sc = model.supercell(*spec) if isinstance(spec, tuple) else model.supercell(spec)
    energies, weights = unfold(sc, spec, momenta())

    off = np.max(np.minimum(np.abs(weights), np.abs(weights - 1.0)))
    assert off < 1e-9, off


@pytest.mark.parametrize("spec", [(2, 2), SQRT3])
@pytest.mark.parametrize("build", [square, honeycomb])
def test_the_surviving_bands_are_the_primitive_ones(build, spec):
    """Weight 1 is not enough on its own -- those states must sit at the
    primitive band energies, which is what ties k to the right K."""
    model = build(t=1.0)
    sc = model.supercell(*spec) if isinstance(spec, tuple) else model.supercell(spec)
    ks = momenta()
    energies, weights = unfold(sc, spec, ks)

    for a, k in enumerate(ks):
        kept = np.sort(energies[a][weights[a] > 0.5])
        assert np.allclose(kept, np.sort(model.bands([k])[0]), atol=1e-9)


def test_a_transposed_supercell_matrix_is_only_caught_off_diagonal():
    """Why the non-diagonal case above has to be there.

    Unfolding with M^T instead of M is exact for a diagonal cell and wrong
    for sqrt3 x sqrt3, so a suite of 2x2 tests would pass a transposed
    implementation.
    """
    model = honeycomb(t=1.0)
    ks = momenta(4)

    M = matrix_of((2, 2))
    assert np.array_equal(M, M.T)                     # nothing to distinguish

    sc = model.supercell(SQRT3)
    Mn = matrix_of(SQRT3)
    assert not np.array_equal(Mn, Mn.T)
    good = unfold(sc, SQRT3, ks)[1]
    # feeding the transpose is a different, wrong supercell momentum
    bad = np.array([np.linalg.eigh(sc.hk(k @ Mn))[0] for k in ks])
    assert np.max(np.minimum(np.abs(good), np.abs(good - 1))) < 1e-9
    assert not np.allclose(bad, unfold(sc, SQRT3, ks)[0])


# --- the sum rules, which hold with a perturbation too ----------------------


def perturbed(sc, amplitude=0.6, seed=5):
    """Break the supercell periodicity: a site-dependent potential."""
    rng = np.random.default_rng(seed)
    return sc.add_onsite(np.diag(rng.normal(scale=amplitude, size=sc.layout.dim))
                         .astype(complex))


@pytest.mark.parametrize("spec", [(2, 2), SQRT3])
def test_weights_of_the_folding_partners_sum_to_one(spec):
    model = honeycomb(t=1.0)
    sc = model.supercell(*spec) if isinstance(spec, tuple) else model.supercell(spec)
    pert = perturbed(sc)
    M = matrix_of(spec)

    for K in momenta(3, seed=8):
        partners = folding_partners(M, K)
        assert len(partners) == abs(int(round(np.linalg.det(M))))
        total = sum(unfold(pert, spec, [k])[1][0] for k in partners)
        assert np.allclose(total, 1.0, atol=1e-9), np.max(np.abs(total - 1))


@pytest.mark.parametrize("spec", [(2, 2), SQRT3])
def test_total_weight_at_one_momentum_is_the_primitive_dimension(spec):
    """Tr P_k counts the primitive basis states, perturbed or not."""
    model = honeycomb(t=1.0)
    sc = model.supercell(*spec) if isinstance(spec, tuple) else model.supercell(spec)
    for m in (sc, perturbed(sc)):
        weights = unfold(m, spec, momenta(4))[1]
        assert np.allclose(weights.sum(axis=1), model.layout.dim, atol=1e-9)


def test_a_perturbation_actually_redistributes_weight():
    """Guard on the guard: without this, the sum rules above would pass on an
    implementation that always returned the unperturbed answer."""
    sc = honeycomb(t=1.0).supercell(2, 2)
    plain = unfold(sc, (2, 2), momenta(4))[1]
    broken = unfold(perturbed(sc), (2, 2), momenta(4))[1]

    assert np.max(np.minimum(np.abs(plain), np.abs(plain - 1))) < 1e-9
    fractional = np.minimum(np.abs(broken), np.abs(broken - 1))
    assert np.max(fractional) > 0.05, "the perturbation left the weights intact"


def test_a_magnetic_supercell_unfolds():
    """The common use: supercell, then spin, then a Neel pattern. The cell
    index has to survive the spin doubling."""
    model = square(t=1.0)
    sc = model.supercell(2, 2).to_spinful()
    stagger = np.zeros((sc.layout.dim, sc.layout.dim), dtype=complex)
    for site in range(sc.layout.n_sites):
        sign = 1.0 if site % 2 == 0 else -1.0
        for spin, s in ((0, +1), (1, -1)):
            i = sc.layout.index(site, 0, spin=spin)
            stagger[i, i] = 0.8 * sign * s
    neel = sc.add_onsite(stagger)

    weights = unfold(neel, (2, 2), momenta(4))[1]
    assert np.allclose(weights.sum(axis=1), 2 * model.layout.dim, atol=1e-9)
    assert weights.min() > -1e-12


# --- plumbing ---------------------------------------------------------------


def test_spectral_function_shape_and_normalisation():
    sc = honeycomb(t=1.0).supercell(2, 2)
    ks = momenta(5)
    omega = np.linspace(-6, 6, 601)
    A = unfolded_spectral_function(sc, (2, 2), ks, omega, eta=0.02)
    assert A.shape == (5, 601)
    assert np.all(A >= 0)
    # integrating over omega returns the total weight, i.e. the primitive dim
    integral = np.trapezoid(A, omega, axis=1)
    assert np.allclose(integral, 2.0, atol=2e-2), integral


def test_the_model_method_matches_the_function():
    sc = honeycomb(t=1.0).supercell(2, 2)
    ks = momenta(3)
    a = sc.unfold((2, 2), ks)
    b = unfold(sc, (2, 2), ks)
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_a_supercell_matrix_that_does_not_divide_is_rejected():
    sc = honeycomb(t=1.0).supercell(2, 2)          # 8 sites
    with pytest.raises(ValueError, match="does not divide"):
        unfold(sc, (3, 1), momenta(2))
