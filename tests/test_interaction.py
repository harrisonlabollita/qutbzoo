"""Interaction tests.

The Hartree-Fock emitter is checked against closed forms that are known
independently of the implementation -- ``U <n_dn>`` for a Hubbard term,
``z V <n>`` for an extended one -- and against Hermiticity, which the
LatticeModel constructor enforces and which a missing conjugate would break
for a complex density matrix.
"""

import numpy as np
import pytest

from qutbzoo import BasisLayout, chain, honeycomb, square
from qutbzoo.interaction import DensityDensity

ZERO3 = (0, 0, 0)


def one_orbital_spinful():
    return chain(t=1.0).to_spinful()


def test_hubbard_hartree_is_U_times_the_opposite_spin_density():
    """The textbook result, and the reason the 1/2 in the Hamiltonian must
    cancel against the double sum: a wrong factor shows up here directly."""
    U = 2.5
    m = one_orbital_spinful()
    V = DensityDensity(m.layout).hubbard(U)
    n_up, n_dn = 0.3, 0.7
    rho = {ZERO3: np.diag([n_up, n_dn]).astype(complex)}
    hf = V.hartree_fock(rho)
    assert np.isclose(hf[ZERO3][0, 0], U * n_dn)
    assert np.isclose(hf[ZERO3][1, 1], U * n_up)


def test_hubbard_hartree_in_the_fully_polarised_limit():
    U = 3.0
    V = DensityDensity(one_orbital_spinful().layout).hubbard(U)
    hf = V.hartree_fock({ZERO3: np.diag([1.0, 0.0]).astype(complex)})
    assert np.isclose(hf[ZERO3][0, 0], 0.0)     # up sees no down electrons
    assert np.isclose(hf[ZERO3][1, 1], U)       # down sees a full up channel


def test_hubbard_fock_vanishes_for_a_collinear_density_matrix():
    """The exchange term is the spin-flip channel: it must be zero unless
    the density matrix itself is spin off-diagonal."""
    U = 2.0
    V = DensityDensity(one_orbital_spinful().layout).hubbard(U)
    collinear = {ZERO3: np.diag([0.4, 0.6]).astype(complex)}
    assert np.isclose(V.hartree_fock(collinear)[ZERO3][0, 1], 0.0)

    m_xy = 0.2 + 0.1j
    canted = {ZERO3: np.array([[0.5, m_xy], [np.conj(m_xy), 0.5]])}
    hf = V.hartree_fock(canted)
    assert np.isclose(hf[ZERO3][0, 1], -U * np.conj(m_xy))


def test_extended_hubbard_hartree_counts_every_neighbour():
    """A chain has two neighbours, so the Hartree shift is 2 V n -- this
    fails if the -R partner is not generated, or is generated twice."""
    Vnn, n = 1.5, 0.4
    layout = one_orbital_spinful().layout
    idx = layout.select()
    V = DensityDensity(layout).between(Vnn, idx, idx, R=(1, 0, 0))
    rho = {ZERO3: np.diag([n, n]).astype(complex)}
    hf = V.hartree_fock(rho, fock=False)
    total_density = 2 * n                       # both spins on the neighbour
    assert np.isclose(hf[ZERO3][0, 0], 2 * Vnn * total_density)


def test_flavor_density_couples_every_distinct_pair_once():
    """The THF on-site term: eight flavours give 28 distinct pairs. Counting
    them via the Hartree shift of a uniformly filled shell is independent of
    how the matrix is stored."""
    U, n = 1.0, 0.5
    layout = BasisLayout(
        (4,), has_spin=True,
        orbital_labels=[{"orb": o, "valley": v} for o in "AB" for v in "+-"],
    )
    V = DensityDensity(layout).flavor_density(U).check()
    assert layout.dim == 8
    assert np.count_nonzero(V.terms[ZERO3]) == 8 * 7          # 28 pairs, both orders
    rho = {ZERO3: np.diag([n] * 8).astype(complex)}
    hf = V.hartree_fock(rho, fock=False)
    # each flavour sees the other seven
    assert np.allclose(np.diag(hf[ZERO3]), 7 * U * n)


def test_hubbard_can_be_restricted_by_label():
    """The f-only Hubbard of a periodic Anderson model: c orbitals must be
    left alone."""
    U = 2.0
    m = honeycomb(t=1.0).to_spinful()
    V = DensityDensity(m.layout).hubbard(U, sublattice="B").check()
    rho = {ZERO3: np.diag([0.5] * m.layout.dim).astype(complex)}
    hf = V.hartree_fock(rho, fock=False)
    a_idx = m.layout.select(sublattice="A")
    b_idx = m.layout.select(sublattice="B")
    assert np.allclose(np.diag(hf[ZERO3])[a_idx], 0.0)
    assert np.allclose(np.diag(hf[ZERO3])[b_idx], U * 0.5)


@pytest.mark.parametrize("fock", [True, False])
def test_mean_field_term_is_hermitian_and_composes_with_a_model(fock):
    """Adding the emitted term to a model exercises LatticeModel's own
    Hermiticity check. With a complex density matrix this fails if the Fock
    term drops its conjugate.
    """
    rng = np.random.default_rng(11)
    m = square(t=1.0).to_spinful()
    d = m.layout.dim
    idx = m.layout.select()
    V = (DensityDensity(m.layout)
         .hubbard(2.0)
         .between(0.8, idx, idx, R=(1, 0, 0))
         .check())

    herm = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    off = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = {
        ZERO3: (herm + herm.conj().T) / 20.0,
        (1, 0, 0): off / 10.0,
        (-1, 0, 0): off.conj().T / 10.0,
    }

    hf = V.hartree_fock(rho, fock=fock)

    # merge onto the model: LatticeModel's constructor rejects any set of
    # hoppings for which t(-R) != t(R)^dagger, so a Fock term missing its
    # conjugate cannot survive this
    merged = {R: t.copy() for R, t in m.hoppings.items()}
    for R, term in hf.items():
        merged[R] = merged.get(R, np.zeros((d, d), dtype=complex)) + term
    m._replace(hoppings=merged)


def test_check_rejects_malformed_couplings():
    layout = one_orbital_spinful().layout
    d = layout.dim
    bad_diag = DensityDensity(layout, {ZERO3: np.eye(d)})
    with pytest.raises(ValueError, match="nonzero diagonal"):
        bad_diag.check()

    asym = np.zeros((d, d))
    asym[0, 1] = 1.0
    with pytest.raises(ValueError, match="not transposes"):
        DensityDensity(layout, {(1, 0, 0): asym, (-1, 0, 0): asym}).check()

    with pytest.raises(ValueError, match="no counterpart"):
        DensityDensity(layout, {(1, 0, 0): asym}).check()


def test_self_coupling_at_R0_is_rejected():
    layout = one_orbital_spinful().layout
    with pytest.raises(ValueError, match="coupled to itself"):
        DensityDensity(layout).between(1.0, [0], [0])


def test_hubbard_needs_spin_and_interactions_precede_nambu():
    with pytest.raises(ValueError, match="needs a spinful layout"):
        DensityDensity(chain().layout).hubbard(1.0)
    with pytest.raises(NotImplementedError, match="before Nambu doubling"):
        DensityDensity(chain().to_spinful().nambu().layout)


def test_local_operator_matches_the_hubbard_term():
    """h_int for a single-site Hubbard model is U n_up n_dn, with indices
    that line up with the model's own gf_struct."""
    pytest.importorskip("triqs")
    from triqs.operators import n

    U = 2.5
    m = square(t=1.0).to_spinful()
    bs = m.block_structure()
    op = DensityDensity(m.layout).hubbard(U).local_operator(bs)
    assert op == U * n("up", 0) * n("dn", 0)


def test_local_operator_skips_non_local_terms():
    """Finite-displacement couplings are the mean-field half of the split
    and must not leak into the impurity operator."""
    pytest.importorskip("triqs")
    from triqs.operators import Operator

    m = square(t=1.0).to_spinful()
    idx = m.layout.select()
    V = DensityDensity(m.layout).between(0.8, idx, idx, R=(1, 0, 0))
    assert V.local_operator(m.block_structure()) == Operator()


def test_local_operator_for_a_multi_flavour_shell():
    """The THF-style term: eight flavours give 28 distinct n_f n_f' pairs."""
    pytest.importorskip("triqs")

    layout = BasisLayout(
        (4,), has_spin=True,
        orbital_labels=[{"orb": o, "valley": v} for o in "AB" for v in "+-"],
    )
    from qutbzoo.blocks import BlockStructure

    bs = BlockStructure(layout, [list(range(8))], names=["ud"])
    op = DensityDensity(layout).flavor_density(1.0).local_operator(bs)
    assert len(list(op)) == 28
