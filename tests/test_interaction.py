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

    # rho follows TRIQS's index order, rho[a, b] = <c^dag_b c_a>, so this
    # plants <c^dag_dn c_up> = m_xy. The Fock decoupling of U n_up n_dn gives
    # -U <c^dag_dn c_up> as the coefficient of c^dag_up c_dn, i.e. -U m_xy --
    # not its conjugate, which is the [1, 0] entry.
    m_xy = 0.2 + 0.1j
    canted = {ZERO3: np.array([[0.5, m_xy], [np.conj(m_xy), 0.5]])}
    hf = V.hartree_fock(canted)
    assert np.isclose(hf[ZERO3][0, 1], -U * m_xy)
    assert np.isclose(hf[ZERO3][1, 0], -U * np.conj(m_xy))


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


# --- the finite-displacement Fock term -------------------------------------
#
# These pin the index convention that decides whether a loop current survives
# the mean-field decoupling at all. The reference is the closed form published
# for AB-stacked MoTe2/WSe2 (arXiv:2604.11739 Eq. 6), which fixes the
# convention independently of anything in this package.

GAMMA = [(0, 1, 0), (-1, -1, 0), (1, 0, 0)]      # a C3-related triple


def loop_current_density_matrix(chi, phi, n_f):
    """A C3-symmetric bond order with a spin-dependent phase.

    ``<f^dag_l c_l'> = chi exp(i s_sigma phi)`` on every bond pointing along
    ``+gamma_n``, which is the spin-loop-current ansatz. rho follows TRIQS's
    index order, but these entries are diagonal in the orbital index, where
    that order makes no difference.
    """
    rho = {(0, 0, 0): np.diag([n_f / 2, n_f / 2]).astype(complex)}
    for R in GAMMA:
        rho[R] = np.diag([chi * np.exp(1j * phi), chi * np.exp(-1j * phi)])
    return rho


def test_fock_term_reproduces_the_published_loop_current_dispersion():
    """H(k) must come out as 6 U nu_f - 2 U chi sum_n cos(k.gamma_n + s phi).

    The sign of ``phi`` is the content here: it is what makes the two spins
    see opposite dispersions, and getting it backwards (which conjugating rho
    does) still leaves a perfectly Hermitian, C3-symmetric answer.
    """
    from qutbzoo import triangular

    U, chi, phi, n_f = 1.7, 0.31, 0.4, 0.9
    base = triangular(t=0.0).to_spinful()
    idx = base.layout.select()

    V = DensityDensity(base.layout)
    for R in GAMMA:
        V = V.between(U, idx, idx, R=R)
    hf = V.check().hartree_fock(loop_current_density_matrix(chi, phi, n_f))
    m = base.add_hoppings(hf)

    for k in [(0.0, 0.0, 0.0), (0.21, -0.37, 0.0), (1 / 3, 1 / 3, 0.0)]:
        h = m.hk(k)
        assert abs(h[0, 1]) < 1e-12 and abs(h[1, 0]) < 1e-12   # spin stays good
        for spin, s in ((0, +1), (1, -1)):
            expected = 6 * U * n_f - 2 * U * chi * sum(
                np.cos(2 * np.pi * np.dot(k, R) + s * phi) for R in GAMMA
            )
            assert np.isclose(h[spin, spin], expected, atol=1e-12), (k, spin)


def test_the_two_spins_see_opposite_loop_currents():
    """A non-zero phi must split the spins; phi = 0 must not.

    Without this, a convention that dropped the phase entirely would still
    pass the closed-form test at phi = 0 and look plausible elsewhere.
    """
    from qutbzoo import triangular

    base = triangular(t=0.0).to_spinful()
    idx = base.layout.select()
    V = DensityDensity(base.layout)
    for R in GAMMA:
        V = V.between(1.0, idx, idx, R=R)

    k = (0.17, 0.29, 0.0)
    split = {}
    for phi in (0.0, 0.5):
        h = base.add_hoppings(
            V.hartree_fock(loop_current_density_matrix(0.3, phi, 0.8))
        ).hk(k)
        split[phi] = h[0, 0].real - h[1, 1].real
    assert abs(split[0.0]) < 1e-12
    assert abs(split[0.5]) > 0.1


def test_fock_term_of_an_asymmetric_coupling_lands_on_the_right_element():
    """An f-c coupling at +R produces a hopping in the *c-f* element at +R.

    V(R) is not symmetric here, so this separates V(R) from V(-R) = V(R)^T --
    a distinction an f-f term is blind to. Pairing rho(R) with V(R) instead
    makes the whole term vanish.
    """
    from qutbzoo import honeycomb

    U, z, R = 2.0, 0.4 - 0.25j, (1, 0, 0)
    base = honeycomb(t=0.0)                       # two sites, no hoppings
    V = DensityDensity(base.layout).between(U, [0], [1], R=R).check()

    rho = {(0, 0, 0): np.zeros((2, 2), complex),
           R: np.array([[0.0, 0.0], [z, 0.0]])}   # <c^dag_0(0) c_1(R)> = z
    hf = V.hartree_fock(rho)

    assert np.isclose(hf[R][1, 0], -U * z)
    assert abs(hf[R][0, 1]) < 1e-12
    assert np.isclose(hf[tuple(-n for n in R)][0, 1], -U * np.conj(z))


def test_hartree_fock_output_is_hermitian_as_a_hopping_dict():
    """It lists both +R and -R already, so it is added with add_hoppings.

    Feeding it to add_hopping instead would conjugate each entry back in and
    double the mean field; the model constructor would not complain, since the
    doubled dict is still Hermitian.
    """
    from qutbzoo import triangular

    base = triangular(t=0.0).to_spinful()
    idx = base.layout.select()
    V = DensityDensity(base.layout)
    for R in GAMMA:
        V = V.between(1.3, idx, idx, R=R)
    hf = V.hartree_fock(loop_current_density_matrix(0.3, 0.7, 0.8))

    for R, matrix in hf.items():
        partner = hf[tuple(-n for n in R)]
        assert np.allclose(partner, matrix.conj().T, atol=1e-12), R


def test_a_missing_density_matrix_is_an_error_not_a_silent_hartree():
    """Degrading to Hartree-only is the failure mode that produces a plausible
    but topologically trivial answer, so it must not happen quietly."""
    from qutbzoo import triangular

    base = triangular(t=0.0).to_spinful()
    idx = base.layout.select()
    V = DensityDensity(base.layout).between(1.0, idx, idx, R=(1, 0, 0))
    with pytest.raises(KeyError, match="no density matrix at"):
        V.hartree_fock({(0, 0, 0): np.eye(2, dtype=complex)})

    # ... but supplying only one of the +/-R pair is fine: the partner is
    # rho(R)^dagger exactly, not an approximation
    rho = {(0, 0, 0): np.eye(2, dtype=complex),
           (1, 0, 0): np.diag([0.2 + 0.1j, 0.2 - 0.1j])}
    hf = V.hartree_fock(rho)
    assert np.allclose(hf[(-1, 0, 0)], hf[(1, 0, 0)].conj().T, atol=1e-12)


# --- Exchange ---------------------------------------------------------------


def _n(layout, i):
    """The projector |i><i|, i.e. the number operator as a matrix."""
    M = np.zeros((layout.dim, layout.dim), dtype=complex)
    M[i, i] = 1.0
    return M


def _random_rho(layout, R_list, seed=3):
    """A physically-shaped set of density matrices: rho(0) Hermitian, rho(R)
    free, rho(-R) its conjugate transpose."""
    from qutbzoo.interaction import Exchange           # noqa: F401  (import check)

    rng = np.random.default_rng(seed)
    d = layout.dim
    herm = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = {ZERO3: (herm + herm.conj().T) / 8.0}
    for R in R_list:
        M = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / 8.0
        rho[R] = M
        rho[tuple(-n for n in R)] = M.conj().T
    return rho


@pytest.mark.parametrize("R", [ZERO3, (1, 0, 0)])
@pytest.mark.parametrize("fock", [True, False])
def test_exchange_of_two_projectors_reduces_to_density_density(R, fock):
    """The anchor.

    An Exchange whose two operators are number operators *is* a
    density-density coupling, so it must reproduce DensityDensity term for
    term -- and that module is checked against a published closed form. This
    ties the general contraction to a verified special case, and it exercises
    all four contributions at once when R != 0.
    """
    from qutbzoo.interaction import Exchange

    V = 1.7
    m = square(t=1.0).to_spinful()
    layout = m.layout
    a, c = 0, 1                                        # two distinct states

    dd = DensityDensity(layout).between(V, [a], [c], R=R).check()
    ex = Exchange(layout).between_operators(
        V, _n(layout, a), _n(layout, c), R=R).check()

    rho = _random_rho(layout, [R] if R != ZERO3 else [])
    got = ex.hartree_fock(rho, fock=fock)
    want = dd.hartree_fock(rho, fock=fock)

    assert set(got) >= {k for k, v in want.items() if np.any(np.abs(v) > 1e-12)}
    for key in set(got) | set(want):
        g = got.get(key, np.zeros((layout.dim,) * 2))
        w = want.get(key, np.zeros((layout.dim,) * 2))
        assert np.allclose(g, w, atol=1e-12), (key, np.max(np.abs(g - w)))


def test_exchange_mean_field_is_hermitian_as_a_hopping_dict():
    from qutbzoo.interaction import Exchange

    m = honeycomb(t=1.0).to_spinful()
    ex = Exchange(m.layout).spin_exchange(
        0.9, {"sublattice": "A"}, {"sublattice": "B"}, R=(1, 0, 0)).check()
    hf = ex.hartree_fock(_random_rho(m.layout, [(1, 0, 0)]))
    for R, matrix in hf.items():
        assert np.allclose(hf[tuple(-n for n in R)], matrix.conj().T, atol=1e-12), R
    # and it must compose onto a model, whose constructor re-checks all of this
    m.add_hoppings(hf)


def test_spin_exchange_reproduces_the_textbook_decoupling():
    """J S_f.S_c -> J sum_mu [ <S^mu_f> S^mu_c + <S^mu_c> S^mu_f ].

    Checked against operators built by measure.operator rather than by this
    module, and with fock=False so the direct term stands alone.
    """
    from qutbzoo.interaction import Exchange
    from qutbzoo.measure import operator

    J = 1.3
    m = honeycomb(t=1.0).to_spinful()
    layout = m.layout
    f, c = {"sublattice": "A"}, {"sublattice": "B"}

    ex = Exchange(layout).spin_exchange(J, f, c).check()
    rho = _random_rho(layout, [])
    got = ex.hartree_fock(rho, fock=False)[ZERO3]

    want = np.zeros((layout.dim,) * 2, dtype=complex)
    for name in ("sx", "sy", "sz"):
        Sf = 0.5 * operator(layout, name, **f)
        Sc = 0.5 * operator(layout, name, **c)
        want += J * (np.trace(Sf @ rho[ZERO3]) * Sc + np.trace(Sc @ rho[ZERO3]) * Sf)
    assert np.allclose(got, want, atol=1e-12), np.max(np.abs(got - want))


def test_spin_exchange_is_a_scalar_under_global_spin_rotation():
    """S_f . S_c is rotationally invariant, so rotating the density matrix and
    rotating the mean field back must return the same matrix.

    This is what catches a swapped or dropped Pauli component: a wrong
    component still gives a Hermitian, plausible mean field, but not a
    rotationally invariant one.
    """
    from qutbzoo.interaction import Exchange

    m = honeycomb(t=1.0).to_spinful()
    layout = m.layout
    ex = Exchange(layout).spin_exchange(
        1.1, {"sublattice": "A"}, {"sublattice": "B"}).check()
    rho = _random_rho(layout, [])

    theta = 0.7
    n_so = layout.n_site_orbitals
    spin_rot = np.array([[np.cos(theta / 2), -np.sin(theta / 2)],
                         [np.sin(theta / 2), np.cos(theta / 2)]], dtype=complex)
    U = np.kron(spin_rot, np.eye(n_so))                # spin is the slower index

    plain = ex.hartree_fock(rho)[ZERO3]
    rotated = ex.hartree_fock({ZERO3: U @ rho[ZERO3] @ U.conj().T})[ZERO3]
    assert np.allclose(rotated, U @ plain @ U.conj().T, atol=1e-12)


def test_spin_exchange_actually_couples_the_two_groups():
    """A polarised c group must magnetise f. Without this the tests above
    would all pass on a mean field that is identically zero."""
    from qutbzoo.interaction import Exchange

    J = 2.0
    m = honeycomb(t=1.0).to_spinful()
    layout = m.layout
    ex = Exchange(layout).spin_exchange(J, {"sublattice": "A"},
                                        {"sublattice": "B"}).check()
    # B polarised along +z, A unpolarised
    occ = np.zeros(layout.dim)
    occ[layout.select(sublattice="A")] = 0.5
    occ[layout.select(sublattice="B", spin="up")] = 1.0
    mf = ex.hartree_fock({ZERO3: np.diag(occ).astype(complex)}, fock=False)[ZERO3]

    a_up = layout.select(sublattice="A", spin="up")[0]
    a_dn = layout.select(sublattice="A", spin="dn")[0]
    splitting = (mf[a_up, a_up] - mf[a_dn, a_dn]).real
    # <S^z_B> = 1/2, so the field on A is J <S^z_B> S^z_A: a splitting of J/2
    assert np.isclose(splitting, J * 0.5), splitting


def test_overlapping_operators_at_R0_are_rejected():
    """Reordering the two bilinears then leaves a one-body contact term, so
    the decoupling below would be silently wrong."""
    from qutbzoo.interaction import Exchange

    m = square(t=1.0).to_spinful()
    layout = m.layout
    with pytest.raises(ValueError, match="share states"):
        Exchange(layout).between_operators(
            1.0, _n(layout, 0), _n(layout, 0)).check()
    # the same operators at finite displacement are fine: different cells
    Exchange(layout).between_operators(
        1.0, _n(layout, 0), _n(layout, 0), R=(1, 0, 0)).check()


def test_exchange_needs_a_pre_nambu_layout_and_a_local_rho():
    from qutbzoo.interaction import Exchange

    with pytest.raises(NotImplementedError, match="before Nambu doubling"):
        Exchange(chain().to_spinful().nambu().layout)

    m = square(t=1.0).to_spinful()
    ex = Exchange(m.layout).between_operators(
        1.0, _n(m.layout, 0), _n(m.layout, 1))
    # rho(0) enters every term through the direct contraction, so its absence
    # is an error rather than a zero
    with pytest.raises(KeyError, match="local density matrix"):
        ex.hartree_fock({})
