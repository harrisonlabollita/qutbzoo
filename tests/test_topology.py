"""Chern-number tests.

Checked against models whose invariant is known analytically: the Haldane
model is C = +/-1 with the sign set by the flux, and any time-reversal
symmetric band structure is C = 0. Integer-ness is not assumed -- how close
the result sits to an integer is itself the discretisation check.
"""

import numpy as np
import pytest

from qutbzoo import honeycomb, square
from qutbzoo.topology import berry_flux, chern_number, spin_chern_number


def haldane(t=1.0, t2=0.15, m=0.0, phase=np.pi / 2):
    """Haldane model: complex second-neighbour hopping, staggered mass.

    The A sublattice picks up ``t2 e^{i phi}`` going around the loop and B the
    conjugate, which is what breaks time reversal. Gapped and topological for
    ``|m| < 3 sqrt(3) t2 |sin phi|``.

    The three displacements must form a consistent chirality triple --
    ``a1, a2 - a1, -a2``. Using ``a2`` instead of ``-a2`` partly cancels the
    flux, which still gives a topological state at m = 0 but moves the mass
    threshold, so only a test that *locates* the transition catches it.
    """
    mdl = honeycomb(t=t)
    if m:
        mdl = mdl.add_onsite(np.diag([m, -m]).astype(complex))
    loop = np.array([[t2 * np.exp(1j * phase), 0.0],
                     [0.0, t2 * np.exp(-1j * phase)]])
    for R in [(1, 0, 0), (-1, 1, 0), (0, -1, 0)]:
        mdl = mdl.add_hopping(R, loop)
    return mdl


def test_haldane_lower_band_is_topological():
    """C = -1 for the lower band in the topological regime."""
    C = chern_number(haldane(t2=0.15, phase=np.pi / 2), bands=[0, 0], nk=24)
    assert abs(abs(C) - 1.0) < 1e-6, C


def test_haldane_flux_sign_follows_the_phase():
    """Reversing the flux reverses the Chern number -- the sign is physics,
    not a convention of the algorithm."""
    plus = chern_number(haldane(phase=+np.pi / 2), bands=[0, 0], nk=24)
    minus = chern_number(haldane(phase=-np.pi / 2), bands=[0, 0], nk=24)
    assert abs(plus + minus) < 1e-6
    assert abs(plus) > 0.5


def test_haldane_transition_sits_at_the_analytic_threshold():
    """The topological transition must occur at |m| = 3 sqrt(3) t2 |sin phi|.

    Located by bisection rather than assumed: this is the test that pins the
    chirality of the second-neighbour loop, since a wrong triple still gives a
    topological state at m = 0 but shifts this threshold.
    """
    t2, phase = 0.15, np.pi / 2
    expected = 3 * np.sqrt(3) * t2 * abs(np.sin(phase))

    def topological(m):
        return abs(chern_number(haldane(t2=t2, m=m, phase=phase),
                                bands=[0, 0], nk=24)) > 0.5

    assert topological(0.2 * expected)
    assert not topological(2.0 * expected)
    lo, hi = 0.2 * expected, 2.0 * expected
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if topological(mid) else (lo, mid)
    assert abs(0.5 * (lo + hi) - expected) / expected < 0.02, (0.5*(lo+hi), expected)


def test_both_bands_together_carry_no_charge():
    """The full band group of any lattice model has C = 0: summing all bands
    gives a trivial bundle."""
    C = chern_number(haldane(t2=0.2), bands=[0, 1], nk=20)
    assert abs(C) < 1e-6


def test_time_reversal_symmetric_model_is_trivial():
    m = honeycomb(t=1.0).add_onsite(np.diag([0.4, -0.4]).astype(complex))
    assert abs(chern_number(m, bands=[0, 0], nk=20)) < 1e-6


def test_result_is_integer_within_discretisation():
    """Coarse and fine meshes must agree; drift with nk would mean the flux is
    not being resolved."""
    m = haldane(t2=0.15)
    values = [chern_number(m, bands=[0, 0], nk=n) for n in (12, 24, 36)]
    assert max(abs(abs(v) - 1.0) for v in values) < 1e-6, values


def test_spin_chern_of_a_spinful_haldane():
    """Opposite flux for the two spins -- a Kane-Mele-like state: C_total = 0
    but the spin Chern number is 1."""
    up = haldane(phase=+np.pi / 2)
    n = up.layout.dim
    spinful = up.to_spinful()
    dn_blk = {R: t[:n, :n].conj() for R, t in up.hoppings.items()}   # reversed flux
    hop = {R: t.copy() for R, t in spinful.hoppings.items()}
    for R, t in dn_blk.items():
        hop[R][n:, n:] = t
    spinful = spinful._replace(hoppings=hop)

    C_spin, C_up, C_dn = spin_chern_number(spinful, bands=[0, 0], nk=20)
    assert abs(C_up + C_dn) < 1e-6            # time reversal: total is zero
    assert abs(abs(C_spin) - 1.0) < 1e-6


def test_entangled_band_group_is_rejected():
    """Selecting a group degenerate with a band outside it has no defined
    Chern number, so it must raise rather than return a number."""
    m = honeycomb(t=1.0)          # gapless at K
    with pytest.raises(ValueError, match="degenerate with a band outside"):
        chern_number(m, bands=[0, 0], nk=3)   # a mesh that lands on K


def test_coupled_subspace_selection_is_rejected():
    """A Chern number of a sub-block requires the block to be closed."""
    m = square(t=1.0).to_spinful().add_zeeman([0.3, 0.0, 0.0])   # spin-mixing
    with pytest.raises(ValueError, match="not decoupled"):
        chern_number(m, bands=[0, 0], nk=8, spin="up")


def test_flux_shape_and_total():
    m = haldane(t2=0.15)
    flux = berry_flux(lambda k: m.hk(k), bands=[0, 0], nk=16)
    assert flux.shape == (16, 16)
    assert abs(abs(flux.sum() / (2 * np.pi)) - 1.0) < 1e-6


# --- the static effective Hamiltonian ---------------------------------------


def _sigma(model, fill):
    """A BlockGf on ``model``'s structure, filled by ``fill(iw, size)``."""
    from triqs.gfs import BlockGf
    from triqs.mesh import MeshImFreq

    mesh = MeshImFreq(beta=40.0, statistic="Fermion", n_iw=256)
    iw = np.array([complex(w) for w in mesh.values()])
    sigma = BlockGf(mesh=mesh, gf_struct=model.gf_struct())
    for _, g in sigma:
        g.data[:] = fill(iw, g.data.shape[-1])
    return sigma


def test_a_static_self_energy_is_added_exactly():
    """No extrapolation error is allowed to creep in when there is nothing to
    extrapolate."""
    pytest.importorskip("triqs")
    from qutbzoo.topology import quasiparticle_hamiltonian

    m = honeycomb(t=1.0)
    static = np.diag([0.3, -0.7])
    h = quasiparticle_hamiltonian(m, _sigma(m, lambda iw, n: static[None]))
    k = (0.13, 0.29, 0.0)
    assert np.allclose(h.hk(k), m.hk(k) + static, atol=1e-12)


def test_a_pole_self_energy_is_extrapolated_to_its_zero_frequency_value():
    """Sigma(iw) = V^2/(iw - eps) has Re Sigma(0) = -V^2/eps exactly.

    Reading off the lowest Matsubara frequency instead leaves an O(w_0^2)
    error, so this also checks that the extrapolation is doing something: the
    two-point fit must land closer than the single-point read-off.
    """
    pytest.importorskip("triqs")
    from qutbzoo.topology import quasiparticle_hamiltonian

    V, eps = 0.8, 1.4
    exact = -V**2 / eps
    m = honeycomb(t=1.0)
    sigma = _sigma(m, lambda iw, n: (V**2 / (iw - eps))[:, None, None] * np.eye(n))

    fitted = quasiparticle_hamiltonian(m, sigma).hk((0.0, 0.0, 0.0))[0, 0]
    naive = quasiparticle_hamiltonian(m, sigma, n_fit=1).hk((0.0, 0.0, 0.0))[0, 0]
    bare = m.hk((0.0, 0.0, 0.0))[0, 0]

    assert abs((fitted - bare) - exact) < abs((naive - bare) - exact)
    assert abs((fitted - bare) - exact) < 1e-3


def test_the_imaginary_part_is_discarded():
    """A purely imaginary self-energy is scattering, not a band shift."""
    pytest.importorskip("triqs")
    from qutbzoo.topology import quasiparticle_hamiltonian

    m = honeycomb(t=1.0)
    sigma = _sigma(m, lambda iw, n: -0.5j * np.eye(n)[None])
    k = (0.21, -0.13, 0.0)
    assert np.allclose(quasiparticle_hamiltonian(m, sigma).hk(k), m.hk(k), atol=1e-12)


def test_a_static_self_energy_can_drive_the_chern_number():
    """The point of the object: a self-energy that reverses the mass term must
    reverse the invariant, exactly as the bare mass does."""
    pytest.importorskip("triqs")
    from qutbzoo.topology import quasiparticle_hamiltonian

    t2 = 0.15
    big = 2.0 * 3 * np.sqrt(3) * t2                # past the mass threshold
    m = haldane(t2=t2, m=big)
    assert abs(chern_number(m, bands=[0, 0], nk=20)) < 1e-6      # trivial as built

    cancel = np.diag([-big, big]).astype(complex)  # Sigma undoes the mass
    h = quasiparticle_hamiltonian(m, _sigma(m, lambda iw, n: cancel[None]))
    assert abs(abs(chern_number(h, bands=[0, 0], nk=20)) - 1.0) < 1e-6
