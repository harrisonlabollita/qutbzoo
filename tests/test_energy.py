"""Energy tests.

The kinetic energy is checked against a direct band sum ``sum_k sum_n
eps_n(k) f(eps_n(k) - mu)`` -- no Green's function, no Matsubara sum -- and
the potential energy against the Hartree result ``U <n_up><n_dn>``, which is
what Galitskii-Migdal must reduce to for a static Sigma.
"""

import numpy as np
import pytest

pytest.importorskip("triqs", reason="TRIQS not available")

from triqs.gfs import BlockGf                                  # noqa: E402
from triqs.mesh import MeshImFreq                              # noqa: E402

from qutbzoo import chain, honeycomb, square, triangular       # noqa: E402
from qutbzoo.energy import kinetic_energy, potential_energy, total_energy  # noqa: E402
from qutbzoo.greens import gloc, kmesh                         # noqa: E402

BETA = 12.0


def mesh(n_iw=1024):
    return MeshImFreq(beta=BETA, statistic="Fermion", n_iw=n_iw)


def band_kinetic_energy(model, mu, nk):
    """sum over occupied states of eps -- entirely independent of Matsubara."""
    ks = kmesh(model.dimension, nk)
    e = model.bands(ks)
    f = 1.0 / (1.0 + np.exp(np.clip(BETA * (e - mu), -600, 600)))
    return float(np.sum(e * f) / len(ks))


@pytest.mark.parametrize(
    "model", [chain(t=1.0), square(t=1.0, tp=-0.3), triangular(t=1.0, tp=0.6), honeycomb(t=1.0)]
)
@pytest.mark.parametrize("mu", [-0.6, 0.0, 0.5])
def test_kinetic_energy_matches_a_direct_band_sum(model, mu):
    nk = 8
    got = kinetic_energy(model, mesh(), mu=mu, nk=nk)
    want = band_kinetic_energy(model, mu, nk)
    assert abs(got - want) < 2e-4, f"{got} vs {want}"


def test_kinetic_energy_of_a_spinful_model_is_twice_the_spinless_one():
    m = square(t=1.0, tp=-0.2)
    a = kinetic_energy(m, mesh(), mu=0.3, nk=8)
    b = kinetic_energy(m.to_spinful(), mesh(), mu=0.3, nk=8)
    assert abs(b - 2 * a) < 1e-6


def test_kinetic_energy_needs_the_tail_treatment():
    """A bare truncated Matsubara sum of Tr[H G] is wrong by half the tail
    coefficient, i.e. by Tr[H(k)]/2 averaged over k. Compute that bare sum
    here and check the discrepancy is exactly that -- which is what makes
    handing the product to TRIQS's density() necessary rather than tidy.
    """
    shift = 0.8
    m = square(t=1.0).add_onsite([[shift]])
    msh, mu, nk = mesh(), 0.3, 8

    got = kinetic_energy(m, msh, mu=mu, nk=nk)
    assert abs(got - band_kinetic_energy(m, mu, nk)) < 2e-4

    ks = kmesh(m.dimension, nk)
    hk = m.hk_many(ks)
    iw = np.array([complex(w) for w in msh.values()])
    bare = 0.0
    for h in hk:
        gk = np.linalg.inv(iw[:, None, None] * np.eye(1) + mu - h[None, :, :])
        bare += np.trace(np.einsum("ij,wjk->wik", h, gk).sum(axis=0)).real
    bare = bare / (len(ks) * BETA)

    expected_offset = 0.5 * np.mean([np.trace(h).real for h in hk])
    # 5e-3, not tighter: the *bare* sum converges only as 1/n_iw, which is
    # the whole reason it is not used
    assert abs((got - bare) - expected_offset) < 5e-3
    assert abs(expected_offset) > 0.3          # the omission is not a rounding error


def test_potential_energy_reduces_to_the_hartree_result():
    """For a static Sigma_sigma = U <n_-sigma>, Galitskii-Migdal must give
    exactly U <n_up><n_dn>."""
    U = 2.0
    m = square(t=1.0).to_spinful()
    msh = mesh()
    bs = m.block_structure()

    # self-consistent Hartree: iterate Sigma_up = U n_dn a few times
    sigma = BlockGf(mesh=msh, gf_struct=bs.gf_struct)
    sigma.zero()
    for _ in range(12):
        G = gloc(m, msh, sigma=sigma, mu=0.4, nk=8, block_structure=bs)
        n_up = G["up"].density()[0, 0].real
        n_dn = G["dn"].density()[0, 0].real
        sigma["up"].data[:] = U * n_dn
        sigma["dn"].data[:] = U * n_up

    G = gloc(m, msh, sigma=sigma, mu=0.4, nk=8, block_structure=bs)
    n_up = G["up"].density()[0, 0].real
    n_dn = G["dn"].density()[0, 0].real
    got = potential_energy(m, G, sigma, block_structure=bs)
    assert abs(got - U * n_up * n_dn) < 1e-4, f"{got} vs {U * n_up * n_dn}"


def test_potential_energy_vanishes_without_interaction():
    m = square(t=1.0).to_spinful()
    msh = mesh(256)
    bs = m.block_structure()
    sigma = BlockGf(mesh=msh, gf_struct=bs.gf_struct)
    sigma.zero()
    G = gloc(m, msh, sigma=sigma, mu=0.0, nk=6, block_structure=bs)
    assert abs(potential_energy(m, G, sigma, block_structure=bs)) < 1e-10


def test_total_energy_is_the_sum_of_its_parts():
    m = square(t=1.0).to_spinful()
    msh = mesh(512)
    bs = m.block_structure()
    sigma = BlockGf(mesh=msh, gf_struct=bs.gf_struct)
    sigma.zero()
    for _, g in sigma:
        g.data[:] = 0.6
    e_tot, e_kin, e_pot = total_energy(m, msh, sigma, mu=0.2, nk=6, block_structure=bs)
    assert abs(e_tot - (e_kin + e_pot)) < 1e-12
    assert abs(e_kin - kinetic_energy(m, msh, sigma=sigma, mu=0.2, nk=6)) < 1e-12


def test_energies_are_rejected_in_nambu():
    """A BdG basis would double-count; say so rather than return a plausible
    wrong number."""
    m = square(t=1.0).to_spinful().nambu(singlet={(0, 0, 0): 0.1})
    with pytest.raises(NotImplementedError, match="double-count"):
        kinetic_energy(m, mesh(64), nk=4)
