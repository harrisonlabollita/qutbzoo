"""Green's-function tests.

Everything is checked against a quantity computed a different way: the atomic
limit against its closed form, the lattice density against a direct
Fermi-function sum over eigenvalues (no Green's function involved at all),
and the Nambu chemical potential against the degeneracy that makes a naive
search a root find on a constant.
"""

import numpy as np
import pytest

pytest.importorskip("triqs", reason="TRIQS not available")

from triqs.gfs import BlockGf                        # noqa: E402
from triqs.mesh import MeshImFreq                    # noqa: E402

from qutbzoo import chain, honeycomb, square         # noqa: E402
from qutbzoo.greens import (                         # noqa: E402
    density,
    find_mu,
    gloc,
    kmesh,
    mu_signs,
    total_density,
)

BETA = 12.0


def mesh(n_iw=512):
    return MeshImFreq(beta=BETA, statistic="Fermion", n_iw=n_iw)


def fermi(e):
    return 1.0 / (1.0 + np.exp(np.clip(BETA * e, -600, 600)))


def density_from_eigenvalues(model, mu, nk):
    """Direct Fermi-factor sum: no Green's function, no Matsubara sum."""
    ks = kmesh(model.dimension, nk)
    return float(np.sum(fermi(model.bands(ks) - mu)) / len(ks))


def test_gloc_returns_a_blockgf_with_the_models_structure():
    m = honeycomb(t=1.0).to_spinful()
    G = gloc(m, mesh(64), nk=4)
    assert isinstance(G, BlockGf)
    assert G.gf_struct == m.gf_struct() == [("up", 2), ("dn", 2)]
    assert G["up"].data.shape == (128, 2, 2)          # n_iw counts one sign


def test_atomic_limit_matches_the_closed_form():
    """A dispersionless level: G(iw) = 1/(iw + mu - eps), exactly."""
    eps, mu = 0.4, 0.15
    m = chain(t=0.0).add_onsite([[eps]])
    msh = mesh(64)
    G = gloc(m, msh, mu=mu, nk=4)
    iw = np.array([complex(w) for w in msh.values()])
    assert np.allclose(G["block0"].data[:, 0, 0], 1.0 / (iw + mu - eps), atol=1e-12)


@pytest.mark.parametrize("model", [chain(t=1.0), square(t=1.0, tp=-0.3), honeycomb(t=1.0)])
@pytest.mark.parametrize("mu", [-0.8, 0.0, 0.7])
def test_density_matches_a_direct_fermi_sum(model, mu):
    nk = 8
    got = density(model, mesh(1024), mu=mu, nk=nk)
    want = density_from_eigenvalues(model, mu, nk)
    assert abs(got - want) < 1e-4, f"{got} vs {want}"


def test_spinful_density_is_twice_the_spinless_one():
    m = square(t=1.0)
    assert abs(density(m.to_spinful(), mesh(1024), mu=0.3, nk=8)
               - 2 * density(m, mesh(1024), mu=0.3, nk=8)) < 1e-6


def test_mu_signs_are_tau_z_in_nambu_and_unit_otherwise():
    plain = square(t=1.0).to_spinful()
    assert np.allclose(mu_signs(plain.layout), 1.0)
    nb = plain.nambu()
    signs = mu_signs(nb.layout)
    assert np.allclose(signs[nb.layout.particle_slice], 1.0)
    assert np.allclose(signs[nb.layout.hole_slice], -1.0)


def test_nambu_trace_is_degenerate_but_the_particle_block_is_not():
    """The failure mode this module exists to avoid: the full Nambu trace
    does not move with mu, while the physical density does."""
    m = square(t=1.0).to_spinful().nambu(singlet={(0, 0, 0): 0.2})
    msh = mesh(1024)
    full, physical = [], []
    for mu in (-0.8, -0.3, 0.0, 0.3, 0.8):
        G = gloc(m, msh, mu=mu, nk=8)
        full.append(G["ud"].total_density().real)
        physical.append(total_density(m, G))
    assert np.ptp(full) < 1e-3                    # flat in mu
    assert np.allclose(full, 2.0, atol=1e-3)      # and pinned at 2
    assert np.ptp(physical) > 0.5                 # genuinely responsive
    assert np.all(np.diff(physical) > 0)          # and monotonic


def test_nambu_density_is_particle_hole_symmetric():
    m = square(t=1.0).to_spinful().nambu(singlet={(0, 0, 0): 0.15})
    msh = mesh(1024)
    assert abs(density(m, msh, mu=0.0, nk=8) - 1.0) < 5e-3
    for mu in (0.3, 0.6):
        up = density(m, msh, mu=mu, nk=8)
        dn = density(m, msh, mu=-mu, nk=8)
        assert abs(up + dn - 2.0) < 5e-3


def test_pairing_free_nambu_density_matches_the_normal_model():
    """Nambu doubling must not change the physics: with no pairing, the
    particle-block density has to reproduce the plain spinful model."""
    base = square(t=1.0).to_spinful()
    nb = base.nambu()
    msh = mesh(1024)
    for mu in (-0.4, 0.0, 0.5):
        assert abs(density(nb, msh, mu=mu, nk=8) - density(base, msh, mu=mu, nk=8)) < 5e-3


@pytest.mark.parametrize("target", [0.4, 1.0, 1.6])
def test_find_mu_recovers_the_requested_density(target):
    m = square(t=1.0).to_spinful()
    msh = mesh(1024)
    mu, n = find_mu(m, target, msh, nk=8, precision=1e-5)
    assert abs(n - target) < 1e-4
    assert abs(density(m, msh, mu=mu, nk=8) - target) < 1e-4


def test_find_mu_works_in_nambu_where_the_full_trace_would_not():
    m = square(t=1.0).to_spinful().nambu(singlet={(0, 0, 0): 0.15})
    msh = mesh(1024)
    mu, n = find_mu(m, 1.3, msh, nk=8, precision=1e-5)
    assert abs(n - 1.3) < 1e-4


def test_a_constant_self_energy_shifts_like_a_potential():
    """Sigma = c must act exactly like moving mu by -c."""
    m = square(t=1.0).to_spinful()
    msh, c = mesh(256), 0.35
    sigma = BlockGf(mesh=msh, gf_struct=m.gf_struct())
    for _, g in sigma:
        g.data[:] = c * np.eye(g.data.shape[-1])
    with_sigma = gloc(m, msh, sigma=sigma, mu=0.5, nk=6)
    shifted = gloc(m, msh, mu=0.5 - c, nk=6)
    for name, g in with_sigma:
        assert np.allclose(g.data, shifted[name].data, atol=1e-12)


def test_kmesh_shape_and_coverage():
    ks = kmesh(2, 4)
    assert ks.shape == (16, 3)
    assert np.allclose(ks[:, 2], 0.0)
    assert np.allclose(np.sort(np.unique(ks[:, 0])), [0.0, 0.25, 0.5, 0.75])
    with pytest.raises(ValueError, match="entries for a"):
        kmesh(2, [4, 4, 4])
