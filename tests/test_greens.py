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

from _models import haldane_like                     # noqa: E402
from qutbzoo import chain, honeycomb, square         # noqa: E402
from qutbzoo.greens import (                         # noqa: E402
    _shard,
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


def rho_from_eigenvectors(model, R, mu, nk):
    """``rho(R)[a,b] = <c^dag_b(0) c_a(R)>`` by direct eigen-decomposition.

    No Green's function, no Matsubara sum, no tail fit -- the point is that
    the reference shares nothing with the implementation but the Hamiltonian.
    """
    ks = kmesh(model.dimension, nk)
    out = np.zeros((model.layout.dim,) * 2, dtype=complex)
    for k, h in zip(ks, model.hk_many(ks)):
        e, U = np.linalg.eigh(h)
        rho_k = (U * fermi(e - mu)) @ U.conj().T      # [a,b] = sum_n U_an f U*_bn
        out += np.exp(2j * np.pi * np.dot(k, R)) * rho_k
    return out / len(ks)


def test_density_matrix_at_zero_displacement_is_the_local_one():
    m = haldane_like()
    got = m.density_matrices(mesh(2048), displacements=[(0, 0, 0)], mu=0.3, nk=6)
    assert np.allclose(got[(0, 0, 0)],
                       rho_from_eigenvectors(m, (0, 0, 0), 0.3, 6), atol=1e-7)


def test_density_matrix_at_finite_displacement():
    """The whole object, including the part that makes it non-Hermitian."""
    m, mu, nk = haldane_like(), 0.3, 6
    R = (1, 0, 0)
    got = m.density_matrices(mesh(2048), displacements=[(0, 0, 0), R], mu=mu, nk=nk)
    assert np.allclose(got[R], rho_from_eigenvectors(m, R, mu, nk), atol=1e-7)


def test_finite_displacement_density_matrix_is_genuinely_non_hermitian():
    """The regression this exists for.

    A single complex-weighted k-sum handed to ``density()`` gets its tail fit
    hermitised, which silently symmetrises rho(R) -- destroying exactly the
    anti-Hermitian part that a Fock term at finite R turns into a loop
    current. So the test has to check that part specifically: comparing only
    ``rho + rho^dag`` would pass either way.
    """
    m, mu, nk = haldane_like(), 0.3, 6
    R = (1, 0, 0)
    got = m.density_matrices(mesh(2048), displacements=[R], mu=mu, nk=nk)[R]
    ref = rho_from_eigenvectors(m, R, mu, nk)

    anti = 0.5 * (ref - ref.conj().T)
    assert np.max(np.abs(anti)) > 0.05, "the reference itself must be non-Hermitian"
    assert np.allclose(0.5 * (got - got.conj().T), anti, atol=1e-7)


def test_negative_displacement_is_the_conjugate_transpose():
    m, mu, nk = haldane_like(), 0.3, 6
    got = m.density_matrices(mesh(2048), displacements=[(1, 0, 0), (-1, 0, 0)],
                             mu=mu, nk=nk)
    assert np.allclose(got[(-1, 0, 0)], got[(1, 0, 0)].conj().T, atol=1e-9)


def test_density_matrices_sum_back_to_the_k_resolved_trace():
    """Tr rho(0) is the electron density -- ties this path to the separately
    tested density(), so a normalisation slip cannot hide in only one of them."""
    m, mu, nk = honeycomb(t=1.0).to_spinful(), 0.4, 6
    msh = mesh(2048)
    rho0 = m.density_matrices(msh, displacements=[(0, 0, 0)], mu=mu, nk=nk)[(0, 0, 0)]
    assert abs(np.trace(rho0).real - density(m, msh, mu=mu, nk=nk)) < 1e-7


# -- the k-point sharding ---------------------------------------------------
#
# The reduction itself needs a real MPI job, but the split does not: it is a
# pure function of (rank, size), and it is where the mistakes are.


@pytest.mark.parametrize("size", [1, 2, 3, 7, 40])
def test_shards_partition_the_k_mesh(size):
    ks = kmesh(2, 6)
    parts = [_shard(ks, rank, size) for rank in range(size)]
    assert sum(len(p) for p in parts) == len(ks)
    assert len({tuple(k) for p in parts for k in p}) == len(ks)   # disjoint cover


def test_an_empty_shard_carries_no_k_points_at_all():
    """``gloc`` relies on this rather than testing for it: an empty slice must
    stay empty through ``hk_many``, which pads a k-array to three components
    and would turn a shapeless one into a spurious Gamma point."""
    m = square(t=1.0)
    empty = _shard(kmesh(2, 2), 9, 10)
    assert empty.shape == (0, 3)
    assert m.hk_many(empty).shape == (0, m.layout.dim, m.layout.dim)


def test_find_mu_raises_instead_of_returning_none():
    """TRIQS's dichotomy signals failure with (None, None).

    Passing that back would put a None into the next gloc call, where it
    surfaces as a TypeError inside a matrix expression -- nowhere near the
    cause, and easy to mistake for a bug in gloc.
    """
    m = square(t=1.0).to_spinful()
    with pytest.raises(RuntimeError, match="no chemical potential"):
        find_mu(m, 1.0, mesh(32), nk=4, max_loops=2, delta_mu=1e-9)


def test_find_mu_error_names_the_mesh_cutoff():
    """The message has to point at the usual cause: too short a mesh for the
    model's energy scale."""
    m = square(t=1.0).to_spinful().add_onsite(np.diag([300.0, 300.0]))
    with pytest.raises(RuntimeError, match="largest frequency here is"):
        find_mu(m, 1.0, mesh(16), nk=4, max_loops=3)
