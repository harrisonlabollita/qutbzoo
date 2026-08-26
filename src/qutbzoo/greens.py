"""Local Green's function, density and chemical potential -- as TRIQS objects.

``gloc`` returns a ``BlockGf`` carrying the model's inferred block structure,
so it can be handed straight to a solver without any repacking. Densities go
through TRIQS's own ``total_density``, whose high-frequency tail handling is
what makes a Matsubara sum accurate; the chemical-potential search uses
TRIQS's ``experimental.utility.root_finder``. The only numpy in here is the
inner k-loop.

Two things are handled explicitly because they are easy to get wrong.

**The chemical potential is not a scalar in Nambu.** The BdG Hamiltonian is
``[[H, D], [D^dag, -H^*]] - mu tau_z``, so mu enters with the opposite sign
in the hole sector.

**The density is not the full trace in Nambu.** In the four-component basis
the hole block contributes ``(1 - n_up) + (1 - n_dn)``, so the total trace is
identically 2 whatever the filling -- constant in ``mu``, which turns a naive
chemical-potential search into a root find on a constant. Only the particle
block carries the physical occupation. Because block indices are sorted and
every particle index precedes every hole index, the particle states are a
contiguous prefix of each block and can simply be sliced.

**The k-sum is distributed over MPI ranks.** Every k-sum in the package goes
through :func:`_shard` and :func:`_reduce_k_sum` -- here, in
:func:`density_matrices`, and in :func:`qutbzoo.energy.kinetic_energy`. Each
rank builds ``H(k)`` for its own stride of the mesh, and the partial sums are
combined with an *all*-reduce, so every rank ends up with the same numbers.
That is not a convenience: :func:`find_mu` runs its root finder on every rank,
driven by the density computed there, so ranks that disagree about ``G`` walk
to different chemical potentials and the calculation silently desynchronises.
The slice is taken *before* ``H(k)`` is built, which shares out the Bloch sum
as well as the inversion and divides the memory ``hk`` needs; for a Wannier
model, a thousand displacements times ten thousand k-points is not a small
prologue, and the array is not a small array.

Three things follow, none of them obvious.

- The reduction is mpi4py's **uppercase** ``Allreduce`` and not TRIQS's
  ``mpi.all_reduce``, which forwards to the lowercase ``allreduce``: that one
  pickles the array, reduces it with Python ``+`` and unpickles the result,
  once per block per call, inside the bisection loop of ``find_mu``. The
  serialisation can cost as much as the inversions being shared out, and it
  inherits a 2 GiB ceiling on the pickle.
- Summation order now depends on the rank count. All ranks agree *bitwise*
  (mpi4py reduces to the master and broadcasts), but a distributed run differs
  from a serial one at roundoff -- compare against tolerances, never against a
  stored reference.
- **Nothing in the k-loop may become rank dependent.** The block structure and
  the k-mesh are derived identically on every rank, so the collectives line
  up; an exception raised on one rank alone would leave the others waiting in
  the reduction, which hangs the job instead of failing it.
"""

from __future__ import annotations

import numpy as np
from triqs.experimental.utility import root_finder
from triqs.gfs import BlockGf


def kmesh(dimension: int, nk) -> np.ndarray:
    """Uniform Gamma-centred mesh of reduced momenta, shape ``(nk_total, 3)``."""
    if np.isscalar(nk):
        nk = [int(nk)] * dimension
    nk = list(nk)
    if len(nk) != dimension:
        raise ValueError(f"nk has {len(nk)} entries for a {dimension}d model")
    axes = [np.arange(n) / n for n in nk] + [np.array([0.0])] * (3 - dimension)
    grid = np.meshgrid(*axes, indexing="ij")
    return np.stack([g.ravel() for g in grid], axis=1)


def _rank_size() -> tuple[int, int]:
    """This rank's index and the number of ranks; ``(0, 1)`` outside MPI.

    ``triqs.utility.mpi`` is imported here rather than at module scope because
    it is the import that initialises MPI (``import triqs`` does not pull it
    in), and asking a lattice model for a Green's function should not do that
    as a side effect of the import.
    """
    from triqs.utility import mpi

    return mpi.rank, mpi.size


def _shard(ks: np.ndarray, rank: int, size: int) -> np.ndarray:
    """This rank's share of the k-points.

    Strided rather than contiguous -- ``mpi.slice_array`` is the TRIQS idiom
    for the latter, but every k-point costs the same here, so the two balance
    equally well and a stride needs no arithmetic. With more ranks than
    k-points the tail ranks get an empty slice; that needs no special case
    because ``hk_many`` returns shape ``(0, dim, dim)`` for it and an empty
    loop contributes zero to the sum, which is the right answer.
    """
    return ks[rank::size]


def _reduce_k_sum(buf: np.ndarray, size: int) -> np.ndarray:
    """Sum ``buf`` over ranks, in place; every rank ends with the same array.

    ``buf`` must be C-contiguous, and identically shaped on every rank. This
    is mpi4py's uppercase ``Allreduce``, which sends the array as raw memory,
    rather than TRIQS's ``mpi.all_reduce`` -- see the module docstring for why
    the pickle-based path is worth avoiding here. Importing mpi4py directly
    adds no dependency: it is the only MPI backend TRIQS has, so ``size > 1``
    already implies it is loaded.
    """
    if size == 1:
        return buf
    from mpi4py import MPI
    from triqs.utility import mpi

    mpi.world.Allreduce(MPI.IN_PLACE, buf)
    return buf


def mu_signs(layout) -> np.ndarray:
    """``+1`` on particle states, ``-1`` on holes -- the ``tau_z`` of ``mu``."""
    signs = np.ones(layout.dim)
    if layout.has_nambu:
        signs[layout.hole_slice] = -1.0
    return signs


def _particle_count(layout, block) -> int:
    """How many leading entries of ``block`` are particle states."""
    if not layout.has_nambu:
        return len(block)
    half = layout.dim // 2
    return int(np.sum(np.asarray(block) < half))


def gloc(model, mesh, sigma=None, mu: float = 0.0, nk=16, block_structure=None):
    """Local Green's function as a ``BlockGf``.

    ``G_loc(iw) = (1/Nk) sum_k [ iw + mu*tau_z - H(k) - Sigma(iw) ]^-1``,
    evaluated block by block -- the blocking is exactly the statement that
    ``H(k)`` does not couple the blocks.

    The k-sum is distributed over MPI ranks and reduced so that every rank
    returns the same ``BlockGf``; in serial nothing changes. See the module
    docstring for what that guarantees and what it costs.

    Parameters
    ----------
    mesh
        A TRIQS ``MeshImFreq``.
    sigma
        A ``BlockGf`` on the same mesh with the same structure, or None.
    """
    layout = model.layout
    bs = block_structure or model.block_structure()
    rank, size = _rank_size()
    ks = kmesh(model.dimension, nk)
    n_k = len(ks)
    hk = model.hk_many(_shard(ks, rank, size))
    iw = np.array([complex(w) for w in mesh.values()])
    signs = mu_signs(layout)
    if bs.transform is not None:
        # the blocking indexes the rotated basis, so H(k) must be rotated too
        Q = bs.transform
        hk = np.einsum("ij,kjl,lm->kim", Q.conj().T, hk, Q)
        signs = np.real(np.diag(Q.conj().T @ np.diag(signs) @ Q))

    G = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)

    if bs.transform is None:
        # the blocking *is* a blocking of H(k), so inverting block by block
        # is exact and much cheaper than a full inversion
        for name, block in zip(bs.names, bs.blocks):
            idx = np.asarray(block)
            nb = len(idx)
            h_blk = hk[:, idx][:, :, idx]                    # (nk_local, nb, nb)
            z = iw[:, None, None] * np.eye(nb) + np.diag(mu * signs[idx])
            if sigma is not None:
                z = z - sigma[name].data
            acc = np.zeros((len(iw), nb, nb), dtype=complex)
            for h in h_blk:
                acc += np.linalg.inv(z - h[None, :, :])
            _reduce_k_sum(acc, size)
            G[name].data[:] = acc / n_k
        return G

    # A cluster-momentum blocking describes the *local* Green's function, not
    # H(k): the inter-cluster hoppings mix cluster momenta, so the rotated
    # H(k) is not block diagonal. Inverting block by block here would silently
    # drop that mixing. Invert in full, k-sum, and project afterwards.
    d = layout.dim
    z = iw[:, None, None] * np.eye(d) + np.diag(mu * signs)
    if sigma is not None:
        z = z - bs.rotate_gf_data(sigma)
    acc = np.zeros((len(iw), d, d), dtype=complex)
    for h in hk:
        acc += np.linalg.inv(z - h[None, :, :])
    _reduce_k_sum(acc, size)
    acc /= n_k
    for name, block in zip(bs.names, bs.blocks):
        idx = np.asarray(block)
        G[name].data[:] = acc[:, idx][:, :, idx]
    return G


def total_density(model, G, block_structure=None) -> float:
    """Physical electron density per unit cell from a ``BlockGf``.

    Delegates to TRIQS's ``total_density`` so the high-frequency tail is
    handled properly, after slicing out the particle sector.
    """
    layout = model.layout
    bs = block_structure or model.block_structure()
    total = 0.0
    for name, block in zip(bs.names, bs.blocks):
        n_p = _particle_count(layout, block)
        if n_p == 0:
            continue
        g = G[name] if n_p == len(block) else G[name][0:n_p, 0:n_p]
        total += g.total_density().real
    if layout.nambu_is_reduced:
        # the reduced spinor is (c_up, c_dn^dag): its particle block carries
        # n_up alone, not n_up + n_dn. The basis already assumes the two spin
        # channels are equivalent, so the physical density is twice this.
        total *= 2.0
    return float(total)


def density(model, mesh, sigma=None, mu: float = 0.0, nk=16, block_structure=None) -> float:
    """Physical electron density per unit cell at chemical potential ``mu``."""
    bs = block_structure or model.block_structure()
    G = gloc(model, mesh, sigma=sigma, mu=mu, nk=nk, block_structure=bs)
    return total_density(model, G, block_structure=bs)


def find_mu(
    model,
    target_density: float,
    mesh,
    sigma=None,
    nk=16,
    mu_init: float = 0.0,
    precision: float = 1e-5,
    delta_mu: float | None = None,
    max_loops: int = 100,
    verbosity: bool = False,
    block_structure=None,
):
    """Chemical potential reproducing ``target_density``; returns ``(mu, n)``.

    Uses TRIQS's ``experimental.utility.root_finder``, which brackets the root
    and then bisects, and raises on failure. (``triqs.utility.dichotomy``
    signals failure by returning ``(None, None)`` instead, which propagates
    into the next ``gloc`` and surfaces there as a ``TypeError`` inside a
    matrix expression, nowhere near the cause.)

    ``delta_mu`` is the bracketing step, and the search walks outward in
    *linear* steps of it -- so a step much smaller than the distance from
    ``mu_init`` to the answer simply runs out of iterations. That is easy to
    hit whenever a Hartree shift moves mu by far more than a bandwidth, or
    whenever energies are not of order one (meV units, say). Left as None it
    is therefore derived from the model's own bandwidth rather than fixed at
    a number that silently assumes a scale.

    The search runs redundantly on every rank -- a scalar root find over a
    distributed density has nothing to share out -- and every rank walks the
    same path, because :func:`gloc` leaves them all holding the same ``G``.
    ``verbosity`` is honoured on the master alone, or the trace comes out
    interleaved once per rank.
    """
    from triqs.utility import mpi

    bs = block_structure or model.block_structure()

    if delta_mu is None:
        e = model.bands(kmesh(model.dimension, 4))
        delta_mu = max(0.1 * float(np.ptp(e)), 1e-8)

    def n_of(mu):
        return density(model, mesh, sigma=sigma, mu=mu, nk=nk, block_structure=bs)

    try:
        return root_finder(
            "bisection", n_of, mu_init, target_density, precision, delta_mu,
            max_loops, "mu", "density", bool(verbosity) and mpi.is_master_node(),
        )
    except RuntimeError as err:
        w_max = max(abs(complex(w).imag) for w in mesh.values())
        raise RuntimeError(
            f"no chemical potential reproduces density {target_density} within "
            f"{max_loops} steps of {delta_mu:.3g} from mu_init={mu_init:.4g}. "
            "Two causes account for almost all of these. (1) The Matsubara "
            f"mesh is too short for the model's energy scale -- the largest "
            f"frequency here is {w_max:.1f}, and a density is only trustworthy "
            "once that comfortably exceeds the spread of H - mu; a density "
            "that comes out negative, or non-monotonic in mu, is the "
            "signature. (2) mu_init is many delta_mu away from the answer, "
            "which a static mean field can easily cause between iterations"
        ) from err


def density_matrices(model, mesh, displacements, sigma=None, mu: float = 0.0,
                     nk=16, block_structure=None):
    """``{R: rho(R)}`` with ``rho(R)[a,b] = <c^dag_b(0) c_a(R)>``.

    Fourier transform of the k-resolved density matrix,

        rho(R) = (1/Nk) sum_k exp(2 pi i k.R) rho(k),

    extending TRIQS's index convention for ``density()`` -- in which
    ``rho[a,b] = <c^dag_b c_a>`` -- to finite displacement. At ``R = 0`` this
    is exactly what :func:`qutbzoo.measure.density_matrix` returns, and
    ``rho(-R) = rho(R)^dagger``.

    Note the index order: it is *not* ``<c^dag_a(0) c_b(R)>``. The two differ
    by a transpose, which at ``R = 0`` is invisible on a Hermitian matrix and
    at finite ``R`` is not -- see :meth:`DensityDensity.hartree_fock
    <qutbzoo.interaction.DensityDensity.hartree_fock>`, which pairs ``rho(R)``
    with ``V(-R)`` for exactly this reason.

    Evaluated as two ``Gf`` per displacement rather than one per k-point:
    ``density()`` is linear in G, so the k-sum can be done on the Green's
    function and the tail handled once.

    The two are a **cosine and a sine** k-sum, not one complex-phase sum, and
    that is not cosmetic. ``rho(R)`` is non-Hermitian for ``R != 0``, but
    ``density()`` fits a *hermitian* high-frequency tail -- which is correct
    for ``G(k)`` and for any real-weighted k-sum of it, and wrong for a
    complex-weighted one. Summing ``exp(2 pi i k.R) G(k)`` in one go therefore
    corrupts precisely the anti-Hermitian part, i.e. exactly the loop-current
    signal a Fock term at finite ``R`` exists to capture. Splitting into

        rho(R) = 1/2 [ C(R) + i S(R) ],   C = rho(R) + rho(R)^dag,
                                          S = -i [ rho(R) - rho(R)^dag ]

    keeps every k-sum real-weighted, and agrees with a per-k-point reference
    to 1e-15 (see tests) at a seventh of the cost.

    This is what every Fock term needs. Hartree only requires the diagonal of
    ``rho(0)``; the exchange term reaches to finite ``R``, and in a model like
    MoTe2/WSe2 that finite-R exchange *is* the loop-current order.
    """
    from triqs.gfs import Gf

    layout = model.layout
    bs = block_structure or model.block_structure()
    rank, size = _rank_size()
    ks = kmesh(model.dimension, nk)
    n_k = len(ks)
    ks_local = _shard(ks, rank, size)
    hk = model.hk_many(ks_local)
    iw = np.array([complex(w) for w in mesh.values()])
    signs = mu_signs(layout)
    if bs.transform is not None:
        Q = bs.transform
        hk = np.einsum("ij,kjl,lm->kim", Q.conj().T, hk, Q)
        signs = np.real(np.diag(Q.conj().T @ np.diag(signs) @ Q))

    d = layout.dim
    z = iw[:, None, None] * np.eye(d) + np.diag(mu * signs)
    if sigma is not None:
        z = z - bs.rotate_gf_data(sigma)

    # the weights follow the local k-points, not the full mesh
    angle = 2 * np.pi * (ks_local @ np.asarray(displacements, dtype=float).T)
    weights = np.stack([2 * np.cos(angle), 2 * np.sin(angle)])       # (2, nk_local, nR)
    acc = np.zeros((2, len(displacements), len(iw), d, d), dtype=complex)
    for i, h in enumerate(hk):
        gk = np.linalg.inv(z - h[None, :, :])
        acc += weights[:, i, :, None, None, None] * gk[None, None, :, :, :]
    _reduce_k_sum(acc, size)
    acc /= n_k

    def density_of(data):
        g = Gf(mesh=mesh, target_shape=[d, d])
        g.data[:] = data
        return np.asarray(g.density())

    out = {}
    for n, R in enumerate(displacements):
        rho = 0.5 * (density_of(acc[0, n]) + 1j * density_of(acc[1, n]))
        out[tuple(int(x) for x in R)] = bs.unrotate(rho)
    return out
