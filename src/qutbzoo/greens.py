"""Local Green's function, density and chemical potential -- as TRIQS objects.

``gloc`` returns a ``BlockGf`` carrying the model's inferred block structure,
so it can be handed straight to a solver without any repacking. Densities go
through TRIQS's own ``total_density``, whose high-frequency tail handling is
what makes a Matsubara sum accurate; the chemical-potential search uses
TRIQS's ``dichotomy``. The only numpy in here is the inner k-loop.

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
"""

from __future__ import annotations

import numpy as np
from triqs.gfs import BlockGf
from triqs.utility.dichotomy import dichotomy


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

    Parameters
    ----------
    mesh
        A TRIQS ``MeshImFreq``.
    sigma
        A ``BlockGf`` on the same mesh with the same structure, or None.
    """
    layout = model.layout
    bs = block_structure or model.block_structure()
    ks = kmesh(model.dimension, nk)
    hk = model.hk_many(ks)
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
            h_blk = hk[:, idx][:, :, idx]                    # (nk, nb, nb)
            z = iw[:, None, None] * np.eye(nb) + np.diag(mu * signs[idx])
            if sigma is not None:
                z = z - sigma[name].data
            acc = np.zeros((len(iw), nb, nb), dtype=complex)
            for h in h_blk:
                acc += np.linalg.inv(z - h[None, :, :])
            G[name].data[:] = acc / len(ks)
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
    acc /= len(ks)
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
    delta_mu: float = 0.5,
    max_loops: int = 100,
    verbosity: int = 0,
    block_structure=None,
):
    """Chemical potential reproducing ``target_density``, via TRIQS dichotomy.

    Returns ``(mu, density)``.
    """
    bs = block_structure or model.block_structure()

    def n_of(mu):
        return density(model, mesh, sigma=sigma, mu=mu, nk=nk, block_structure=bs)

    return dichotomy(
        function=n_of,
        x_init=mu_init,
        y_value=target_density,
        precision_on_y=precision,
        delta_x=delta_mu,
        max_loops=max_loops,
        x_name="mu",
        y_name="density",
        verbosity=verbosity,
    )
