"""Total energy: the Galitskii-Migdal functional.

    E = E_kin + E_pot
    E_kin = (1/Nk) sum_k (1/beta) sum_n Tr[ H(k) G(k, iw_n) ]
    E_pot = (1/2)  (1/beta) sum_n Tr[ Sigma(iw_n) G_loc(iw_n) ]

Neither Matsubara sum converges absolutely -- ``Tr[H G]`` decays as
``Tr[H]/(i w)`` -- so both are evaluated by handing the *product* to TRIQS as
a ``Gf`` and calling ``density()``, which is exactly ``(1/beta) sum_n g(iw_n)
e^{i w 0+}`` with the high-frequency tail handled. That works even though the
leading tail coefficient here is ``H`` or ``Sigma_inf`` rather than the
identity; a bare truncated sum is wrong by half the tail coefficient.

Taking the trace of the resulting matrix, rather than contracting ``H`` with a
density matrix by hand, also sidesteps any convention question about whether
``density()`` returns ``<c^dag_i c_j>`` or its transpose.

Nambu is not supported. A BdG Hamiltonian is written as
``(1/2) Psi^dag H_BdG Psi + const``, so the energy picks up factors of one
half and a constant from the anticommutation used to get there; applying the
formulas above to the doubled basis would double-count. That derivation is
separate work, and guessing it would give a plausible wrong number.
"""

from __future__ import annotations

import numpy as np
from triqs.gfs import Gf

from .greens import _rank_size, _reduce_k_sum, _shard, kmesh, mu_signs


def _reject_nambu(layout):
    if layout.has_nambu:
        raise NotImplementedError(
            "the Galitskii-Migdal expressions here are for a normal basis; a "
            "BdG Hamiltonian is (1/2) Psi^dag H Psi + const, so applying them "
            "to the Nambu-doubled basis would double-count -- see the module "
            "docstring"
        )


def _block_gf(mesh, data):
    g = Gf(mesh=mesh, target_shape=list(data.shape[1:]))
    g.data[:] = data
    return g


def kinetic_energy(model, mesh, sigma=None, mu: float = 0.0, nk=16, block_structure=None):
    """``(1/Nk) sum_k (1/beta) sum_n Tr[H(k) G(k, iw_n)]`` per unit cell.

    ``H(k)`` is the bare dispersion, so this is the kinetic (one-body) part
    of the energy including any static one-body terms carried in the model.

    The k-sum is distributed exactly as :func:`qutbzoo.greens.gloc`'s is, and
    the reduction happens on ``Tr[H G]`` before ``density()`` rather than on
    the number afterwards: the Matsubara sum is linear, so either order gives
    the same answer, but reducing first leaves the high-frequency tail fitted
    on the whole k-sum rather than on one rank's share of it.
    """
    layout = model.layout
    _reject_nambu(layout)
    bs = block_structure or model.block_structure()
    rank, size = _rank_size()
    ks = kmesh(model.dimension, nk)
    n_k = len(ks)
    hk = model.hk_many(_shard(ks, rank, size))
    iw = np.array([complex(w) for w in mesh.values()])
    signs = mu_signs(layout)

    total = 0.0
    for name, block in zip(bs.names, bs.blocks):
        idx = np.asarray(block)
        nb = len(idx)
        h_blk = hk[:, idx][:, :, idx]
        z = iw[:, None, None] * np.eye(nb) + np.diag(mu * signs[idx])
        if sigma is not None:
            z = z - sigma[name].data
        acc = np.zeros((len(iw), nb, nb), dtype=complex)
        for h in h_blk:
            gk = np.linalg.inv(z - h[None, :, :])
            acc += np.einsum("ij,wjk->wik", h, gk)
        _reduce_k_sum(acc, size)
        total += np.trace(_block_gf(mesh, acc / n_k).density()).real
    return float(total)


def potential_energy(model, G, sigma, block_structure=None):
    """``(1/2) (1/beta) sum_n Tr[Sigma(iw_n) G_loc(iw_n)]`` per unit cell."""
    layout = model.layout
    _reject_nambu(layout)
    bs = block_structure or model.block_structure()
    mesh = G.mesh

    total = 0.0
    for name, _ in zip(bs.names, bs.blocks):
        product = np.einsum("wij,wjk->wik", sigma[name].data, G[name].data)
        total += np.trace(_block_gf(mesh, product).density()).real
    return float(0.5 * total)


def total_energy(model, mesh, sigma, mu: float = 0.0, nk=16, block_structure=None, G=None):
    """``E_kin + E_pot`` per unit cell. Returns ``(E_total, E_kin, E_pot)``."""
    from .greens import gloc

    bs = block_structure or model.block_structure()
    if G is None:
        G = gloc(model, mesh, sigma=sigma, mu=mu, nk=nk, block_structure=bs)
    e_kin = kinetic_energy(model, mesh, sigma=sigma, mu=mu, nk=nk, block_structure=bs)
    e_pot = potential_energy(model, G, sigma, block_structure=bs)
    return e_kin + e_pot, e_kin, e_pot
