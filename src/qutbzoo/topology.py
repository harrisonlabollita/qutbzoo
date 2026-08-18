"""Chern numbers of a one-body Hamiltonian.

Computed by the Fukui-Hatsugai-Suzuki lattice construction: link variables

    U_mu(k) = det[ <u(k) | u(k + mu)> ]

over the chosen band group, and a plaquette flux

    F(k) = Im log[ U_1(k) U_2(k+1) U_1(k+2)^-1 U_2(k)^-1 ]

summed over the zone. Two properties make this the right choice: it is
manifestly gauge invariant, so no smooth gauge has to be found; and taking the
determinant over the whole band *group* makes it non-Abelian, so degeneracies
inside the group are handled while a degeneracy with a band outside it is not
(and cannot be -- the Chern number of an entangled group is not defined).

A correlated calculation reaches this through the *effective* Hamiltonian,
``H_0 + Sigma_HF + Re Sigma(0)``, which is an ordinary Hermitian matrix. That
is far cheaper than a Berry curvature built from the interacting Green's
function and needs no analytic continuation -- but it is a quasiparticle
statement, valid when the self-energy is well described by its static part.
"""

from __future__ import annotations

import numpy as np

_TOL = 1e-9


def _restricted_hk(model, indices):
    """``H(k)`` restricted to ``indices``, checking nothing is discarded."""
    idx = np.asarray(indices)

    def hk(k):
        full = model.hk(k)
        sub = full[np.ix_(idx, idx)]
        if len(idx) < full.shape[0]:
            mask = np.ones(full.shape[0], dtype=bool)
            mask[idx] = False
            leak = np.max(np.abs(full[np.ix_(idx, mask)]))
            if leak > 1e-8:
                raise ValueError(
                    "the selected states are not decoupled from the rest of the "
                    f"Hamiltonian (largest coupling {leak:.2e}); a Chern number "
                    "of a subspace requires that subspace to be closed"
                )
        return sub

    return hk


def berry_flux(hk, bands, nk=32, dimension=2):
    """Plaquette Berry flux over the zone, shape ``(nk, nk)``.

    ``bands`` is ``[first, last]`` inclusive, or an explicit list of band
    indices; they are taken as one group.
    """
    if dimension != 2:
        raise ValueError("a Chern number needs a 2d model")
    if len(bands) == 2 and bands[1] >= bands[0]:
        occ = list(range(bands[0], bands[1] + 1))
    else:
        occ = list(bands)

    grid = np.arange(nk) / nk
    vecs = np.empty((nk, nk), dtype=object)
    for i, k1 in enumerate(grid):
        for j, k2 in enumerate(grid):
            w, v = np.linalg.eigh(hk([k1, k2, 0.0]))
            gap_below = w[occ[0]] - w[occ[0] - 1] if occ[0] > 0 else np.inf
            gap_above = w[occ[-1] + 1] - w[occ[-1]] if occ[-1] + 1 < len(w) else np.inf
            if min(gap_below, gap_above) < _TOL:
                raise ValueError(
                    f"band group {occ} is degenerate with a band outside it at "
                    f"k=({k1:.3f},{k2:.3f}); its Chern number is undefined"
                )
            vecs[i, j] = v[:, occ]

    def link(a, b):
        m = a.conj().T @ b
        d = np.linalg.det(m)
        return d / abs(d) if abs(d) > _TOL else np.nan

    flux = np.zeros((nk, nk))
    for i in range(nk):
        for j in range(nk):
            ip, jp = (i + 1) % nk, (j + 1) % nk
            u1 = link(vecs[i, j], vecs[ip, j])
            u2 = link(vecs[ip, j], vecs[ip, jp])
            u3 = link(vecs[ip, jp], vecs[i, jp])
            u4 = link(vecs[i, jp], vecs[i, j])
            flux[i, j] = np.angle(u1 * u2 * u3 * u4)
    return flux


def chern_number(model, bands, nk=32, **where):
    """Chern number of a band group, optionally within a labelled subspace.

    ``where`` selects a sub-block by orbital label / spin / Nambu sector, so a
    *spin* Chern number is ``chern_number(m, bands, spin="up")`` minus the same
    for ``spin="dn"``, over two. The selected subspace must be decoupled from
    the rest; if it is not, that is raised rather than silently projected.

    Returns a float, which should be an integer to within the discretisation
    error -- how close it is to one is the convergence check on ``nk``.
    """
    indices = model.layout.select(**where) if where else list(range(model.layout.dim))
    hk = _restricted_hk(model, indices)
    flux = berry_flux(hk, bands, nk=nk, dimension=model.dimension)
    return float(flux.sum() / (2 * np.pi))


def quasiparticle_hamiltonian(model, sigma, block_structure=None, n_fit: int = 2):
    """``H_0 + Re Sigma(omega -> 0)``, as an ordinary ``LatticeModel``.

    The static effective Hamiltonian whose bands and Chern number stand in for
    the interacting ones. It is the Matsubara-side reading of

        H_eff(k) = -1/2 [ G^-1(k, 0) + G^-1(k, 0)^dagger ]

    with the ``omega`` of ``G^-1`` at zero. ``Re Sigma`` is even in ``omega``,
    so it is extrapolated by fitting the ``n_fit`` lowest positive Matsubara
    frequencies in ``omega^2`` -- reading off ``Sigma(i omega_0)`` alone
    instead leaves an ``O(omega_0^2)`` error that grows as the temperature
    does, which is the wrong direction for a quantity used to decide whether a
    gap is open.

    Any non-Hermitian residue is symmetrised away; the discarded part is the
    quasiparticle lifetime, which this description does not carry.
    """
    bs = block_structure or model.block_structure()
    w = np.array([complex(v).imag for v in sigma.mesh.values()])
    order = np.argsort(np.where(w > 0, w, np.inf))[:n_fit]
    if len(order) < n_fit or not np.all(w[order] > 0):
        raise ValueError(f"the mesh has fewer than {n_fit} positive frequencies")
    x = w[order] ** 2

    blocks = {}
    for name, block in sigma:
        data = block.data[order].real                       # (n_fit, nb, nb)
        # linear (or higher) extrapolation in omega^2, evaluated at omega = 0
        coeffs = np.polyfit(x, data.reshape(len(x), -1), len(x) - 1)
        blocks[name] = coeffs[-1].reshape(data.shape[1:])

    static = bs.from_blocks(blocks)
    return model.add_onsite(0.5 * (static + static.conj().T))


def spin_chern_number(model, bands, nk=32, **where):
    """``(C_up - C_dn)/2``, the invariant of a spin-decoupled insulator."""
    up = chern_number(model, bands, nk=nk, spin="up", **where)
    dn = chern_number(model, bands, nk=nk, spin="dn", **where)
    return 0.5 * (up - dn), up, dn
