"""Enforcing symmetries on a self-energy, in two deliberately separate layers.

QMC noise breaks relations that hold exactly, and in a DMFT loop that error
accumulates rather than averaging out. But not every symmetry one might
enforce is the same kind of statement, and conflating them is how a
calculation ends up proving what it assumed:

* :func:`symmetrize` enforces properties an exact self-energy *has* --
  analyticity (``Sigma(iw) = Sigma(-iw)^dagger``) and, in a Nambu basis, the
  particle-hole relation. Applying it can only remove error, never physics,
  provided the relation asserted is the one the solution actually obeys --
  which for magnetic order means passing ``spin_flip_sites``, see below.

* :func:`project_channel` *imposes* a pairing symmetry, projecting the
  anomalous self-energy onto one channel and discarding the rest. That
  stabilises a superconducting calculation enormously and is standard
  practice, but it means the channel was chosen rather than found. It should
  be switched on deliberately -- a run without it is the honest test of which
  channel wins.

The particle-hole relation. With the reduced spinor ``(c_up, c_dn^dag)``, the
hole propagator is the normal one at reversed frequency,

    Sigma_hh(iw) = -Sigma_ee(-iw) = -conj(Sigma_ee(iw))

the second equality holding because an exact self-energy satisfies
``Sigma(-iw) = conj(Sigma(iw))``. TRIQS's ``Gf.conjugate()`` is plain data
conjugation with no frequency flip, which is what makes the second form the
one to write.

**That form assumes the solution is spin-symmetric, and silently destroys
magnetic order.** The hole block of the reduced spinor is built from the
*down* spin, so what the relation above really says is
``Sigma_up = Sigma_dn`` site by site -- exactly what a local moment violates.
Applied to a Neel self-energy it does not merely fail to help: ``sym``
averages the two spin channels and the moment comes out identically zero
(a self-energy with a staggered ``-+ +-`` particle diagonal is returned with
that diagonal all zeros). For a magnetic solution the exact statement is the
particle-hole relation *composed with the sublattice translation* ``T`` that
maps each site onto its spin-flipped image,

    Sigma_hh = -conj(P Sigma_ee P^T),      (P M P^T)_ij = M_{T(i) T(j)}

since a Neel state is invariant under one lattice translation combined with a
spin flip. Pass that permutation as ``spin_flip_sites``; the default identity
recovers the spin-symmetric relation. Both leave the anomalous block to
``hermitian`` alone, so a coexisting singlet gap is untouched either way.
"""

from __future__ import annotations

import numpy as np

_TOL = 1e-12


def _dense(Sigma, bs):
    """Block data scattered into one dense ``(n_w, dim, dim)`` array."""
    return bs.rotate_gf_data(Sigma)


def _scatter_back(dense, Sigma, bs):
    for name, block in zip(bs.names, bs.blocks):
        idx = np.asarray(block)
        Sigma[name].data[:] = dense[:, idx][:, :, idx]
    return Sigma


def _sublattice_matrix(spin_flip_sites, layout):
    """The permutation matrix ``P[i, T(i)] = 1`` over the half-Nambu sector.

    ``spin_flip_sites`` is one entry per index of the site-orbital sector,
    which for the reduced spinor is exactly the particle (or hole) half of the
    basis. ``None`` gives the identity, i.e. the spin-symmetric relation.
    """
    n_half = layout.dim // 2
    if spin_flip_sites is None:
        return np.eye(n_half)
    if not layout.nambu_is_reduced:
        raise NotImplementedError(
            "spin_flip_sites is implemented for the reduced (c_up, c_dn^dag) "
            "spinor only. In the full four-component basis the spin flip acts "
            "inside the basis rather than through the Nambu index, so the "
            "composed relation is a different matrix"
        )
    perm = np.asarray(spin_flip_sites, dtype=int).ravel()
    if perm.shape != (n_half,) or sorted(perm.tolist()) != list(range(n_half)):
        raise ValueError(
            f"spin_flip_sites must be a permutation of range({n_half}), the "
            f"site-orbital sector of this layout; got {spin_flip_sites}"
        )
    P = np.zeros((n_half, n_half))
    P[np.arange(n_half), perm] = 1.0
    return P


def symmetrize(Sigma, block_structure, hermitian=True, particle_hole=True,
               spin_flip_sites=None):
    """Enforce the exact symmetries of a self-energy. Returns a new ``BlockGf``.

    ``hermitian`` applies TRIQS's ``make_hermitian`` per block, i.e.
    ``Sigma(iw) = Sigma(-iw)^dagger``. ``particle_hole`` applies the Nambu
    relation above, and is skipped automatically for a non-Nambu layout.

    ``spin_flip_sites`` composes that relation with a sublattice permutation,
    which is what a magnetically ordered solution obeys -- see the module
    docstring. Give one entry per site-orbital: on a 2x2 plaquette whose sites
    are ordered ``(0,0), (a,0), (0,a), (a,a)``, translation by one bond is
    ``[1, 0, 3, 2]``. Leaving it None asserts ``Sigma_up = Sigma_dn`` and
    therefore forbids a local moment.
    """
    from triqs.gfs import make_hermitian

    bs = block_structure
    out = Sigma.copy()

    if hermitian:
        for name, _ in out:
            out[name] << make_hermitian(out[name])

    layout = bs.layout
    if particle_hole and layout.has_nambu:
        n_half = layout.dim // 2
        P = _sublattice_matrix(spin_flip_sites, layout)
        # The relation is a statement about *sites*, so it is applied in the
        # site basis and rotated back. With P = I the operation commutes with
        # the cluster transform (conj of the hole block's transform is the
        # particle block's), so this reproduces the plain relation exactly;
        # with a permutation it does not, and applying P to cluster-momentum
        # indices would silently mean something else.
        Q = bs.transform
        dense = _dense(out, bs)
        site = dense if Q is None else np.einsum("ij,wjk,lk->wil", Q, dense, Q.conj())
        ee = site[:, :n_half, :n_half]
        hh = site[:, n_half:, n_half:]
        sym = 0.5 * (ee - P.T @ hh.conj() @ P)
        site[:, :n_half, :n_half] = sym
        site[:, n_half:, n_half:] = -(P @ sym @ P.T).conj()
        dense = site if Q is None else np.einsum("ji,wjk,kl->wil", Q.conj(), site, Q)
        _scatter_back(dense, out, bs)

    return out


def form_factor(bond_weights, momentum, units):
    """``sum_delta w_delta exp(i K . delta)`` for cartesian bond vectors.

    The same specification :meth:`LatticeModel.bond_pairing` takes, so a
    channel is described once and used both to build a model and to project
    onto it. ``d_x2-y2`` is ``{(1,0,0): +1, (0,1,0): -1}``; extended s is the
    same with both positive.
    """
    K = np.asarray(momentum, dtype=float)
    B = 2 * np.pi * np.linalg.inv(np.asarray(units)).T
    k_cart = K @ B
    total = 0.0 + 0.0j
    for delta, w in bond_weights.items():
        d = np.asarray(delta, dtype=float)
        # both orientations, as singlet pairing is even in the bond vector
        total += w * (np.exp(1j * np.dot(k_cart, d)) + np.exp(-1j * np.dot(k_cart, d)))
    return total


def project_channel(Sigma, block_structure, bond_weights, real=True,
                    equalize_normal=True, tol=1e-9):
    """Project the anomalous self-energy onto one pairing channel.

    The anomalous amplitude at each cluster momentum is replaced by
    ``f(K) * A``, with ``f`` the channel's form factor and ``A`` the
    least-squares amplitude ``sum_K f(K) a(K) / sum_K f(K)^2``. Momenta where
    ``f`` vanishes have their anomalous part set to zero -- for d-wave that is
    ``K = (0,0)`` and ``(pi,pi)``, which is exactly where extended s would
    live, so this discards the competing channel by construction.

    ``real`` forces the projected amplitude real. A complex amplitude is an
    overall phase on the condensate, which is unfixed and therefore free to
    wander under QMC noise; pinning it is what stops the loop from rotating
    in that phase.

    ``equalize_normal`` averages the *normal* part across the channel's
    momenta as well. Those are related by the point group -- for a plaquette
    ``K = (0,pi)`` and ``(pi,0)`` are C4 partners -- so this is the same kind
    of noise removal, but it presumes the partnership rather than deriving it.

    Returns a new ``BlockGf``. Requires a block structure carrying cluster
    momenta, i.e. one from :func:`qutbzoo.cluster.cluster_block_structure`.
    """
    bs = block_structure
    layout = bs.layout
    if not layout.has_nambu:
        raise ValueError("a pairing channel needs a Nambu model")
    if not bs.cluster_momenta or bs.primitive_units is None:
        raise ValueError(
            "this block structure carries no cluster momenta; use "
            "cluster_block_structure() so the form factors can be evaluated"
        )
    units = bs.primitive_units

    n_so = layout.dim // 2
    out = Sigma.copy()

    # anomalous amplitude a(K) per block that holds both a particle and a hole
    entries = {}
    for name, block in zip(bs.names, bs.blocks):
        if name not in bs.cluster_momenta:
            continue
        parts = [i for i, m in enumerate(block) if m < n_so]
        holes = [i for i, m in enumerate(block) if m >= n_so]
        if not parts or not holes:
            continue
        e, h = parts[0], holes[0]
        f = form_factor(bond_weights, bs.cluster_momenta[name], units).real
        amp = 0.5 * (out[name].data[:, e, h] + out[name].data[:, h, e].conj())
        entries[name] = (e, h, f, amp)

    norm = sum(f**2 for _, _, f, _ in entries.values())
    if norm < tol:
        raise ValueError(
            "the requested channel has no weight on any cluster momentum of "
            "this cluster -- check the bond weights against the supercell"
        )
    amplitude = sum(f * amp for _, _, f, amp in entries.values()) / norm
    if real:
        amplitude = amplitude.real.astype(complex)

    if equalize_normal and len(entries) > 1:
        # the channel's momenta are point-group partners, so their normal
        # parts are equal; the hole side follows from the particle-hole
        # relation rather than being averaged independently
        normal = sum(out[n].data[:, e, e] for n, (e, _, _, _) in entries.items())
        normal = normal / len(entries)
        for name, (e, h, _, _) in entries.items():
            out[name].data[:, e, e] = normal
            out[name].data[:, h, h] = -normal.conj()

    for name, (e, h, f, _) in entries.items():
        projected = f * amplitude
        out[name].data[:, e, h] = projected
        out[name].data[:, h, e] = projected.conj()

    # momenta with no weight in this channel carry no anomalous part
    for name, block in zip(bs.names, bs.blocks):
        if name in entries:
            continue
        parts = [i for i, m in enumerate(block) if m < n_so]
        holes = [i for i, m in enumerate(block) if m >= n_so]
        for e in parts:
            for h in holes:
                out[name].data[:, e, h] = 0.0
                out[name].data[:, h, e] = 0.0
    return out
