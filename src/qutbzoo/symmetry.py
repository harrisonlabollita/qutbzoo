"""Enforcing symmetries on a self-energy, in two deliberately separate layers.

QMC noise breaks relations that hold exactly, and in a DMFT loop that error
accumulates rather than averaging out. But not every symmetry one might
enforce is the same kind of statement, and conflating them is how a
calculation ends up proving what it assumed:

* :func:`symmetrize` enforces properties an exact self-energy *has* --
  analyticity (``Sigma(iw) = Sigma(-iw)^dagger``) and, in a Nambu basis, the
  particle-hole relation. Applying it can only remove error, never physics,
  so it is safe to use unconditionally.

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


def symmetrize(Sigma, block_structure, hermitian=True, particle_hole=True):
    """Enforce the exact symmetries of a self-energy. Returns a new ``BlockGf``.

    ``hermitian`` applies TRIQS's ``make_hermitian`` per block, i.e.
    ``Sigma(iw) = Sigma(-iw)^dagger``. ``particle_hole`` applies the Nambu
    relation above, and is skipped automatically for a non-Nambu layout.
    """
    from triqs.gfs import make_hermitian

    bs = block_structure
    out = Sigma.copy()

    if hermitian:
        for name, _ in out:
            out[name] << make_hermitian(out[name])

    layout = bs.layout
    if particle_hole and layout.has_nambu:
        n_so = layout.dim // 2
        dense = _dense(out, bs)
        # In both the model basis and the cluster-rotated one the particle-hole
        # partner of index i is i + n_so: the transform is block diagonal over
        # the Nambu sectors and orders the momenta identically in each.
        ee = dense[:, :n_so, :n_so]
        hh = dense[:, n_so:, n_so:]
        sym = 0.5 * (ee - hh.conj())
        dense[:, :n_so, :n_so] = sym
        dense[:, n_so:, n_so:] = -sym.conj()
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
