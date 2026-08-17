"""Emitters for TRIQS lattice objects.

``TBLattice`` is the canonical TRIQS lattice container and the entry point to
``k_space_path``, ``dos`` and TPRF; ``e_k`` on a ``MeshBrZone`` is what many
lattice routines take directly. Both are thin, because the Bloch convention
already agrees: qutbzoo and TRIQS both use
``H(k) = sum_R t(R) exp(2 pi i k.R)`` with ``k`` in reduced coordinates and
no orbital-position phases, so the conversion is a relabelling.

The one wrinkle is that ``TBLattice`` keys its hoppings by displacements of
the *lattice's own* dimension -- two-component tuples for a 2d lattice --
while a ``LatticeModel`` always stores three. Passing a 3-tuple raises
"displacement of incorrect size" from deep inside the C++ layer, so the
truncation happens here.
"""

from __future__ import annotations

import numpy as np


def to_tb_lattice(model):
    """A TRIQS ``TBLattice`` carrying this model's hoppings and geometry."""
    from triqs.lattice.tight_binding import TBLattice

    d = model.dimension
    hoppings = {
        tuple(int(n) for n in R[:d]): np.ascontiguousarray(t)
        for R, t in model.hoppings.items()
    }
    layout = model.layout
    names = [_orbital_name(model, i) for i in range(layout.dim)]
    return TBLattice(
        units=[tuple(v) for v in model.units[:d]],
        hoppings=hoppings,
        orbital_positions=[tuple(r) for r in _orbital_positions(model)],
        orbital_names=names,
    )


def to_ek(model, nk, bz=None):
    """``H(k)`` on a ``MeshBrZone`` as a matrix-valued ``Gf``.

    This is the object TPRF's lattice routines consume.
    """
    from triqs.gfs import Gf
    from triqs.mesh import MeshBrZone

    if bz is None:
        bz = to_tb_lattice(model).bz
    dims = [int(nk)] * model.dimension + [1] * (3 - model.dimension) if np.isscalar(nk) \
        else list(nk) + [1] * (3 - len(nk))
    mesh = MeshBrZone(bz, dims)
    d = model.layout.dim
    ek = Gf(mesh=mesh, target_shape=[d, d])
    kpts = np.array([np.asarray(k.value) for k in mesh])
    # MeshBrZone points are in absolute units; convert back to the reduced
    # coordinates the Bloch convention is written in
    reduced = kpts @ np.linalg.inv(np.asarray(bz.units)) if kpts.size else kpts
    ek.data[:] = model.hk_many(reduced)
    return ek


def _orbital_positions(model):
    """One position per basis state, repeating a site for each of its
    orbitals and for the spin and Nambu copies."""
    layout = model.layout
    out = np.zeros((layout.dim, 3))
    for idx, site, _orbital, _spin, _nambu in layout.states():
        out[idx] = model.site_positions[site]
    return out


def _orbital_name(model, index: int) -> str:
    """A readable name per basis state, built from whatever the layout knows."""
    layout = model.layout
    for idx, site, orbital, spin, nambu in layout.states():
        if idx != index:
            continue
        parts = [f"s{site}"]
        if layout.orbitals_per_site[site] > 1:
            parts.append(f"o{orbital}")
        for name, value in sorted(layout.labels_of(layout.site_offset(site) + orbital).items()):
            parts.append(f"{name}{value}")
        if layout.has_spin:
            parts.append("up" if spin == 0 else "dn")
        if layout.has_nambu:
            parts.append("e" if nambu == 0 else "h")
        return "_".join(parts)
    raise IndexError(index)
