"""Observables from a solved Green's function, addressed by label.

The point is to stop writing ``2 * abs(G["ud"].density()[0, 1])`` in a script.
That expression hides three assumptions -- which block, which entries within
it, and what factor turns them into a physical number -- and every one of them
changes when the model does.

Two things sit between a layout index and a ``BlockGf``, which is why these
are worth having in the library rather than inline:

* **blocks**, so an index has to go through ``BlockStructure.index_of``; and
  with a cluster transform the block indices live in the *rotated* basis, so a
  site-resolved question needs un-rotating first.
* **Nambu**, where the density matrix is not occupation: the hole block gives
  ``1 - n``, and the reduced spinor carries ``n_up`` alone.

:func:`density_matrix` absorbs both. It returns a dense matrix in the *model*
basis, after which every observable is a trace against an operator the layout
can build, and neither blocking nor rotation has to be thought about again.

The density-matrix convention is TRIQS's: ``Tr[sigma . rho]`` comes out as the
physical magnetization with no transpose, checked against a Zeeman field in
all three directions (see tests).
"""

from __future__ import annotations

import numpy as np

PAULI = {
    "sx": np.array([[0, 1], [1, 0]], dtype=complex),
    "sy": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "sz": np.array([[1, 0], [0, -1]], dtype=complex),
}


def density_matrix(model, G, block_structure=None) -> np.ndarray:
    """Dense ``(dim, dim)`` density matrix in the model basis.

    Per-block ``density()`` from TRIQS (so the high-frequency tail is handled),
    scattered back through the block structure -- which un-rotates when a
    cluster transform is present.
    """
    bs = block_structure or model.block_structure()
    return bs.from_blocks({name: G[name].density() for name in bs.names})


def _spin_pairs(layout, where):
    """``[(up_index, dn_index), ...]`` for the selected site-orbitals.

    Restricted to the particle sector on a Nambu layout: the hole block does
    not carry occupation, so a spin observable summed over both would not be
    the physical moment.
    """
    if not layout.has_spin:
        raise ValueError(
            "spin observables need a spin axis. The reduced (c_up, c_dn^dag) "
            "spinor absorbs spin into the Nambu index and has none -- use the "
            "full nambu() basis if you need spin there"
        )
    sector = {"nambu": "particle"} if layout.has_nambu else {}
    ups = layout.select(spin="up", **sector, **where)
    dns = layout.select(spin="dn", **sector, **where)
    if len(ups) != len(dns):
        raise RuntimeError(f"spin sectors disagree: {len(ups)} vs {len(dns)}")
    return list(zip(ups, dns))


def operator(layout, name, **where) -> np.ndarray:
    """A one-body observable as a dense matrix in the model basis.

    ``name`` is ``"n"`` for occupation or ``"sx"``/``"sy"``/``"sz"`` for spin;
    ``where`` narrows it by orbital label, site, spin or Nambu sector, exactly
    as :meth:`BasisLayout.select` does. Compose these for anything custom and
    hand the result to :func:`expectation`.
    """
    A = np.zeros((layout.dim, layout.dim), dtype=complex)
    if name in ("n", "density"):
        sector = {"nambu": "particle"} if layout.has_nambu else {}
        for i in layout.select(**sector, **where):
            A[i, i] = 1.0
        return A
    if name in PAULI:
        sigma = PAULI[name]
        for up, dn in _spin_pairs(layout, where):
            for a, ia in ((0, up), (1, dn)):
                for b, ib in ((0, up), (1, dn)):
                    A[ia, ib] += sigma[a, b]
        return A
    raise KeyError(f"unknown observable '{name}'; known: n, sx, sy, sz")


def expectation(model, G, A, block_structure=None) -> complex:
    """``Tr[A rho]`` for a dense operator ``A`` in the model basis."""
    rho = density_matrix(model, G, block_structure)
    return complex(np.trace(np.asarray(A) @ rho))


def occupation(model, G, block_structure=None, **where) -> float:
    """Electron occupation of the selected states, per unit cell.

    The reduced Nambu spinor carries ``n_up`` alone, so its result is doubled
    -- that basis already assumes the two spin channels are equivalent.
    """
    layout = model.layout
    A = operator(layout, "n", **where)
    value = expectation(model, G, A, block_structure).real
    return float(2.0 * value if layout.nambu_is_reduced else value)


def magnetization(model, G, block_structure=None, **where) -> np.ndarray:
    """``(<sigma_x>, <sigma_y>, <sigma_z>)`` of the selected states.

    In units of ``sigma``, not ``S = sigma / 2`` -- the same convention
    :func:`qutbzoo.spin.add_zeeman` uses for the field.
    """
    layout = model.layout
    rho = density_matrix(model, G, block_structure)
    return np.array([
        np.trace(operator(layout, name, **where) @ rho).real
        for name in ("sx", "sy", "sz")
    ])


def anomalous(model, G, block_structure=None) -> np.ndarray:
    """The particle-hole block of the density matrix: ``<c c>``.

    Nonzero only for a superconducting solution; its structure over sites or
    cluster momenta is the pairing symmetry.
    """
    layout = model.layout
    if not layout.has_nambu:
        raise ValueError("anomalous averages need a Nambu model")
    rho = density_matrix(model, G, block_structure)
    return rho[layout.particle_slice, layout.hole_slice]
