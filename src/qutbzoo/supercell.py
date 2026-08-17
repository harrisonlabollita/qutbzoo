"""Supercell construction, including non-orthogonal cells.

Index conventions used throughout. A primitive lattice translation is an
integer row vector ``n``; a supercell translation is an integer row vector
``s``, and the two are related by ``n = s @ M`` where the *rows* of the
integer matrix ``M`` are the supercell vectors expressed in primitive
lattice vectors. Cartesian lattice vectors follow, ``units_new = M @ units``.

A primitive hopping ``t(R)[i, j]`` connects site ``i`` in cell ``n`` to site
``j`` in cell ``n + R`` (the convention that yields
``H(k) = sum_R t(R) exp(2 pi i k . R)``).

Writing a supercell site as the pair ``(i, c)`` -- primitive site ``i`` in
coset cell ``c`` -- site ``(i, c_a)`` of supercell cell ``m`` lives in
primitive cell ``m @ M + c_a``. So the supercell hopping is

    T(S)[(i, c_a), (j, c_b)] = t(S @ M + c_b - c_a)[i, j]

and, read the other way, a primitive hopping ``R`` contributes to
``S = (R + c_a - c_b) @ M^-1`` whenever that comes out integral.
"""

from __future__ import annotations

import numpy as np

from .layout import BasisLayout

_TOL = 1e-9


def normalize_supercell_matrix(spec, dimension: int) -> np.ndarray:
    """Turn a user supercell spec into a validated integer ``(3, 3)`` matrix.

    Accepts ``supercell(2)``, ``supercell(2, 2)``, ``supercell(2, 2, 2)`` for
    diagonal cells, or an explicit ``(2, 2)`` / ``(3, 3)`` matrix. Directions
    beyond ``dimension`` are forced to the identity, since repeating a
    non-periodic direction is meaningless.
    """
    spec = list(spec) if isinstance(spec, (tuple, list)) else [spec]
    if len(spec) == 1 and np.ndim(spec[0]) == 2:
        given = np.asarray(spec[0])
        M = np.eye(3, dtype=int)
        n = given.shape[0]
        if given.shape != (n, n) or n > 3:
            raise ValueError(f"supercell matrix must be square and at most 3x3, got {given.shape}")
        M[:n, :n] = np.rint(given).astype(int)
        if not np.allclose(given, M[:n, :n]):
            raise ValueError("supercell matrix must have integer entries")
    else:
        factors = [int(x) for x in spec]
        if len(factors) > dimension:
            raise ValueError(
                f"{len(factors)} repeat factors given for a {dimension}d model"
            )
        diag = factors + [1] * (3 - len(factors))
        M = np.diag(diag).astype(int)

    for a in range(dimension, 3):
        if not np.array_equal(M[a], np.eye(3, dtype=int)[a]) or not np.array_equal(
            M[:, a], np.eye(3, dtype=int)[:, a]
        ):
            raise ValueError(
                f"supercell matrix touches non-periodic direction {a} "
                f"(model dimension={dimension})"
            )
    det = int(round(np.linalg.det(M)))
    if det == 0:
        raise ValueError("supercell matrix is singular")
    return M


def coset_representatives(M: np.ndarray) -> list[np.ndarray]:
    """The ``|det M|`` primitive cells inside one supercell.

    Returns one integer representative per class of ``Z^3 / M Z^3``: every
    primitive translation ``n`` is uniquely ``s @ M + c`` for exactly one
    representative ``c``.

    The representative chosen is the one lying geometrically *inside* the
    supercell, i.e. with supercell-fractional coordinates in ``[0, 1)``.
    Any representative gives the same spectrum, but only this choice puts
    the supercell's sites inside its own cell -- which everything
    position-dependent downstream (neighbour rules, the spiral phase
    ``e^{i q . r}``, point-group analysis) relies on.
    """
    n_cells = abs(int(round(np.linalg.det(M))))
    Minv = np.linalg.inv(M)
    corners = (
        np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]) @ M
    )
    lo = np.floor(corners.min(axis=0)).astype(int) - 1
    hi = np.ceil(corners.max(axis=0)).astype(int) + 1

    reps: list[np.ndarray] = []
    for x in range(lo[0], hi[0] + 1):
        for y in range(lo[1], hi[1] + 1):
            for z in range(lo[2], hi[2] + 1):
                v = np.array([x, y, z], dtype=int)
                f = v @ Minv
                if np.all(f > -_TOL) and np.all(f < 1.0 - _TOL):
                    reps.append(v)
    if len(reps) != n_cells:
        raise RuntimeError(
            f"found {len(reps)} coset representatives but |det M| = {n_cells}"
        )
    return reps


def build_supercell(model, spec):
    """Return ``model`` re-expressed on a supercell. See module docstring."""
    from .model import LatticeModel

    M = normalize_supercell_matrix(spec, model.dimension)
    Minv = np.linalg.inv(M)
    cells = coset_representatives(M)
    n_cells = len(cells)

    layout = model.layout
    if layout.has_spin or layout.has_nambu:
        raise NotImplementedError(
            "build the supercell before adding spin or Nambu structure: "
            "the coset expansion assumes one block per site-orbital"
        )

    n_site = layout.n_sites
    orbitals = tuple(layout.orbitals_per_site) * n_cells   # cell-major ordering
    # cell-major means each cell repeats the primitive site-orbital sequence,
    # so labels replicate by simple repetition
    labels = layout.orbital_labels * n_cells if layout.orbital_labels else None
    new_layout = BasisLayout(orbitals, orbital_labels=labels)

    # supercell site (i, c) -> new site index, cell-major
    def new_site(cell_idx: int, site: int) -> int:
        return cell_idx * n_site + site

    # positions are placed *through* new_site rather than by a second loop
    # in the same order: one definition of the ordering, so index and
    # geometry cannot drift apart
    positions = np.zeros((n_cells * n_site, 3))
    for c in range(n_cells):
        for i in range(n_site):
            positions[new_site(c, i)] = model.site_positions[i] + cells[c] @ model.units

    dim = new_layout.dim
    hoppings: dict[tuple[int, int, int], np.ndarray] = {}
    for R, t in model.hoppings.items():
        R = np.array(R, dtype=int)
        for a, c_a in enumerate(cells):
            for b, c_b in enumerate(cells):
                s = (R + c_a - c_b) @ Minv
                if np.max(np.abs(s - np.rint(s))) > _TOL:
                    continue                    # not a supercell translation
                S = tuple(int(v) for v in np.rint(s))
                block = hoppings.setdefault(S, np.zeros((dim, dim), dtype=complex))
                for i in range(n_site):
                    for j in range(n_site):
                        for oi in range(layout.orbitals_per_site[i]):
                            for oj in range(layout.orbitals_per_site[j]):
                                v = t[layout.index(i, oi), layout.index(j, oj)]
                                if v == 0.0:
                                    continue
                                row = new_layout.index(new_site(a, i), oi)
                                col = new_layout.index(new_site(b, j), oj)
                                block[row, col] += v

    hoppings = {S: m for S, m in hoppings.items() if np.any(np.abs(m) > 0)}
    if not hoppings:
        hoppings = {(0, 0, 0): np.zeros((dim, dim), dtype=complex)}

    return LatticeModel(
        units=M @ model.units,
        site_positions=positions,
        hoppings=hoppings,
        layout=new_layout,
        dimension=model.dimension,
        name=f"{model.name}x{n_cells}" if model.name else "",
    )
