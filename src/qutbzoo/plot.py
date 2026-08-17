"""Quick looks at a model: bands, Fermi surface, DOS, and the lattice itself.

Every function takes an optional ``ax`` and returns it, so plots compose and
nothing is shown or saved on your behalf -- call ``plt.show()`` or
``fig.savefig(...)`` yourself.

``plot_lattice`` and ``plot_pairing`` are the ones worth reaching for while
*building* a model rather than after solving it. Drawing the bonds is the
fastest way to see that a supercell tiled the way you meant, and drawing the
anomalous amplitude shows a d-wave sign structure at a glance -- which is
exactly the kind of thing that otherwise goes wrong silently, as it did when
a displacement key was mistaken for a bond vector.

matplotlib is imported lazily, so it stays an optional dependency.
"""

from __future__ import annotations

import numpy as np

_TOL = 1e-9


def _axes(ax, **kwargs):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(**kwargs)
    return ax


def _reciprocal(model) -> np.ndarray:
    """Rows are the reciprocal lattice vectors, including the 2 pi."""
    return 2 * np.pi * np.linalg.inv(model.units).T


def _resolve_path(model, path):
    """Turn a path spec into ``[(label, kvec), ...]`` in reduced coordinates."""
    if path is None:
        named = model.high_symmetry
        if not named:
            raise ValueError(
                "this model carries no high-symmetry points (supercell() drops "
                "them, since the zone folds and the names stop meaning what "
                "they say) -- pass path=[('G', [0,0,0]), ...] explicitly"
            )
        default = {1: ["G", "X"], 2: ["G", "X", "M", "G"], 3: ["G", "X", "M", "G"]}
        if model.name == "triangular":
            default[2] = ["G", "M", "K", "G"]
        elif model.name == "honeycomb":
            default[2] = ["G", "M", "K", "G"]
        path = [p for p in default[model.dimension] if p in named]
    out = []
    for entry in path:
        if isinstance(entry, str):
            if entry not in (model.high_symmetry or {}):
                raise KeyError(
                    f"'{entry}' is not a high-symmetry point of this model; "
                    f"known: {sorted(model.high_symmetry or {})}"
                )
            out.append((entry, np.asarray(model.high_symmetry[entry], dtype=float)))
        else:
            label, k = entry
            out.append((label, np.asarray(k, dtype=float)))
    if len(out) < 2:
        raise ValueError("a band path needs at least two points")
    return out


def plot_bands(model, path=None, num=200, ax=None, mu=None, **kwargs):
    """Band structure along a high-symmetry path.

    ``path`` is a list of point names (``["G", "X", "M", "G"]``) or explicit
    ``(label, kvec)`` pairs; it defaults to the conventional path for the
    lattice. Distances along the path are computed by TRIQS's
    ``k_space_path``, so segment lengths are physical rather than uniform.
    """
    from triqs.lattice.utils import k_space_path

    points = _resolve_path(model, path)
    labels = [p[0] for p in points]
    segments = [(points[i][1], points[i + 1][1]) for i in range(len(points) - 1)]

    kvecs, dist, ticks = k_space_path(
        segments, num=num, bz=model.to_tb_lattice().bz
    )
    energies = model.bands(kvecs)

    ax = _axes(ax)
    kwargs.setdefault("lw", 1.4)
    for band in range(energies.shape[1]):
        ax.plot(dist, energies[:, band], **kwargs)
    if mu is not None:
        ax.axhline(mu, color="0.5", ls="--", lw=1.0)
    for x in ticks[1:-1]:
        ax.axvline(x, color="0.85", lw=0.8, zorder=0)
    ax.set_xticks(ticks)
    ax.set_xticklabels([r"$\Gamma$" if lb == "G" else lb for lb in labels])
    ax.set_xlim(dist[0], dist[-1])
    ax.set_ylabel("energy")
    return ax


def plot_fermi_surface(model, mu=0.0, nk=201, ax=None, **kwargs):
    """Contours of ``eps_n(k) = mu`` for a two-dimensional model.

    Drawn in cartesian momentum, so the contours have the true shape of the
    zone rather than the shape of the reduced-coordinate square.
    """
    if model.dimension != 2:
        raise ValueError(f"a Fermi surface needs a 2d model, got {model.dimension}d")

    grid = np.linspace(-0.5, 0.5, nk)
    k1, k2 = np.meshgrid(grid, grid, indexing="ij")
    kred = np.stack([k1.ravel(), k2.ravel(), np.zeros(k1.size)], axis=1)
    energies = model.bands(kred).reshape(nk, nk, -1)

    B = _reciprocal(model)
    kcart = kred @ B
    kx = kcart[:, 0].reshape(nk, nk)
    ky = kcart[:, 1].reshape(nk, nk)

    ax = _axes(ax)
    kwargs.setdefault("colors", "C0")
    kwargs.setdefault("linewidths", 1.3)
    for band in range(energies.shape[2]):
        band_energies = energies[:, :, band]
        if band_energies.min() < mu < band_energies.max():
            ax.contour(kx, ky, band_energies, levels=[mu], **kwargs)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$k_x$")
    ax.set_ylabel(r"$k_y$")
    return ax


def plot_dos(model, nk=60, bins=201, broadening=None, ax=None, mu=None, **kwargs):
    """Density of states from a uniform k-mesh.

    ``broadening`` (in energy units) applies a Gaussian; without it this is a
    plain histogram and will look ragged at small ``nk``.
    """
    from .greens import kmesh

    energies = model.bands(kmesh(model.dimension, nk)).ravel()
    lo, hi = energies.min(), energies.max()
    pad = 0.05 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, bins)

    if broadening:
        diff = (grid[None, :] - energies[:, None]) / broadening
        dos = np.exp(-0.5 * diff**2).sum(axis=0) / (
            broadening * np.sqrt(2 * np.pi) * len(energies)
        )
    else:
        counts, edges = np.histogram(energies, bins=bins, density=True)
        grid = 0.5 * (edges[1:] + edges[:-1])
        dos = counts

    ax = _axes(ax)
    ax.plot(grid, dos, **kwargs)
    if mu is not None:
        ax.axvline(mu, color="0.5", ls="--", lw=1.0)
    ax.set_xlabel("energy")
    ax.set_ylabel("DOS")
    return ax


def _bonds(model, matrix_of, nrep, tol=_TOL):
    """Yield ``(r_a, r_b, value)`` for every bond with a nonzero amplitude.

    ``matrix_of(R)`` supplies the matrix to read for displacement ``R``.
    Bonds are drawn once per ordered pair and replicated over ``nrep`` cells.
    """
    layout = model.layout
    n_so = layout.n_site_orbitals
    site_of = np.concatenate(
        [np.full(n, s) for s, n in enumerate(layout.orbitals_per_site)]
    )
    shifts = _cell_shifts(model, nrep)
    for R in sorted(model.hoppings):
        M = matrix_of(R)
        if M is None:
            continue
        for a in range(n_so):
            for b in range(n_so):
                value = M[a, b]
                if abs(value) <= tol:
                    continue
                ra = model.site_positions[site_of[a]]
                rb = model.site_positions[site_of[b]] + np.asarray(R, float) @ model.units
                for shift in shifts:
                    yield ra + shift, rb + shift, value


def _cell_shifts(model, nrep):
    ranges = [range(nrep) for _ in range(model.dimension)] + [range(1)] * (
        3 - model.dimension
    )
    out = []
    for n1 in ranges[0]:
        for n2 in ranges[1]:
            for n3 in ranges[2]:
                out.append(np.array([n1, n2, n3], float) @ model.units)
    return out


def plot_lattice(model, ax=None, nrep=2, annotate=False, **kwargs):
    """Sites and bonds in real space, replicated over ``nrep`` cells.

    The quickest check that a supercell tiled the way you meant, and that the
    bonds connect the sites you think they do.
    """
    layout = model.layout
    n_so = layout.n_site_orbitals
    site_of = np.concatenate(
        [np.full(n, s) for s, n in enumerate(layout.orbitals_per_site)]
    )

    def normal_block(R):
        M = np.asarray(model.hoppings[R])
        return M[:n_so, :n_so]          # particle sector, or the whole thing

    ax = _axes(ax)
    weights = [abs(v) for *_, v in _bonds(model, normal_block, nrep)]
    scale = max(weights) if weights else 1.0
    for ra, rb, value in _bonds(model, normal_block, nrep):
        ax.plot([ra[0], rb[0]], [ra[1], rb[1]], color="0.6",
                lw=0.5 + 2.5 * abs(value) / scale, zorder=1, solid_capstyle="round")

    shifts = _cell_shifts(model, nrep)
    for shift in shifts:
        for s in range(layout.n_sites):
            r = model.site_positions[s] + shift
            ax.scatter(r[0], r[1], s=60, zorder=2, color=f"C{s % 10}", **kwargs)
            if annotate:
                ax.annotate(str(s), (r[0], r[1]), textcoords="offset points",
                            xytext=(5, 5), fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return ax


def plot_pairing(model, ax=None, nrep=2, **kwargs):
    """Anomalous amplitude drawn on the bonds it lives on.

    Red and blue are opposite signs, so a d-wave gap shows up immediately as
    x-bonds one colour and y-bonds the other. Requires a Nambu model.
    """
    layout = model.layout
    if not layout.has_nambu:
        raise ValueError("plot_pairing needs a Nambu model; call nambu() first")
    n = layout.dim // 2
    n_so = layout.n_site_orbitals

    def anomalous(R):
        block = np.asarray(model.hoppings[R])[:n, n:]
        if layout.nambu_is_reduced:
            return block
        # full spinor: collapse the 2x2 spin structure to one number per bond
        return sum(
            block[s1 * n_so:(s1 + 1) * n_so, s2 * n_so:(s2 + 1) * n_so]
            for s1 in range(2) for s2 in range(2)
        )

    ax = plot_lattice(model, ax=ax, nrep=nrep)
    values = [v for *_, v in _bonds(model, anomalous, nrep)]
    if not values:
        raise ValueError("this model carries no anomalous amplitude to draw")
    scale = max(abs(v) for v in values)
    for ra, rb, value in _bonds(model, anomalous, nrep):
        ax.plot([ra[0], rb[0]], [ra[1], rb[1]],
                color="C3" if value.real > 0 else "C0",
                lw=1.0 + 4.0 * abs(value) / scale, alpha=0.85, zorder=3,
                solid_capstyle="round", **kwargs)
    return ax
