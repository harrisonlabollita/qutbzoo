"""Band unfolding: a supercell spectrum read back in the primitive zone.

Folding is free -- a supercell model's bands *are* the folded bands, and
``supercell()`` already produces them. Unfolding is the inverse question, and
the useful one: given a supercell that is no longer a perfect repetition (a
defect, an adsorbate, a magnetic pattern, a spiral, a disordered alloy), how
much of each supercell state still looks like a primitive Bloch state at
momentum ``k``? That is what connects a supercell calculation to ARPES, which
sees the primitive zone.

The construction is the standard one (Ku, Berlijn and Lee, PRL 104 216401;
Popescu and Zunger, PRB 85 085201). A supercell basis state is a pair
``(c, q)`` -- primitive cell ``c`` inside the supercell, primitive basis index
``q``. The primitive-Bloch states inside the supercell Hilbert space are

    |k, q> = (1 / sqrt(N)) sum_c exp(2 pi i k . c) |c, q>

with ``N = |det M|`` cells, so a supercell eigenvector ``psi`` carries weight

    W(k) = sum_q |<k, q | psi>|^2
         = (1/N) sum_q | sum_c exp(-2 pi i k . c) psi_(c,q) |^2

at primitive momentum ``k``. Two properties make this checkable rather than
merely plausible, and both are tested: for an *unperturbed* supercell the
weight is exactly 1 on one primitive momentum and 0 on the other ``N - 1``,
and for any supercell at all the weights of the ``N`` momenta that fold onto
the same ``K`` sum to 1.

``c`` is a lattice translation, not a position, and this package's Bloch
convention carries no orbital-position phases -- so unfolding here needs the
coset vectors only, never the orbital positions that a plane-wave code has to
supply. Same reason ``hk`` does not take them.
"""

from __future__ import annotations

import numpy as np

from .supercell import coset_representatives, normalize_supercell_matrix


def _cell_of_index(model, n_cells: int) -> np.ndarray:
    """Which coset cell each basis index belongs to.

    ``build_supercell`` numbers supercell sites cell-major, ``site =
    cell * n_primitive_sites + primitive_site``, and spin or Nambu doubling
    only adds outer axes -- so the cell is read off the site index and this
    keeps working for a supercell that was later made spinful, which is the
    common case for magnetic order.
    """
    layout = model.layout
    if layout.n_sites % n_cells:
        raise ValueError(
            f"the model has {layout.n_sites} sites, which |det M| = {n_cells} "
            "does not divide; this does not look like a supercell built with "
            "that matrix"
        )
    n_primitive_sites = layout.n_sites // n_cells
    cell = np.empty(layout.dim, dtype=int)
    for index, site, _orbital, _spin, _nambu in layout.states():
        cell[index] = site // n_primitive_sites
    return cell


def _as_spec(spec):
    """Accept exactly the forms ``supercell`` does: ``2``, ``(2, 2)``,
    ``[2, 2]`` or ``[[2, -1], [1, 1]]``."""
    if isinstance(spec, tuple):
        return spec
    if isinstance(spec, list) and spec and np.ndim(spec[0]) == 0:
        return tuple(spec)
    return (spec,)


def unfold(model, spec, kpts):
    """Unfolded spectral weight of a supercell model at primitive momenta.

    Parameters
    ----------
    model
        The supercell model, perturbations and all.
    spec
        The supercell matrix it was built with, in any form
        :meth:`~qutbzoo.model.LatticeModel.supercell` accepts.
    kpts
        Momenta in **primitive** reduced coordinates -- a path through the
        primitive Brillouin zone is the point of the exercise. Each is folded
        to its supercell momentum ``K = M k`` internally.

    Returns
    -------
    energies, weights
        Both ``(len(kpts), dim)``. ``energies[a]`` is the supercell spectrum
        at the momentum onto which ``kpts[a]`` folds, ascending; ``weights[a]``
        is how much of each of those states looks like a primitive Bloch state
        at ``kpts[a]``, in ``[0, 1]``.
    """
    M = normalize_supercell_matrix(_as_spec(spec), model.dimension)
    cells = np.array(coset_representatives(M))            # (N, 3), integers
    n_cells = len(cells)
    cell_of = _cell_of_index(model, n_cells)

    kpts = np.atleast_2d(np.asarray(kpts, dtype=float))
    if kpts.shape[1] < 3:
        kpts = np.hstack([kpts, np.zeros((kpts.shape[0], 3 - kpts.shape[1]))])

    energies = np.empty((len(kpts), model.layout.dim))
    weights = np.empty((len(kpts), model.layout.dim))
    for a, k in enumerate(kpts):
        # K = M k. Rows of M are supercell vectors in primitive units and a
        # primitive translation is n = s @ M, so exp(2 pi i k.n) = exp(2 pi i
        # (M k).s) -- hence M.T acting on the right, not M. The two agree for
        # every diagonal supercell, which is why only a non-diagonal cell
        # (the sqrt3 x sqrt3 below) can tell them apart.
        e, vecs = np.linalg.eigh(model.hk(k @ M.T))
        # one phase per basis index, taken from the coset cell it sits in
        phase = np.exp(-2j * np.pi * (cells @ k))[cell_of]         # (dim,)
        energies[a] = e
        weights[a] = _weight(phase[:, None] * vecs, cell_of, n_cells)
    return energies, weights


def _weight(projected, cell_of, n_cells):
    """``(1/N) sum_q |sum_c phase * psi_(c,q)|^2`` for every band at once."""
    order = np.argsort(cell_of, kind="stable")
    # within one cell the primitive basis indices keep their relative order,
    # so reshaping the cell-sorted rows lines equivalent orbitals up
    per_cell = projected[order].reshape(n_cells, -1, projected.shape[1])
    return np.sum(np.abs(per_cell.sum(axis=0)) ** 2, axis=0) / n_cells


def unfolded_spectral_function(model, spec, kpts, omega, eta=0.05):
    """``A(k, omega)`` on a grid, Lorentzian-broadened by ``eta``.

    The plottable form of :func:`unfold`: shape ``(len(kpts), len(omega))``.
    """
    energies, weights = unfold(model, spec, kpts)
    omega = np.asarray(omega, dtype=float)
    delta = omega[None, :, None] - energies[:, None, :]
    lorentz = (eta / np.pi) / (delta**2 + eta**2)
    return np.einsum("kwb,kb->kw", lorentz, weights)
