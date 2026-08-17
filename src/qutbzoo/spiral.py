"""Spin spirals via the generalized Bloch theorem.

A conical spiral has the moment at site ``j`` pointing along

    n_j = (sin(theta) cos(q.R_j), sin(theta) sin(q.R_j), cos(theta))

Applying the site-local rotation ``U_j = exp(-i (q.R_j) sigma_z / 2)`` makes
that field *uniform*, at the price of spin-dependent phases on the hoppings:

    t~_ij = U_i^dag t_ij U_j

so the model stays one site per cell however incommensurate ``q`` is. That is
the point: a supercell can only represent commensurate order, while this
carries ``q`` as a continuous parameter, which is what lets an ordering
wavevector be found by minimising over ``q``.

Only ``q`` enters here. The cone angle ``theta`` describes the *field*, which
in the rotated frame is uniform and therefore just a Zeeman term::

    m.to_spinful().spiral(q).add_zeeman([h * sin(theta), 0, h * cos(theta)])

For a flat spiral (``theta = pi/2``, e.g. 120-degree order) the rotated-frame
field is transverse, ``h sigma_x``.

Sign convention. With ``U_j = exp(-i (q.R_j) sigma_z / 2)`` and ``q`` given in
reduced (reciprocal-lattice) coordinates, a bond of fractional displacement
``f`` picks up ``exp(-i pi q.f)`` in the spin-up block and its conjugate in
spin-down. For a one-site cell that is exactly ``eps_up(k) = eps(k - q/2)``
and ``eps_dn(k) = eps(k + q/2)``. The intra-cell part of ``f`` does *not*
reduce to a momentum shift, so multi-site cells acquire genuine per-bond
phases -- which is why site positions have to be right.

The rotated zone is displaced. Because spin-up is multiplied by
``exp(-i (q/2).R)`` and spin-down by its conjugate, the rotated frame's
Brillouin zone sits at ``q/2`` relative to the lab frame's. When comparing a
spiral against an explicit commensurate supercell, the rotated momenta that
fold onto lab supercell momentum ``K`` are ``M^-1 (K + g) + q/2``. Forgetting
the offset gives a wrong-but-plausible spectrum.

Why the model must be spin-diagonal first. Writing the transformed element in
the sigma_z basis, ``t~^{s s'}_ij = e^{i phi_i s / 2} t^{s s'}_ij
e^{-i phi_j s' / 2}``, the equal-spin terms depend only on ``phi_i - phi_j``
(translation invariant), but a spin-flipping term would depend on
``phi_i + phi_j`` -- not translation invariant, so it cannot be represented on
one cell at all. Spin-mixing terms therefore have to be added *after* the
spiral, in the rotated frame, where they are uniform.
"""

from __future__ import annotations

import numpy as np


def _is_spin_diagonal(model, atol: float = 1e-12) -> bool:
    n = model.layout.n_site_orbitals
    return all(
        np.max(np.abs(T[:n, n:])) < atol and np.max(np.abs(T[n:, :n])) < atol
        for T in model.hoppings.values()
    )


def build_spiral(model, q):
    """Rotate ``model`` into the frame of a spin spiral of wavevector ``q``.

    ``q`` is in reduced (reciprocal-lattice) coordinates and may be
    incommensurate. See the module docstring for conventions.
    """
    layout = model.layout
    if not layout.has_spin:
        raise ValueError("a spiral needs a spinful model; call to_spinful() first")
    if layout.has_nambu:
        raise NotImplementedError(
            "apply the spiral before Nambu doubling: the hole block needs the "
            "conjugated phases, which nambu() supplies by conjugating"
        )
    if not _is_spin_diagonal(model):
        raise ValueError(
            "the spiral rotation is only translation-invariant for a "
            "spin-diagonal model: a spin-flipping term would transform with "
            "phi_i + phi_j rather than phi_i - phi_j. Add transverse fields "
            "and spin-orbit terms after spiral(), in the rotated frame"
        )

    q = np.asarray(q, dtype=float).ravel()
    if q.size < 3:
        q = np.concatenate([q, np.zeros(3 - q.size)])

    n_so = layout.n_site_orbitals
    frac = model.site_positions @ np.linalg.inv(model.units)
    site_of = np.concatenate(
        [np.full(n, s) for s, n in enumerate(layout.orbitals_per_site)]
    )

    hoppings = {}
    for R, T in model.hoppings.items():
        # fractional bond displacement from site a to site b across R
        delta = frac[site_of][None, :, :] - frac[site_of][:, None, :] + np.asarray(R)
        phase = np.exp(-1j * np.pi * (delta @ q))        # (n_so, n_so)
        new = T.copy()
        new[:n_so, :n_so] = T[:n_so, :n_so] * phase
        new[n_so:, n_so:] = T[n_so:, n_so:] * phase.conj()
        hoppings[R] = new

    return model._replace(hoppings=hoppings)
