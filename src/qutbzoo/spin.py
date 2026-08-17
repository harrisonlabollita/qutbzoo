"""Spin: promoting a spinless model, and adding spin-dependent onsite terms.

With the canonical ordering ``spin > site > orbital``, a matrix acting as
``S`` on spin and ``F`` on the site-orbital sector is ``kron(S, F)`` -- spin
is the slower index, so spin-up occupies the leading half of the basis.
"""

from __future__ import annotations

import numpy as np

PAULI = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def spin_matrix(vector) -> np.ndarray:
    """``b . sigma`` for a three-component ``b``."""
    b = np.asarray(vector, dtype=complex).ravel()
    if b.size != 3:
        raise ValueError(f"expected a 3-component vector, got {b.size} components")
    return b[0] * PAULI["x"] + b[1] * PAULI["y"] + b[2] * PAULI["z"]


def build_spinful(model):
    """Return ``model`` with an explicit spin index, spin-degenerate.

    Every hopping becomes ``kron(I2, t(R))``: identical for both spins and
    with no spin mixing. Spin-dependent physics is added afterwards
    (:func:`add_zeeman`, spirals, spin-orbit terms).
    """
    # a Nambu layout always carries spin (BasisLayout enforces it), so this
    # one check also covers "you already doubled; spin comes first"
    if model.layout.has_spin:
        raise ValueError("model already carries a spin index")

    eye2 = np.eye(2, dtype=complex)
    return model._replace(
        layout=model.layout.with_spin(),
        hoppings={R: np.kron(eye2, t) for R, t in model.hoppings.items()},
    )


def add_zeeman(model, field):
    """Add a ``b . sigma`` term to the on-site block.

    ``field`` is either a constant three-vector or a callable taking a
    cartesian site position and returning one -- the latter is how
    site-dependent magnetic order (Neel, 120 degree, any texture) is written
    on a supercell.

    ``field`` is the coefficient of ``sigma``, not of ``S = sigma / 2``, so a
    positive ``bz`` raises the spin-up band by ``bz`` and lowers spin-down by
    the same amount -- a splitting of ``2 * bz``.
    """
    layout = model.layout
    if not layout.has_spin:
        raise ValueError("a Zeeman term needs a spinful model; call to_spinful() first")
    if layout.has_nambu:
        raise NotImplementedError(
            "add Zeeman before Nambu doubling: in the Nambu basis the hole "
            "block would need the conjugated field, which nambu() applies"
        )

    at = field if callable(field) else (lambda r: field)
    term = np.zeros((layout.dim, layout.dim), dtype=complex)
    for site in range(layout.n_sites):
        s = spin_matrix(at(model.site_positions[site]))
        for orbital in range(layout.orbitals_per_site[site]):
            up = layout.index(site, orbital, spin=0)
            dn = layout.index(site, orbital, spin=1)
            for a, ia in ((0, up), (1, dn)):
                for b, ib in ((0, up), (1, dn)):
                    term[ia, ib] += s[a, b]
    return model.add_onsite(term)
