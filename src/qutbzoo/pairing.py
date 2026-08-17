"""Nambu doubling with singlet and triplet, on-site and bond pairing.

The Nambu spinor is the full four-component one,
``(c_up, c_dn, c_up^dag, c_dn^dag)`` per site-orbital, so the anomalous
block is a full 2x2 spin matrix. The reduced ``(c_up, c_dn^dag)`` spinor is
cheaper but has no slot for equal-spin pairing, and would silently forbid
triplet and non-unitary order.

With ``nambu > spin > site > orbital``, the BdG Hamiltonian is

    H_BdG(k) = [[  H(k)   ,   D(k)      ],
                [  D(k)^d , -H(-k)^*    ]]

which in real space is ``t_hole(R) = -t(R)^*`` for the hole block (note the
conjugate, *not* ``-t(R)^T``: those agree only when ``H(-k) = H(k)``, i.e.
for an inversion-symmetric model) and, for Hermiticity of the whole,
lower-left block ``D(-R)^dagger`` at displacement ``R``.

Fermionic antisymmetry of ``sum D_ab c_a^dag c_b^dag`` requires

    D(R) = -D(-R)^T

which is what forces singlet pairing to be even in ``R`` (s-wave, d-wave)
and triplet pairing odd (p-wave, f-wave). It is checked, not assumed.
"""

from __future__ import annotations

import numpy as np

from .spin import spin_matrix

# i * sigma_y, the singlet spin structure
I_SIGMA_Y = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex)

_TOL = 1e-10


def triplet_spin_matrix(d_vector) -> np.ndarray:
    """``(d . sigma) (i sigma_y)``, the triplet spin structure.

    Symmetric in spin, which is what makes triplet pairing odd in ``R``.
    """
    return spin_matrix(d_vector) @ I_SIGMA_Y


def _as_site_orbital_matrix(value, n_so: int) -> np.ndarray:
    """A scalar means ``value * identity`` on the site-orbital sector."""
    arr = np.asarray(value, dtype=complex)
    if arr.ndim == 0:
        return arr * np.eye(n_so, dtype=complex)
    if arr.shape != (n_so, n_so):
        raise ValueError(
            f"pairing matrix has shape {arr.shape}, expected a scalar or {(n_so, n_so)}"
        )
    return arr


def _complete_parity(entries, n_so: int, sign: float, label: str):
    """Fill in the ``-R`` partner implied by the channel's parity.

    Singlet (``sign=+1``) needs ``f(-R) = f(R)^T``; triplet (``sign=-1``)
    needs ``f(-R) = -f(R)^T``. If the caller supplied both, we check rather
    than overwrite -- a mismatch means the intended parity is not the
    channel's parity, which is a modelling error worth surfacing.
    """
    out: dict[tuple[int, int, int], np.ndarray] = {}
    for R, value in entries.items():
        R = tuple(int(n) for n in R)
        out[R] = _as_site_orbital_matrix(value, n_so)
    for R in list(out):
        minus = tuple(-n for n in R)
        implied = sign * out[R].T
        if minus in out:
            if not np.allclose(out[minus], implied, atol=_TOL):
                raise ValueError(
                    f"{label} pairing at {R} and {minus} are inconsistent with "
                    f"{label} parity (expected f({minus}) = "
                    f"{'+' if sign > 0 else '-'}f({R})^T)"
                )
        else:
            out[minus] = implied
    return out


def _check_antisymmetry(deltas):
    for R, D in deltas.items():
        minus = tuple(-n for n in R)
        partner = deltas.get(minus)
        if partner is None:
            partner = np.zeros_like(D)
        if not np.allclose(D, -partner.T, atol=_TOL):
            raise ValueError(
                f"pairing violates fermionic antisymmetry at R={R}: "
                f"D(R) must equal -D(-R)^T "
                f"(max deviation {np.max(np.abs(D + partner.T)):.3e})"
            )


def build_nambu(model, singlet=None, triplet=None, d_vector=(0.0, 0.0, 1.0)):
    """Nambu-double ``model``, optionally with pairing already in ``H``.

    Parameters
    ----------
    singlet, triplet
        ``{R: value}`` maps of pairing amplitudes, where ``value`` is a
        scalar (meaning ``value * identity`` on the site-orbital sector) or
        an explicit ``(n_so, n_so)`` matrix. The ``-R`` partner is supplied
        automatically from the channel's parity. On-site s-wave is
        ``singlet={(0,0,0): delta}``; d-wave on a square lattice is
        ``singlet={(1,0,0): delta, (0,1,0): -delta}``.
    d_vector
        The triplet d-vector; ignored when ``triplet`` is None.

    Passing no pairing at all is normal and is the usual DMFT path: the
    anomalous part is then generated self-consistently and lives in Sigma,
    with H supplying only the Nambu structure.
    """
    layout = model.layout
    if not layout.has_spin:
        raise ValueError(
            "Nambu doubling needs a spinful model; call to_spinful() first "
            "(equal-spin pairing has no slot in a spinless basis)"
        )
    if layout.has_nambu:
        raise ValueError("model is already Nambu-doubled")

    n_so = layout.n_site_orbitals
    deltas: dict[tuple[int, int, int], np.ndarray] = {}

    def accumulate(entries, spin_structure, sign, label):
        for R, f in _complete_parity(entries, n_so, sign, label).items():
            block = np.kron(spin_structure, f)
            deltas[R] = deltas.get(R, np.zeros((2 * n_so, 2 * n_so), dtype=complex)) + block

    if singlet:
        accumulate(singlet, I_SIGMA_Y, +1.0, "singlet")
    if triplet:
        accumulate(triplet, triplet_spin_matrix(d_vector), -1.0, "triplet")
    _check_antisymmetry(deltas)

    N = layout.dim
    zero = np.zeros((N, N), dtype=complex)
    hoppings = {}
    for R in set(model.hoppings) | set(deltas):
        minus = tuple(-n for n in R)
        t = model.hoppings.get(R, zero)
        block = np.zeros((2 * N, 2 * N), dtype=complex)
        block[:N, :N] = t
        block[N:, N:] = -t.conj()
        block[:N, N:] = deltas.get(R, zero)
        block[N:, :N] = deltas.get(minus, zero).conj().T
        hoppings[R] = block

    return model._replace(layout=layout.with_nambu(), hoppings=hoppings)


def build_reduced_nambu(model, singlet=None):
    """Nambu-double into the reduced ``(c_up, c_dn^dag)`` spinor.

    Half the size of :func:`build_nambu` and singlet-only, but *not*
    redundant: the full four-component spinor describes two physical states
    with four operators, so its BdG spectrum comes out doubled and an
    impurity solver handed it would treat four independent fermions where
    there are two. This is the basis a singlet superconducting calculation is
    actually solved in.

    Blocks, with ``t_up`` and ``t_dn`` the spin-diagonal parts of ``model``:

        particle : t_up(R)
        hole     : -t_dn(R)^*            (from -H_dn(-k)^*)
        anomalous: D(R) upper right, D(-R)^dagger lower left

    ``singlet`` is ``{R: value}`` over the *site-orbital* sector, scalar or
    matrix, with the ``-R`` partner supplied from singlet parity
    ``f(-R) = f(R)^T``.

    The model must be spin-diagonal: a spin-flipping term cannot be written
    in a basis where spin has been absorbed into the Nambu index.
    """
    from .layout import BasisLayout

    layout = model.layout
    if not layout.has_spin:
        raise ValueError("reduced Nambu needs a spinful model; call to_spinful() first")
    if layout.has_nambu:
        raise ValueError("model is already Nambu-doubled")

    n_so = layout.n_site_orbitals
    for T in model.hoppings.values():
        if np.max(np.abs(T[:n_so, n_so:])) > _TOL or np.max(np.abs(T[n_so:, :n_so])) > _TOL:
            raise ValueError(
                "the reduced spinor absorbs spin into the Nambu index, so it "
                "cannot hold a spin-flipping term; use nambu() for the full "
                "four-component basis"
            )

    deltas = _complete_parity(singlet or {}, n_so, +1.0, "singlet")
    zero_so = np.zeros((n_so, n_so), dtype=complex)

    hoppings = {}
    for R in set(model.hoppings) | set(deltas):
        minus = tuple(-n for n in R)
        T = model.hoppings.get(R)
        t_up = T[:n_so, :n_so] if T is not None else zero_so
        t_dn = T[n_so:, n_so:] if T is not None else zero_so
        block = np.zeros((2 * n_so, 2 * n_so), dtype=complex)
        block[:n_so, :n_so] = t_up
        block[n_so:, n_so:] = -t_dn.conj()
        block[:n_so, n_so:] = deltas.get(R, zero_so)
        block[n_so:, :n_so] = deltas.get(minus, zero_so).conj().T
        hoppings[R] = block

    reduced = BasisLayout(
        layout.orbitals_per_site,
        has_spin=False,
        has_nambu=True,
        orbital_labels=layout.orbital_labels,
    )
    return model._replace(layout=reduced, hoppings=hoppings)


def bond_pairing(model, amplitudes, atol=1e-6):
    """Build a ``singlet=`` map from *bond vectors* rather than displacements.

    After a supercell, a displacement key ``(1,0,0)`` means one **supercell**
    lattice vector, not one bond -- so writing d-wave as
    ``singlet={(1,0,0): d, (0,1,0): -d}`` on a plaquette silently pairs cells
    two apart and leaves the intended bonds empty. Keys here are cartesian
    bond vectors instead, which is how the pairing is actually specified:

        bond_pairing(m, {(1,0,0): +delta, (0,1,0): -delta})

    Every ordered site pair whose separation matches a key, across every
    displacement in ``model.hoppings``, receives that amplitude. Reversed
    bonds are covered by the caller's own ``-R`` partner via singlet parity,
    so only one direction of each bond needs listing.
    """
    layout = model.layout
    n_so = layout.n_site_orbitals
    site_of = np.concatenate(
        [np.full(n, s) for s, n in enumerate(layout.orbitals_per_site)]
    )
    # singlet pairing is even in the bond vector, so a listed bond implies its
    # reverse with the same amplitude. Without this the R=0 block comes out
    # asymmetric and fails the singlet-parity check -- correctly, since an
    # asymmetric f(0) is not a singlet.
    wanted = {}
    for b, v in amplitudes.items():
        b = np.asarray(b, dtype=float)
        wanted[tuple(np.round(b, 6))] = v
        wanted[tuple(np.round(-b, 6))] = v

    out: dict[tuple[int, int, int], np.ndarray] = {}
    for R in model.hoppings:
        shift = np.asarray(R, dtype=float) @ model.units
        block = np.zeros((n_so, n_so), dtype=complex)
        hit = False
        for a in range(n_so):
            for b in range(n_so):
                sep = model.site_positions[site_of[b]] + shift - model.site_positions[site_of[a]]
                key = tuple(np.round(sep, 6))
                for want, value in wanted.items():
                    if np.allclose(key, want, atol=atol):
                        block[a, b] += value
                        hit = True
        if hit:
            out[R] = block
    if not out:
        raise ValueError(
            f"no bond of any listed vector {list(wanted)} was found among the "
            "model's displacements; check the bond lengths against "
            "model.site_positions"
        )
    return out
