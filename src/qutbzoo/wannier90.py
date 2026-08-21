"""Read a Wannier90 model into a :class:`~qutbzoo.model.LatticeModel`.

A DFT-derived Wannier Hamiltonian is a tight-binding model like any other, so
once it is read in every transform and emitter in this package applies to it:
supercells, spin, Nambu, spirals, ``gloc``, ``block_structure``, DMFT.

    >>> from qutbzoo.wannier90 import read_wannier90
    >>> m = read_wannier90("svo", path="data/")        # doctest: +SKIP
    >>> h = m.to_spinful().get_mean_field(...)         # doctest: +SKIP

Files read, one of the first two being required:

``<seed>_hr.dat``  the real-space Hamiltonian.
``<seed>_tb.dat``  the Hamiltonian, the lattice vectors *and* the Wannier
                   centres. Used for the Hamiltonian only when there is no
                   ``_hr.dat``, and always preferred for the lattice vectors.
``<seed>.wout``    lattice vectors and minimised centres.
``<seed>.win``     the projections block, for Wannier centres.

**Prefer ``_tb.dat`` when there is no ``.wout``, because it is the only one of
these that carries the Wannier centres alongside the hoppings.** Centres are
what decide whether ``n`` Wannier functions arrive as ``n`` sites or as one
site with ``n`` orbitals, and that is not a cosmetic distinction: for a
trilayer nickelate fit of three ``d_{x2-y2}`` functions, one per NiO2 layer,
"site" has to mean "layer" or ``select(site=...)``, a layer-resolved moment, a
sublattice permutation and a site-local interaction all quietly address the
wrong thing. With no centres at all :func:`_sites_from_centres` can only
return a single site, since guessing a grouping would be worse than admitting
there is none.

Two details of the format are easy to get wrong, and both are silent.

**Degeneracy weights are not optional.** Wannier90 truncates ``H(R)`` to a
Wigner-Seitz cell, and an ``R`` on the WS boundary is shared between several
equivalent images; the file records a degeneracy ``deg(R)`` and the hoppings
must be divided by it. The weight block sits between the header and the data
and is easy to mistake for padding; skipping it leaves the hoppings too large
by ``deg`` on exactly those vectors. Not a rare edge case: of the Wannier90
outputs to hand, SrVO3 is ``deg = 1`` throughout (so the error hides
completely), while RuO2 has 98 of 539 vectors at ``deg = 2`` and Sr2RuO4 58
of 733.

**The matrix has to be built from the (m, n) labels, not from the line
order.** Each line carries its own indices, and within an R block Wannier90
varies ``m`` fastest. Reshaping the block to ``(n_wann, n_wann)`` therefore
puts ``n`` first and yields ``H(R)^T``. Since ``H(R)^T = conj(H(-R))``, the
whole dictionary transposed gives ``H(k) -> H(-k)``, which leaves every
eigenvalue alone -- band structures look perfect -- and changes eigenvectors,
orbital character and Berry curvature. It is invisible for any material whose
``H(R)`` happens to be symmetric, which includes SrVO3 and Sr2RuO4; RuO2
shows a 0.295 eV discrepancy.

Conventions. Wannier90's ``_hr.dat`` is in the lattice gauge, with
``H_mn(R) = <w_m(0)|H|w_n(R)>`` and ``H(k) = sum_R H(R) exp(i k.R)`` -- the
same convention this package and TRIQS use, so ``t(R) = H(R)`` transfers with
no gauge factor and no relabelling. Wannier centres are carried as site
positions for the geometry-aware parts (``add_zeeman`` with a texture,
plotting, bond rules) and, correctly, never enter ``hk``.
"""

from __future__ import annotations

import os
from io import StringIO

import numpy as np

from .layout import BasisLayout
from .model import LatticeModel


def read_hr_dat(filename: str):
    """Parse a ``*_hr.dat`` file into ``({R: H(R)}, n_wann)``.

    ``H(R)[m, n] = <w_m(0)|H|w_n(R)>``, already divided by the Wigner-Seitz
    degeneracy weights, and assembled from each line's own ``(m, n)`` indices
    rather than from its position in the block -- see the module docstring for
    why both of those matter.
    """
    with open(filename) as fd:
        fd.readline()                                   # date/comment header
        n_wann = int(fd.readline())
        n_R = int(fd.readline())
        lines = fd.readlines()

    n_weight_lines = int(np.ceil(n_R / 15.0))           # 15 weights per line
    deg = np.array("".join(lines[:n_weight_lines]).split(), dtype=int)
    if deg.shape != (n_R,):
        raise ValueError(
            f"{filename}: expected {n_R} degeneracy weights, found {deg.size}"
        )

    data = np.loadtxt(StringIO("".join(lines[n_weight_lines:])))
    expected = (n_R * n_wann * n_wann, 7)
    if data.shape != expected:
        raise ValueError(
            f"{filename}: expected {expected[0]} data rows of 7 columns for "
            f"{n_R} displacements and {n_wann} Wannier functions, got "
            f"{data.shape}. A truncated download is the usual cause"
        )
    data = data.reshape(n_R, n_wann * n_wann, 7)

    Rs = data[:, 0, 0:3].astype(int)
    m = data[:, :, 3].astype(int) - 1                   # Wannier90 is 1-based
    n = data[:, :, 4].astype(int) - 1
    H = np.zeros((n_R, n_wann, n_wann), dtype=complex)
    H[np.arange(n_R)[:, None], m, n] = data[:, :, 5] + 1j * data[:, :, 6]
    H /= deg[:, None, None]

    return {tuple(int(x) for x in Rs[i]): H[i] for i in range(n_R)}, n_wann


def read_tb_dat(filename: str):
    """Parse a ``*_tb.dat`` into ``({R: H(R)}, n_wann, units, centres)``.

    The same Hamiltonian as ``_hr.dat`` -- divided by the same Wigner-Seitz
    degeneracy weights, and assembled from each line's own ``(m, n)`` labels,
    for the reasons in the module docstring -- plus two things ``_hr.dat`` does
    not carry: the lattice vectors, and the position matrix elements
    ``<w_m(0)|r|w_n(R)>``.

    Only the ``R = 0`` diagonal of those positions is returned, as the
    ``(n_wann, 3)`` array of Wannier centres in cartesian Angstrom. The
    off-diagonal elements are the interband dipoles -- what an optical
    conductivity or a Berry curvature needs -- and nothing in this package
    consumes them, so they are read past rather than stored.

    The blocks are separated by blank lines and each is introduced by its own
    ``R``, so the parse is driven by those markers rather than by counting
    lines: Wannier90 writes ``n_wann**2`` lines per block, but the blank-line
    layout of the two sections has changed between versions.
    """
    with open(filename) as fd:
        lines = fd.readlines()

    units = np.array([[float(x) for x in lines[i].split()] for i in (1, 2, 3)])
    n_wann = int(lines[4])
    n_R = int(lines[5])

    cursor = 6
    deg: list[int] = []
    while len(deg) < n_R:
        deg.extend(int(x) for x in lines[cursor].split())
        cursor += 1
    if len(deg) != n_R:
        raise ValueError(
            f"{filename}: expected {n_R} degeneracy weights, found {len(deg)}"
        )

    def blocks(cursor, n_columns):
        """Yield ``(R, (n_wann**2, n_columns) array)`` for ``n_R`` blocks."""
        for index in range(n_R):
            while cursor < len(lines) and not lines[cursor].strip():
                cursor += 1
            if cursor >= len(lines):
                raise ValueError(
                    f"{filename}: file ends after {index} of {n_R} blocks. A "
                    "truncated download is the usual cause"
                )
            R = tuple(int(x) for x in lines[cursor].split())
            cursor += 1
            rows = np.array(
                [[float(x) for x in line.split()]
                 for line in lines[cursor:cursor + n_wann * n_wann]]
            )
            if rows.shape != (n_wann * n_wann, n_columns):
                raise ValueError(
                    f"{filename}: block {R} has shape {rows.shape}, expected "
                    f"{(n_wann * n_wann, n_columns)}"
                )
            cursor += n_wann * n_wann
            yield R, rows
        yield cursor, None                     # where the next section starts

    hoppings = {}
    generator = blocks(cursor, 4)
    for _ in range(n_R):
        R, rows = next(generator)
        m = rows[:, 0].astype(int) - 1         # Wannier90 is 1-based
        n = rows[:, 1].astype(int) - 1
        H = np.zeros((n_wann, n_wann), dtype=complex)
        H[m, n] = rows[:, 2] + 1j * rows[:, 3]
        hoppings[R] = H / deg[len(hoppings)]
    cursor = next(generator)[0]

    # The centres are the R = 0 diagonal, ``<w_m(0)|r|w_m(0)>``. A file with no
    # R = 0 position block reports None rather than zeros: zeros would claim
    # every Wannier function sits at the cell origin, which is a grouping
    # statement -- one site holding all of them -- made from missing data.
    centres = None
    generator = blocks(cursor, 8)
    for _ in range(n_R):
        R, rows = next(generator)
        if any(R):
            continue
        m = rows[:, 0].astype(int) - 1
        n = rows[:, 1].astype(int) - 1
        diagonal = m == n
        centres = np.zeros((n_wann, 3))
        centres[m[diagonal]] = rows[np.ix_(diagonal, [2, 4, 6])]

    return hoppings, n_wann, units, centres


def _read_lattice_vectors(seed: str, path: str) -> np.ndarray:
    """Lattice vectors as a ``(3, 3)`` array whose rows are a1, a2, a3.

    Prefers ``_tb.dat``, whose first four lines are a comment then the three
    vectors in Angstrom; falls back to TRIQS's ``.wout`` parser, which also
    handles a file written in Bohr.
    """
    tb = os.path.join(path, f"{seed}_tb.dat")
    if os.path.exists(tb):
        with open(tb) as fd:
            fd.readline()                      # date/comment
            rows = [[float(x) for x in fd.readline().split()] for _ in range(3)]
        return np.array(rows, dtype=float)

    wout = os.path.join(path, f"{seed}.wout")
    if os.path.exists(wout):
        from triqs.lattice.utils import parse_lattice_vectors_from_wannier90_wout

        return np.array(parse_lattice_vectors_from_wannier90_wout(wout), dtype=float)

    raise FileNotFoundError(
        f"no lattice vectors for '{seed}': expected {seed}_tb.dat or "
        f"{seed}.wout in {path!r}. Pass units= to supply them directly"
    )


def _read_wout_centres(seed: str, path: str):
    """Final Wannier centres, in cartesian Angstrom, from ``<seed>.wout``.

    These are the centres the minimisation actually produced, as opposed to
    the nominal projection sites in the ``.win``. For symmetry-pinned atomic
    orbitals the two coincide exactly; for bond-centred Wannier functions in a
    covalent system they do not, and only these are the real positions -- so
    a position-dependent term wants this file when it exists.
    """
    wout = os.path.join(path, f"{seed}.wout")
    if not os.path.exists(wout):
        return None

    centres = []
    with open(wout) as fd:
        for line in fd:
            if "Final State" in line:
                centres = []                       # keep the last block only
                continue
            if centres is not None and line.strip().startswith("WF centre and spread"):
                inside = line[line.index("(") + 1:line.index(")")]
                centres.append([float(x) for x in inside.split(",")])
    return np.array(centres, dtype=float) if centres else None


def _read_fractional_centres(seed: str, path: str):
    """Wannier centres in fractional coordinates from the ``.win`` projections.

    Returns None when the file is absent or the projections are not given as
    ``f=fx,fy,fz`` -- atom-centred projections name an element instead, and
    resolving those needs the structure, which is not read here.
    """
    win = os.path.join(path, f"{seed}.win")
    if not os.path.exists(win):
        return None

    centres, inside = [], False
    with open(win) as fd:
        for line in fd:
            stripped = line.strip()
            lowered = stripped.lower()
            if lowered.startswith("begin projections"):
                inside = True
                continue
            if lowered.startswith("end projections"):
                break
            if inside and lowered.startswith("f="):
                # "f=0.5,0.5,0.5:dxz,dyz,dxy:x=...:z=..." -- take the coordinates
                coords = stripped[2:].split(":")[0]
                centres.append([float(x) for x in coords.split(",")])
    return np.array(centres, dtype=float) if centres else None


def _sites_from_centres(centres, n_wann: int, tol: float):
    """Group Wannier functions sharing a centre into sites.

    ``centres`` are cartesian; returns ``(orbitals_per_site, site_positions)``
    with one position per group. Several
    Wannier functions at one centre are the orbitals of one site -- three t2g
    functions on a transition-metal atom, say -- which is the grouping that
    makes ``select(site=...)``, a site-dependent Zeeman field and a local
    interaction mean what they say.

    A projections block that interleaves centres would need the basis
    permuted to match, which would silently invalidate the hopping matrices,
    so that raises instead.
    """
    if centres is None:
        return (n_wann,), np.zeros((1, 3))
    centres = np.asarray(centres, dtype=float)
    if len(centres) != n_wann:
        raise ValueError(
            f"{len(centres)} projections in the .win file but {n_wann} Wannier "
            "functions in the _hr.dat file"
        )

    counts, positions = [], []
    for centre in centres:
        if positions and np.allclose(centre, positions[-1], atol=tol):
            counts[-1] += 1
        else:
            counts.append(1)
            positions.append(centre)
    # Wannier functions that genuinely sit apart -- bond-centred ones, say --
    # each become their own site, which a tight tolerance gives for free

    unique = np.array(positions)
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            if np.allclose(unique[i], unique[j], atol=tol):
                raise ValueError(
                    "the .win projections revisit the centre "
                    f"{unique[i]} after moving away from it. Grouping those "
                    "into one site would require permuting the basis, which "
                    "would not match the _hr.dat hopping matrices; pass an "
                    "explicit layout= instead"
                )
    return tuple(counts), unique


def read_wannier90(
    seed: str,
    path: str = ".",
    *,
    dimension: int = 3,
    units=None,
    layout: BasisLayout | None = None,
    symmetrize: bool = True,
    atol: float = 1e-6,
    centre_tol: float = 1e-4,
) -> LatticeModel:
    """Build a :class:`~qutbzoo.model.LatticeModel` from a Wannier90 run.

    Parameters
    ----------
    seed
        Seedname, i.e. the basename of ``<seed>_hr.dat``.
    path
        Directory holding the Wannier90 output.
    dimension
        Number of periodic directions. Wannier90 always writes three, so a
        slab or chain fit must have no hoppings along the directions being
        dropped; that is checked rather than assumed.
    units
        Lattice vectors as a ``(3, 3)`` array of rows, overriding the files.
    layout
        Basis layout, overriding the grouping inferred from the Wannier
        centres. Its dimension must equal the number of Wannier functions.
    symmetrize
        Replace ``t(R)`` by ``[t(R) + t(-R)^dag] / 2``. On by default: a
        Wannier90 Hamiltonian is Hermitian only to the accuracy of the
        disentanglement, typically ``1e-8`` or worse, while ``LatticeModel``
        checks at ``1e-12``. The deviation is reported through ``atol``
        either way, so symmetrising cannot quietly paper over a broken file.
    atol
        Largest ``|t(R) - t(-R)^dag|`` accepted before raising. This is a
        statement about the file, not about floating point: a deviation well
        above the disentanglement accuracy usually means a truncated download
        or a mismatched pair of files.
    centre_tol
        Separation in Angstrom below which two Wannier centres count as the
        same site. Tight on purpose: symmetry-pinned atomic orbitals land on
        their site exactly, while genuinely displaced functions -- bond-centred
        ones -- should each become their own site, and a tight tolerance gives
        both behaviours without a special case.
    """
    hr = os.path.join(path, f"{seed}_hr.dat")
    tb = os.path.join(path, f"{seed}_tb.dat")
    tb_centres = None
    if os.path.exists(hr):
        hoppings, n_wann = read_hr_dat(hr)
    elif os.path.exists(tb):
        hoppings, n_wann, tb_units, tb_centres = read_tb_dat(tb)
        if units is None:
            units = tb_units
    else:
        raise FileNotFoundError(
            f"no Wannier90 Hamiltonian for {seed!r}: expected {hr!r} or {tb!r}"
        )

    if units is None:
        units = _read_lattice_vectors(seed, path)
    units = np.asarray(units, dtype=float).reshape(3, 3)

    # the minimised centres if the run reported them, else the ones the
    # ``_tb.dat`` position block carries, else the nominal projection sites,
    # which are fractional and need the lattice vectors
    centres = _read_wout_centres(seed, path)
    if centres is None:
        centres = tb_centres
    if centres is None:
        fractional = _read_fractional_centres(seed, path)
        centres = None if fractional is None else fractional @ units

    if layout is None:
        orbitals_per_site, site_positions = _sites_from_centres(
            centres, n_wann, tol=centre_tol)
        layout = BasisLayout(orbitals_per_site)
    else:
        if layout.dim != n_wann:
            raise ValueError(
                f"layout has dimension {layout.dim} but the file holds "
                f"{n_wann} Wannier functions"
            )
        site_positions = (np.zeros((layout.n_sites, 3)) if centres is None
                          else centres[:layout.n_sites])

    # Hermiticity: measure first, then decide. Both +R and -R must be present
    # for the comparison to mean anything, so complete the set with zeros.
    zero = np.zeros((n_wann, n_wann), dtype=complex)
    keys = set(hoppings) | {tuple(-n for n in R) for R in hoppings}
    full = {R: np.asarray(hoppings.get(R, zero), dtype=complex) for R in keys}
    deviation = max(
        (float(np.max(np.abs(full[R] - full[tuple(-n for n in R)].conj().T)))
         for R in keys),
        default=0.0,
    )
    if deviation > atol:
        raise ValueError(
            f"the Wannier90 hoppings are non-Hermitian by {deviation:.3e}, "
            f"above atol={atol:.1e}: max |t(R) - t(-R)^dag| over {len(keys)} "
            "displacements. A disentangled fit is normally Hermitian to ~1e-8; "
            "much worse than that usually means a truncated file. Raise atol "
            "if the value is genuinely expected"
        )
    if symmetrize:
        full = {R: 0.5 * (t + full[tuple(-n for n in R)].conj().T)
                for R, t in full.items()}

    if dimension < 3:
        stray = [R for R, t in full.items()
                 if any(R[i] for i in range(dimension, 3)) and np.any(np.abs(t) > atol)]
        if stray:
            raise ValueError(
                f"dimension={dimension} but {len(stray)} displacements hop along "
                f"a dropped direction, e.g. {stray[0]}. Wannier90 always writes "
                "three periodic directions, so a lower-dimensional fit has to "
                "have no weight there"
            )
        full = {R: t for R, t in full.items()
                if not any(R[i] for i in range(dimension, 3))}

    return LatticeModel(
        units=units,
        site_positions=site_positions,
        hoppings=full,
        layout=layout,
        dimension=dimension,
        name=seed,
    )
