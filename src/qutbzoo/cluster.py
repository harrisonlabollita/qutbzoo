"""The cluster-momentum basis: what makes cluster DMFT tractable.

A 2x2 plaquette in the reduced Nambu spinor is an 8x8 impurity, and solving
one 8-orbital block is not feasible. Fourier transforming the *cluster* sites
to cluster momenta block-diagonalises it, because the cluster momenta are the
irreducible representations of the cluster's translation group:

    Q[(c, i), (K, i)] = exp(2 pi i K.c) / sqrt(N)

over the ``N`` primitive cells ``c`` of the supercell, leaving any intra-cell
orbital index ``i`` alone. The cluster momenta are the characters of
``Z^3 / Z^3 M``, i.e. ``K = M^-1 g`` -- see :func:`cluster_momenta` for why
the inverse is not transposed.

Hole states carry the conjugate character, ``exp(-2 pi i K.c)``, since they
are built from creation operators. For a 2x2 plaquette every ``K`` component
is 0 or 1/2, so the characters are real and the distinction does not show;
for a larger cluster it does.

**The resulting blocking depends on the pairing channel, not only on the
geometry.** A d-wave gap vanishes at ``K = (0,0)`` and ``(pi,pi)``, so
particle and hole decouple there and those momenta give 1x1 blocks, while at
``(pi,0)`` and ``(0,pi)`` the gap is maximal and particle mixes with hole,
giving 2x2 blocks -- the 1,1,1,1,2,2 structure of plaquette d-wave CDMFT. So
the blocking is read off the transformed Hamiltonian *with the intended
pairing present*, rather than imposed. That is also why the default Nambu
merge is switched off here: the pairing is explicit, so connectivity is
already telling the truth.
"""

from __future__ import annotations

import numpy as np

from .blocks import BlockStructure, _connected_components
from .supercell import coset_representatives, normalize_supercell_matrix

_TOL = 1e-10


def cluster_momenta(M) -> list[np.ndarray]:
    """The ``|det M|`` cluster momenta of a supercell, in reduced coordinates.

    Supercell translations are ``n = s @ M`` (row convention), so a character
    ``exp(2 pi i K.c)`` is well defined on ``Z^3 / Z^3 M`` only if
    ``M K`` is integral -- hence ``K = M^-1 g``. Using ``M^-T`` instead
    coincides for a diagonal ``M`` and silently breaks unitarity for a
    non-diagonal one, e.g. a sqrt3 x sqrt3 triangular cell.

    ``g`` runs over the coset representatives of ``Z^3 / M Z^3`` (column
    action), which are the row-action representatives of ``M^T``.
    """
    M = np.asarray(M)
    return [np.linalg.inv(M) @ np.asarray(g, dtype=float)
            for g in coset_representatives(M.T)]


def cluster_transform(model, supercell_matrix, n_primitive_sites: int = 1):
    """The unitary ``Q`` taking cluster sites to cluster momenta.

    ``model`` must already be the supercell model (cell-major site order, as
    :func:`qutbzoo.supercell.build_supercell` produces).
    """
    layout = model.layout
    M = normalize_supercell_matrix((np.asarray(supercell_matrix),), model.dimension)
    cells = coset_representatives(M)
    Ks = cluster_momenta(M)
    n_cells = len(cells)

    n_so = layout.n_site_orbitals
    if n_so != n_cells * n_primitive_sites:
        raise ValueError(
            f"site-orbital sector has {n_so} entries but the supercell holds "
            f"{n_cells} cells x {n_primitive_sites} primitive sites"
        )

    # site-orbital block: Q[(c,i), (j,i)] = exp(2 pi i K_j . c) / sqrt(N)
    q_so = np.zeros((n_so, n_so), dtype=complex)
    for c_idx, c in enumerate(cells):
        for j, K in enumerate(Ks):
            phase = np.exp(2j * np.pi * float(np.dot(K, c))) / np.sqrt(n_cells)
            for i in range(n_primitive_sites):
                q_so[c_idx * n_primitive_sites + i, j * n_primitive_sites + i] = phase

    # extend over spin (same character) and Nambu (conjugate for holes)
    blocks = []
    for nambu in range(layout.n_nambu):
        for _ in range(layout.n_spin):
            blocks.append(q_so.conj() if nambu == 1 else q_so)
    Q = np.zeros((layout.dim, layout.dim), dtype=complex)
    off = 0
    for b in blocks:
        Q[off:off + n_so, off:off + n_so] = b
        off += n_so

    if not np.allclose(Q.conj().T @ Q, np.eye(layout.dim), atol=1e-10):
        raise RuntimeError("cluster transform is not unitary")
    return Q, Ks


def _label(K) -> str:
    """Readable name for a cluster momentum, in units of pi.

    Deliberately free of ``/``: block names become HDF5 keys and ``/`` is the
    group separator there, so a name like ``K(0,1/2)`` silently corrupts a
    checkpoint. The fraction bar is written ``_`` instead, and momenta are
    given in pi units so the common cases need no bar at all -- a 2x2
    plaquette gives K(0,0), K(0,pi), K(pi,0), K(pi,pi).
    """
    from fractions import Fraction

    def component(x):
        f = Fraction(float(x) % 1.0).limit_denominator(24) * 2   # in units of pi
        if f == 0:
            return "0"
        num, den = f.numerator, f.denominator
        head = "pi" if num == 1 else f"{num}pi"
        return head if den == 1 else f"{head}_{den}"

    return "K(" + ",".join(component(x) for x in K[:2]) + ")"


def cluster_block_structure(model, supercell_matrix, n_primitive_sites: int = 1,
                            tol: float = _TOL) -> BlockStructure:
    """Block structure in the cluster-momentum basis. See the module docstring."""
    layout = model.layout
    Q, Ks = cluster_transform(model, supercell_matrix, n_primitive_sites)
    M = normalize_supercell_matrix((np.asarray(supercell_matrix),), model.dimension)

    # Only the R=0 (intra-cluster) part: that is the impurity Hamiltonian,
    # which is what the blocking applies to. Finite-R hoppings are the
    # inter-cluster hybridisation and do mix cluster momenta inside H(k), so
    # including them would collapse everything into one block.
    #
    # For a cluster that tiles a translationally invariant lattice the
    # k-summed G_loc is then block diagonal in cluster momentum *exactly*
    # (measured at 1e-16, not merely small) -- the k-sum over the reduced
    # zone restores the original lattice's translation symmetry in the local
    # quantity. That stops being guaranteed once Sigma or the lattice breaks
    # it, so ``off_block_weight(G_loc)`` is there to check rather than trust.
    local = np.asarray(model.hoppings.get((0, 0, 0), np.zeros((layout.dim,) * 2)))
    rotated = Q.conj().T @ local @ Q
    rows, cols = np.nonzero(np.abs(rotated) > tol)
    blocks = _connected_components(layout.dim, list(zip(rows.tolist(), cols.tolist())))

    n_so = layout.n_site_orbitals
    n_per_K = n_primitive_sites
    names = []
    for block in blocks:
        ks = {(_ % n_so) // n_per_K for _ in block}
        sectors = {"e" if i < n_so else "h" for i in block} if layout.has_nambu else set()
        base = _label(Ks[sorted(ks)[0]]) if len(ks) == 1 else "mixed"
        if len(sectors) == 1:
            base += "_" + sectors.pop()
        names.append(base)
    if len(set(names)) != len(names):
        names = [f"{nm}_{i}" for i, nm in enumerate(names)]
    bs = BlockStructure(layout, blocks, names=names, transform=Q)
    bs.primitive_units = np.linalg.inv(M) @ model.units
    n_per_K = n_primitive_sites
    for name, block in zip(bs.names, bs.blocks):
        ks = {(i % n_so) // n_per_K for i in block}
        if len(ks) == 1:
            bs.cluster_momenta[name] = np.asarray(Ks[sorted(ks)[0]])
    return bs
