"""Block structure: how the basis partitions into solver blocks.

Everything a solver needs -- ``gf_struct``, the ``h_int`` operator indices,
and the round trip between a dense matrix and a ``BlockGf`` -- has to agree
on one partition of the basis. That partition is derived here, once.

The blocks are the **connected components of the hopping-support graph**:
two basis states are in the same block if any ``t(R)`` couples them. This is
the finest partition in which ``H(k)`` is block diagonal for every ``k``, and
it needs no special cases -- spinless, collinear, non-collinear and Nambu all
fall out of the same computation.

One deliberate exception. On a Nambu layout the local Nambu-spin space of
each orbital is never split, even when the model carries no pairing at all.
Nambu doubling exists precisely so that an *anomalous* self-energy can
develop, and a partition read off a pairing-free ``H`` would forbid the very
thing the calculation is for. Tying only same-spin particle to hole is not
enough either: singlet pairing couples ``(up, particle)`` to
``(dn, hole)``, so all four local states go together. Blocking is a statement
about the symmetry you expect the *solution* to keep, not only about the one
``H`` happens to have -- so where the two differ, this module errs toward the
coarser choice.

That default is coarse on purpose, and for a cluster it gives one large
block. Refining it needs a statement about which pairing channel is expected,
which is a physics choice; the symmetry-adapted (irrep) basis is where that
refinement belongs.

For the same reason, blocking inferred from ``H`` can still be too fine if
you expect spontaneous symmetry breaking in another channel. Use ``merge=``
to coarsen when that is the case.
"""

from __future__ import annotations

import numpy as np

from .layout import BasisLayout

_TOL = 1e-10


class BlockStructure:
    """A named partition of a layout's basis into solver blocks."""

    def __init__(self, layout: BasisLayout, blocks, names=None, transform=None):
        self.layout = layout
        # optional unitary taking the model basis to the block basis; blocks
        # index the *transformed* basis, so to_blocks conjugates first
        self.transform = None if transform is None else np.asarray(transform, dtype=complex)
        # {block name: cluster momentum}, set by cluster_block_structure; a
        # channel projection reads form factors off these
        self.cluster_momenta: dict = {}
        # the *primitive* lattice vectors. Cluster momenta are conjugate to
        # primitive cell indices, so a form factor evaluated with the
        # supercell's units is wrong -- and wrong in a way that happens to
        # preserve the d-wave pattern, so it hides.
        self.primitive_units = None
        self.blocks = [tuple(sorted(int(i) for i in b)) for b in blocks]
        flat = [i for b in self.blocks for i in b]
        if sorted(flat) != list(range(layout.dim)):
            raise ValueError(
                "blocks must partition the basis exactly: got "
                f"{len(flat)} indices for dimension {layout.dim}"
            )
        self.names = list(names) if names is not None else _name_blocks(layout, self.blocks)
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"block names are not unique: {self.names}")
        # block names become HDF5 keys when a loop is checkpointed, and '/' is
        # the group separator there -- a name containing one corrupts the
        # archive rather than failing loudly at write time
        bad = [n for n in self.names if "/" in n]
        if bad:
            raise ValueError(
                f"block names may not contain '/': {bad} (they are used as "
                "HDF5 keys, where '/' separates groups)"
            )

    # -- descriptors ----------------------------------------------------

    @property
    def gf_struct(self):
        """TRIQS ``gf_struct``: ``[(name, size), ...]``."""
        return [(n, len(b)) for n, b in zip(self.names, self.blocks)]

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    def index_of(self, matrix_index: int):
        """``(block_name, inner_index)`` for a matrix index."""
        for name, block in zip(self.names, self.blocks):
            if matrix_index in block:
                return name, block.index(matrix_index)
        raise IndexError(f"index {matrix_index} is in no block")

    def block(self, name):
        return self.blocks[self.names.index(name)]

    # -- matrix round trip ----------------------------------------------

    def rotate(self, matrix):
        """Take a matrix from the model basis into the block basis."""
        matrix = np.asarray(matrix)
        if self.transform is None:
            return matrix
        Q = self.transform
        return Q.conj().T @ matrix @ Q

    def unrotate(self, matrix):
        """Inverse of :meth:`rotate`."""
        matrix = np.asarray(matrix)
        if self.transform is None:
            return matrix
        Q = self.transform
        return Q @ matrix @ Q.conj().T

    def rotate_gf_data(self, block_gf):
        """Scatter a BlockGf's per-block data into one dense frequency array.

        Used where a quantity defined block-wise (a self-energy) has to enter
        a full-matrix inversion. Off-block elements are zero by construction:
        the blocking is the statement that they vanish.
        """
        n_w = len(block_gf.mesh)
        out = np.zeros((n_w, self.layout.dim, self.layout.dim), dtype=complex)
        for name, block in zip(self.names, self.blocks):
            idx = np.asarray(block)
            out[np.ix_(np.arange(n_w), idx, idx)] = block_gf[name].data
        return out

    def to_blocks(self, matrix):
        """Dense ``(dim, dim)`` matrix -> ``{block_name: submatrix}``."""
        matrix = self.rotate(matrix)
        return {
            name: matrix[np.ix_(block, block)]
            for name, block in zip(self.names, self.blocks)
        }

    def from_blocks(self, blocks):
        """``{block_name: submatrix}`` -> dense ``(dim, dim)``, zero elsewhere."""
        out = np.zeros((self.layout.dim, self.layout.dim), dtype=complex)
        for name, sub in blocks.items():
            idx = self.block(name)
            out[np.ix_(idx, idx)] = sub
        return self.unrotate(out)

    def off_block_weight(self, matrix) -> float:
        """Largest matrix element that the blocking would discard.

        Nonzero means the blocking is *wrong* for this matrix -- rounding it
        into blocks silently deletes physics.
        """
        matrix = np.asarray(matrix)
        residue = matrix - self.from_blocks(self.to_blocks(matrix))
        return float(np.max(np.abs(residue))) if residue.size else 0.0

    def __repr__(self):
        return f"<BlockStructure {self.gf_struct}>"


def _name_blocks(layout: BasisLayout, blocks):
    """Name blocks after whichever quantum numbers are constant within them.

    A block confined to spin-up is ``'up'``; one spanning both spins is
    ``'ud'``, matching the convention used for spin-orbit and Nambu problems.
    Constant orbital labels are appended, so a valley-resolved spinful model
    gives ``up_+``, ``up_-``, ``dn_+``, ``dn_-``.
    """
    names = []
    for n, block in enumerate(blocks):
        states = [s for s in layout.states() if s[0] in set(block)]
        parts = []
        if layout.has_spin:
            spins = {s[3] for s in states}
            parts.append({0: "up", 1: "dn"}[spins.pop()] if len(spins) == 1 else "ud")
        for name in layout.label_names:
            values = {layout.labels_of(layout.site_offset(s[1]) + s[2])[name] for s in states}
            if len(values) == 1:
                parts.append(str(values.pop()))
        names.append("_".join(parts) if parts else f"block{n}")

    if len(set(names)) != len(names):     # fall back to positional suffixes
        names = [f"{nm}_{i}" for i, nm in enumerate(names)]
    return names


def _connected_components(dim: int, coupled) -> list[list[int]]:
    """Union-find over a symmetric coupling predicate."""
    parent = list(range(dim))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for a, b in coupled:
        union(a, b)

    groups: dict[int, list[int]] = {}
    for i in range(dim):
        groups.setdefault(find(i), []).append(i)
    return [sorted(g) for _, g in sorted(groups.items())]


def build_block_structure(model, merge=(), tol: float = _TOL) -> BlockStructure:
    """Infer the block structure of ``model``. See the module docstring.

    Parameters
    ----------
    merge
        Extra index pairs (or an iterable of index groups) to force into the
        same block, for when the solution is expected to break a symmetry
        that ``H`` still has.
    """
    layout = model.layout
    dim = layout.dim

    coupled = []
    for t in model.hoppings.values():
        rows, cols = np.nonzero(np.abs(np.asarray(t)) > tol)
        coupled.extend(zip(rows.tolist(), cols.tolist()))

    # Nambu: never split the local Nambu-spin space -- see the module
    # docstring. Tying only same-spin particle/hole would still forbid
    # singlet pairing, which couples (up, particle) to (dn, hole).
    if layout.has_nambu:
        for site in range(layout.n_sites):
            for orbital in range(layout.orbitals_per_site[site]):
                local = [
                    layout.index(site, orbital, spin, nambu)
                    for spin in range(layout.n_spin)
                    for nambu in (0, 1)
                ]
                coupled.extend((local[0], other) for other in local[1:])

    for group in merge:
        group = list(group)
        coupled.extend((group[0], other) for other in group[1:])

    return BlockStructure(layout, _connected_components(dim, coupled))
