"""The basis layout: single source of truth for what each matrix index means.

Every transform (spinful, Nambu, spiral, supercell) extends a layout, and
every emitter (H(k), gf_struct, operators, obe shells) reads one. Nothing
else in the package is allowed to assume an index ordering.

Canonical ordering, slowest index to fastest::

    nambu > spin > site > orbital

so that

* the particle block is ``[:dim//2]`` and the hole block ``[dim//2:]``,
  which makes the anomalous sector a clean off-diagonal quadrant and lets
  a Nambu-aware density take the particle block by slicing;
* within a Nambu block the spin-up sector is the first half, matching
  TRIQS ``gf_struct = [('up', N), ('dn', N)]`` without a permutation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BasisLayout:
    """Describes the ordered single-particle basis of a model.

    Parameters
    ----------
    orbitals_per_site
        Number of orbitals on each site, in site order.
    has_spin
        If True the basis carries an explicit spin index (dimension x2).
    has_nambu
        If True the basis is Nambu-doubled (dimension x2). Requires
        ``has_spin``: the anomalous block is a 2x2 spin matrix in general
        (triplet / d-vector pairing), so the reduced 2-spinor is not a
        representation this package builds.
    """

    orbitals_per_site: tuple[int, ...]
    has_spin: bool = False
    has_nambu: bool = False

    def __post_init__(self):
        if not self.orbitals_per_site:
            raise ValueError("a layout needs at least one site")
        if any(n < 1 for n in self.orbitals_per_site):
            raise ValueError("every site needs at least one orbital")
        if self.has_nambu and not self.has_spin:
            raise ValueError(
                "Nambu doubling requires an explicit spin index: equal-spin "
                "(triplet) pairing has no slot in a spinless or reduced basis"
            )

    # -- sizes ----------------------------------------------------------

    @property
    def n_sites(self) -> int:
        return len(self.orbitals_per_site)

    @property
    def n_spin(self) -> int:
        return 2 if self.has_spin else 1

    @property
    def n_nambu(self) -> int:
        return 2 if self.has_nambu else 1

    @property
    def n_site_orbitals(self) -> int:
        """Dimension of the site-orbital sector alone (no spin, no Nambu)."""
        return sum(self.orbitals_per_site)

    @property
    def dim(self) -> int:
        """Full matrix dimension."""
        return self.n_nambu * self.n_spin * self.n_site_orbitals

    # -- indexing -------------------------------------------------------

    def site_offset(self, site: int) -> int:
        """Index of a site's first orbital within the site-orbital sector."""
        if not 0 <= site < self.n_sites:
            raise IndexError(f"site {site} out of range (n_sites={self.n_sites})")
        return sum(self.orbitals_per_site[:site])

    def index(self, site: int, orbital: int = 0, spin: int = 0, nambu: int = 0) -> int:
        """Matrix index of a basis state.

        ``spin`` is 0 (up) or 1 (down); ``nambu`` is 0 (particle) or
        1 (hole). Passing a nonzero value for an index the layout does not
        carry is an error rather than a silent zero.
        """
        if not 0 <= site < self.n_sites:
            raise IndexError(f"site {site} out of range (n_sites={self.n_sites})")
        if not 0 <= orbital < self.orbitals_per_site[site]:
            raise IndexError(
                f"orbital {orbital} out of range on site {site} "
                f"({self.orbitals_per_site[site]} orbitals)"
            )
        if not 0 <= spin < self.n_spin:
            raise IndexError(
                f"spin={spin} but this layout has_spin={self.has_spin}"
            )
        if not 0 <= nambu < self.n_nambu:
            raise IndexError(
                f"nambu={nambu} but this layout has_nambu={self.has_nambu}"
            )
        n_so = self.n_site_orbitals
        return (nambu * self.n_spin + spin) * n_so + self.site_offset(site) + orbital

    def states(self):
        """Yield ``(index, site, orbital, spin, nambu)`` in index order.

        Mainly for tests and for debugging a transform that reorders the
        basis -- it is the readable inverse of :meth:`index`.
        """
        for nambu in range(self.n_nambu):
            for spin in range(self.n_spin):
                for site, n_orb in enumerate(self.orbitals_per_site):
                    for orbital in range(n_orb):
                        yield (
                            self.index(site, orbital, spin, nambu),
                            site,
                            orbital,
                            spin,
                            nambu,
                        )

    # -- sector slices --------------------------------------------------

    @property
    def particle_slice(self) -> slice:
        """Slice selecting the particle sector (the whole basis if not Nambu).

        This is what a Nambu-aware density integrates: the full Nambu trace
        is identically the number of spin channels regardless of filling,
        so only the particle block carries the physical occupation.
        """
        half = self.dim // self.n_nambu
        return slice(0, half)

    @property
    def hole_slice(self) -> slice:
        half = self.dim // self.n_nambu
        return slice(self.dim - half, self.dim)

    def spin_slice(self, spin: int) -> slice:
        """Slice selecting one spin sector *within* a single Nambu block."""
        if not 0 <= spin < self.n_spin:
            raise IndexError(f"spin={spin} but has_spin={self.has_spin}")
        n_so = self.n_site_orbitals
        return slice(spin * n_so, (spin + 1) * n_so)

    # -- derived descriptors --------------------------------------------

    @property
    def spin_kind(self) -> str:
        """The ModEST/obe sigma-index kind implied by this layout.

        ``NonColinear`` covers both genuine spin mixing and the Nambu case,
        where spin is merged into the orbital index and sigma collapses to
        a single ``'ud'`` channel.
        """
        if self.has_nambu:
            return "NonColinear"
        return "Polarized" if self.has_spin else "NonPolarized"

    def with_spin(self) -> "BasisLayout":
        if self.has_spin:
            raise ValueError("layout already carries a spin index")
        return BasisLayout(self.orbitals_per_site, True, self.has_nambu)

    def with_nambu(self) -> "BasisLayout":
        if self.has_nambu:
            raise ValueError("layout is already Nambu-doubled")
        return BasisLayout(self.orbitals_per_site, self.has_spin, True)

    def __repr__(self) -> str:
        return (
            f"BasisLayout(dim={self.dim}, n_sites={self.n_sites}, "
            f"orbitals_per_site={self.orbitals_per_site}, "
            f"spin={self.has_spin}, nambu={self.has_nambu})"
        )
