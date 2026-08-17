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

Orbitals may additionally carry **labels**: named quantum numbers such as
valley or sublattice. Encoding a flavour like ``(orbital, valley)`` purely as
a larger ``orbitals_per_site`` gets the arithmetic right but throws away the
meaning, and then nothing downstream can answer "which index is valley +?" --
which is what a valley operator, a valley-blocked ``gf_struct`` and a
multi-flavour interaction all need. Labels keep that answerable.
"""

from __future__ import annotations

from dataclasses import dataclass

SPIN_ALIASES = {"up": 0, "dn": 1, "down": 1, 0: 0, 1: 1}
NAMBU_ALIASES = {"particle": 0, "hole": 1, "e": 0, "h": 1, 0: 0, 1: 1}


def _normalize_labels(labels, n_site_orbitals):
    """Freeze per-orbital label mappings into a hashable, ordered form."""
    if labels is None:
        return None
    labels = list(labels)
    if len(labels) != n_site_orbitals:
        raise ValueError(
            f"got {len(labels)} orbital label sets for {n_site_orbitals} "
            "site-orbitals; labels are given flat, one per site-orbital"
        )
    frozen = []
    for entry in labels:
        items = tuple(sorted((str(k), v) for k, v in dict(entry).items()))
        for name, _ in items:
            if name in ("spin", "nambu", "site"):
                raise ValueError(
                    f"'{name}' is a built-in axis, not an orbital label; "
                    "select() already understands it"
                )
        frozen.append(items)
    return tuple(frozen)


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
        If True the basis is Nambu-doubled (dimension x2). Two forms exist,
        distinguished by whether a spin axis is present as well:

        * **full**, with ``has_spin``: the spinor is
          ``(c_up, c_dn, c_up^dag, c_dn^dag)`` and the anomalous block is a
          full 2x2 spin matrix, so triplet and spin-orbit pairing fit. This
          is the right basis for the lattice side.
        * **reduced**, without ``has_spin``: the spinor is
          ``(c_up, c_dn^dag)``, spin absorbed into the Nambu index. It can
          only express spin-conserving singlet pairing -- equal-spin pairing
          has no slot -- but it is not redundant, which is what an impurity
          solver requires: the full spinor describes two physical states with
          four operators, so its BdG spectrum is doubled.
    orbital_labels
        Optional named quantum numbers, one mapping per *site-orbital* in
        index order (so ``sum(orbitals_per_site)`` entries, flat across
        sites). For instance the eight f flavours of a topological
        heavy-fermion model are four site-orbitals labelled
        ``{"orb": "A", "valley": "+"}`` and so on, times the spin axis.
        The names ``spin``, ``nambu`` and ``site`` are reserved -- those are
        axes of the layout itself, and :meth:`select` already accepts them.
    """

    orbitals_per_site: tuple[int, ...]
    has_spin: bool = False
    has_nambu: bool = False
    orbital_labels: tuple | None = None

    def __post_init__(self):
        if not self.orbitals_per_site:
            raise ValueError("a layout needs at least one site")
        if any(n < 1 for n in self.orbitals_per_site):
            raise ValueError("every site needs at least one orbital")
        object.__setattr__(
            self,
            "orbitals_per_site",
            tuple(int(n) for n in self.orbitals_per_site),
        )
        object.__setattr__(
            self,
            "orbital_labels",
            _normalize_labels(self.orbital_labels, sum(self.orbitals_per_site)),
        )

    # -- sizes ----------------------------------------------------------

    @property
    def n_sites(self) -> int:
        return len(self.orbitals_per_site)

    @property
    def nambu_is_reduced(self) -> bool:
        """True for the ``(c_up, c_dn^dag)`` spinor: Nambu, no spin axis."""
        return self.has_nambu and not self.has_spin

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
        return BasisLayout(
            self.orbitals_per_site, True, self.has_nambu, self.orbital_labels
        )

    def with_nambu(self) -> "BasisLayout":
        if self.has_nambu:
            raise ValueError("layout is already Nambu-doubled")
        return BasisLayout(
            self.orbitals_per_site, self.has_spin, True, self.orbital_labels
        )

    # -- labels ---------------------------------------------------------

    @property
    def label_names(self) -> tuple[str, ...]:
        """Every orbital-label name in use, sorted."""
        if not self.orbital_labels:
            return ()
        return tuple(sorted({name for e in self.orbital_labels for name, _ in e}))

    def labels_of(self, site_orbital: int) -> dict:
        """Labels of a site-orbital, by its index in the site-orbital sector."""
        if not self.orbital_labels:
            return {}
        return dict(self.orbital_labels[site_orbital])

    def label_values(self, name: str) -> tuple:
        """Distinct values a label takes, sorted -- i.e. the flavours."""
        self._check_label_names([name])
        return tuple(sorted({dict(e).get(name) for e in self.orbital_labels}))

    def _check_label_names(self, names) -> None:
        """Reject unknown label names rather than silently matching nothing.

        A typo would otherwise return an empty selection, which reads as
        "no such states" instead of "no such label".
        """
        known = set(self.label_names)
        unknown = [n for n in names if n not in known]
        if unknown:
            raise KeyError(
                f"unknown orbital label(s) {unknown}; this layout defines "
                f"{sorted(known) or 'none'}"
            )

    def select(self, **quantum_numbers) -> list[int]:
        """Matrix indices matching the given quantum numbers.

        Accepts the built-in axes ``site``, ``spin`` (``0/1`` or
        ``'up'/'dn'``) and ``nambu`` (``0/1`` or ``'particle'/'hole'``)
        alongside any orbital label. Omitted axes are unconstrained::

            layout.select(valley="+", spin="up")
        """
        site = quantum_numbers.pop("site", None)
        spin = quantum_numbers.pop("spin", None)
        nambu = quantum_numbers.pop("nambu", None)
        if spin is not None:
            spin = SPIN_ALIASES[spin]
        if nambu is not None:
            nambu = NAMBU_ALIASES[nambu]
        if quantum_numbers:
            self._check_label_names(quantum_numbers)

        out = []
        for idx, s, orbital, sp, nb in self.states():
            if site is not None and s != site:
                continue
            if spin is not None and sp != spin:
                continue
            if nambu is not None and nb != nambu:
                continue
            labels = self.labels_of(self.site_offset(s) + orbital)
            if all(labels.get(k) == v for k, v in quantum_numbers.items()):
                out.append(idx)
        return sorted(out)

    def __repr__(self) -> str:
        return (
            f"BasisLayout(dim={self.dim}, n_sites={self.n_sites}, "
            f"orbitals_per_site={self.orbitals_per_site}, "
            f"spin={self.has_spin}, nambu={self.has_nambu})"
        )
