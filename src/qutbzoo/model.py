"""The lattice model: real-space hoppings plus the basis layout that
explains them.

Bloch convention, used everywhere in this package::

    H(k) = sum_R  t(R) exp(2*pi*i * k . R)

with ``R`` an integer lattice translation and ``k`` in reduced (reciprocal
lattice) coordinates. This is the same convention as TRIQS ``TBLattice`` /
``TbHk``, so emitting to those is a relabelling with no gauge factor -- the
orbital positions do not enter the phase.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layout import BasisLayout

Displacement = tuple[int, int, int]


@dataclass
class LatticeModel:
    """A tight-binding model: lattice, sites, hoppings, basis layout.

    Parameters
    ----------
    units
        ``(3, 3)`` array whose *rows* are the lattice vectors. Directions
        beyond ``dimension`` are conventionally the cartesian unit vectors
        and are never used in a Bloch phase.
    site_positions
        ``(n_sites, 3)`` cartesian positions within the unit cell. Carried
        for geometry-aware work (neighbour rules, spiral phases, plotting);
        deliberately absent from :meth:`hk`.
    hoppings
        ``{(n1, n2, n3): matrix}`` with each matrix ``(dim, dim)`` in the
        layout's basis. Must satisfy ``t(-R) == t(R)^dagger``.
    layout
        The :class:`~qutbzoo.layout.BasisLayout` these matrices are written in.
    dimension
        Number of periodic directions (1, 2 or 3).
    """

    units: np.ndarray
    site_positions: np.ndarray
    hoppings: dict[Displacement, np.ndarray]
    layout: BasisLayout
    dimension: int
    name: str = field(default="", compare=False)
    # named high-symmetry points in reduced coordinates, for band paths.
    # Dropped by supercell(), where the zone folds and the names stop
    # meaning what they say; carried by spin/Nambu/spiral, which do not
    # change the Brillouin zone.
    high_symmetry: dict | None = field(default=None, compare=False)

    def __post_init__(self):
        self.units = np.asarray(self.units, dtype=float).reshape(3, 3)
        self.site_positions = np.asarray(self.site_positions, dtype=float).reshape(-1, 3)
        if self.site_positions.shape[0] != self.layout.n_sites:
            raise ValueError(
                f"{self.site_positions.shape[0]} site positions but the layout "
                f"has {self.layout.n_sites} sites"
            )
        if self.dimension not in (1, 2, 3):
            raise ValueError("dimension must be 1, 2 or 3")
        self.hoppings = {
            tuple(int(n) for n in R): np.asarray(m, dtype=complex)
            for R, m in self.hoppings.items()
        }
        d = self.layout.dim
        for R, m in self.hoppings.items():
            if len(R) != 3:
                raise ValueError(f"displacement {R} must have three components")
            if m.shape != (d, d):
                raise ValueError(
                    f"hopping matrix at {R} has shape {m.shape}, expected {(d, d)}"
                )
            if any(R[i] != 0 for i in range(self.dimension, 3)):
                raise ValueError(
                    f"displacement {R} is nonzero along a non-periodic direction "
                    f"(dimension={self.dimension})"
                )
        self.check_hermiticity()

    # -- validation -----------------------------------------------------

    def check_hermiticity(self, atol: float = 1e-12) -> None:
        """Verify ``t(-R) == t(R)^dagger``, which makes ``H(k)`` Hermitian.

        Checked at construction: a violated pair produces an H(k) that is
        silently non-Hermitian, and every downstream consumer -- eigenvalues,
        Green's functions, a solver -- would accept it without complaint.
        """
        for R, m in self.hoppings.items():
            minus = tuple(-n for n in R)
            partner = self.hoppings.get(minus)
            if partner is None:
                if np.max(np.abs(m)) > atol:
                    raise ValueError(
                        f"hopping at {R} has no counterpart at {minus}; "
                        "H(k) would not be Hermitian"
                    )
                continue
            if not np.allclose(partner, m.conj().T, atol=atol):
                raise ValueError(
                    f"hoppings at {R} and {minus} are not Hermitian conjugates "
                    f"(max deviation {np.max(np.abs(partner - m.conj().T)):.3e})"
                )

    # -- Bloch ----------------------------------------------------------

    def hk(self, k) -> np.ndarray:
        """Bloch Hamiltonian at reduced momentum ``k``.

        ``k`` may have ``dimension`` or 3 components; missing ones are zero.
        """
        k = np.asarray(k, dtype=float).ravel()
        if k.size < 3:
            k = np.concatenate([k, np.zeros(3 - k.size)])
        out = np.zeros((self.layout.dim, self.layout.dim), dtype=complex)
        for R, m in self.hoppings.items():
            out += m * np.exp(2j * np.pi * np.dot(k, R))
        return out

    def hk_many(self, kpts) -> np.ndarray:
        """``H(k)`` for an array of k-points, shape ``(nk, dim, dim)``."""
        kpts = np.atleast_2d(np.asarray(kpts, dtype=float))
        if kpts.shape[1] < 3:
            pad = np.zeros((kpts.shape[0], 3 - kpts.shape[1]))
            kpts = np.hstack([kpts, pad])
        Rs = np.array(list(self.hoppings.keys()), dtype=float)
        ms = np.array(list(self.hoppings.values()), dtype=complex)
        phases = np.exp(2j * np.pi * kpts @ Rs.T)      # (nk, nR)
        return np.einsum("kr,rij->kij", phases, ms)

    def bands(self, kpts) -> np.ndarray:
        """Eigenvalues along a list of k-points, shape ``(nk, dim)``."""
        return np.linalg.eigvalsh(self.hk_many(kpts))

    # -- construction helpers -------------------------------------------

    def add_hopping(self, R: Displacement, matrix) -> "LatticeModel":
        """Add ``matrix`` to the hopping at ``R`` *and* its conjugate at -R.

        Returns a new model; the receiver is not modified.
        """
        R = tuple(int(n) for n in R)
        matrix = np.asarray(matrix, dtype=complex)
        new = {k: v.copy() for k, v in self.hoppings.items()}
        minus = tuple(-n for n in R)
        new[R] = new.get(R, np.zeros_like(matrix)) + matrix
        if minus != R:
            new[minus] = new.get(minus, np.zeros_like(matrix)) + matrix.conj().T
        elif not np.allclose(matrix, matrix.conj().T):
            raise ValueError("an on-site (R=0) term must be Hermitian")
        return self._replace(hoppings=new)

    def add_onsite(self, matrix) -> "LatticeModel":
        return self.add_hopping((0, 0, 0), matrix)

    def add_hoppings(self, hoppings) -> "LatticeModel":
        """Add a whole ``{R: matrix}`` dict, taking it exactly as given.

        The difference from calling :meth:`add_hopping` per entry is that
        nothing is conjugated in: a dict that already lists both ``+R`` and
        ``-R`` -- which is what :meth:`qutbzoo.interaction.DensityDensity.hartree_fock`
        returns -- would otherwise be counted twice. Hermiticity is checked on
        construction, so an inconsistent dict is rejected rather than absorbed.
        """
        new = {k: v.copy() for k, v in self.hoppings.items()}
        for R, m in hoppings.items():
            R = tuple(int(n) for n in R)
            m = np.asarray(m, dtype=complex)
            new[R] = new.get(R, np.zeros_like(m)) + m
        return self._replace(hoppings=new)

    # -- transforms -----------------------------------------------------

    def supercell(self, *spec) -> "LatticeModel":
        """Re-express the model on a supercell.

        ``m.supercell(2, 2)`` for a diagonal cell, or
        ``m.supercell([[2, 1], [-1, 1]])`` for a general (possibly
        non-orthogonal) one -- the rows are the supercell vectors in units
        of the primitive lattice vectors, and ``|det|`` is the number of
        primitive cells absorbed.
        """
        from .supercell import build_supercell

        return build_supercell(self, spec)

    def to_spinful(self) -> "LatticeModel":
        """Add an explicit, initially degenerate spin index."""
        from .spin import build_spinful

        return build_spinful(self)

    def add_zeeman(self, field) -> "LatticeModel":
        """Add a uniform ``b . sigma`` term. See :func:`qutbzoo.spin.add_zeeman`."""
        from .spin import add_zeeman

        return add_zeeman(self, field)

    # -- emitters -------------------------------------------------------

    def block_structure(self, merge=(), tol=1e-10):
        """Infer the solver block structure. See :mod:`qutbzoo.blocks`."""
        from .blocks import build_block_structure

        return build_block_structure(self, merge=merge, tol=tol)

    def gf_struct(self, **kwargs):
        """TRIQS ``gf_struct`` for this model's inferred blocking."""
        return self.block_structure(**kwargs).gf_struct

    def gloc(self, mesh, **kwargs):
        """Local Green's function as a TRIQS ``BlockGf``. See :mod:`qutbzoo.greens`."""
        from .greens import gloc

        return gloc(self, mesh, **kwargs)

    def density(self, mesh, **kwargs):
        """Physical electron density per unit cell (particle block in Nambu)."""
        from .greens import density

        return density(self, mesh, **kwargs)

    def find_mu(self, target_density, mesh, **kwargs):
        """Chemical potential reproducing ``target_density``; returns ``(mu, n)``."""
        from .greens import find_mu

        return find_mu(self, target_density, mesh, **kwargs)

    def total_energy(self, mesh, sigma, **kwargs):
        """Galitskii-Migdal energy; returns ``(E_total, E_kin, E_pot)``."""
        from .energy import total_energy

        return total_energy(self, mesh, sigma, **kwargs)

    def unfold(self, spec, kpts):
        """Unfolded spectral weight at primitive momenta. See :mod:`qutbzoo.unfold`."""
        from .unfold import unfold

        return unfold(self, spec, kpts)

    def unfolded_spectral_function(self, spec, kpts, omega, **kwargs):
        """Broadened ``A(k, omega)`` from :func:`qutbzoo.unfold.unfold`."""
        from .unfold import unfolded_spectral_function

        return unfolded_spectral_function(self, spec, kpts, omega, **kwargs)

    def to_tb_lattice(self):
        """A TRIQS ``TBLattice``. See :mod:`qutbzoo.emit`."""
        from .emit import to_tb_lattice

        return to_tb_lattice(self)

    # -- measurement ----------------------------------------------------

    def density_matrix(self, G, **kwargs):
        """Dense density matrix in the model basis. See :mod:`qutbzoo.measure`."""
        from .measure import density_matrix

        return density_matrix(self, G, **kwargs)

    def density_matrices(self, mesh, displacements, **kwargs):
        """``{R: rho(R)}`` at finite displacement. See :mod:`qutbzoo.greens`."""
        from .greens import density_matrices

        return density_matrices(self, mesh, displacements, **kwargs)

    def occupation(self, G, **kwargs):
        """Electron occupation of the selected states, per unit cell."""
        from .measure import occupation

        return occupation(self, G, **kwargs)

    def magnetization(self, G, **kwargs):
        """``(<sigma_x>, <sigma_y>, <sigma_z>)`` of the selected states."""
        from .measure import magnetization

        return magnetization(self, G, **kwargs)

    def anomalous(self, G, **kwargs):
        """The particle-hole block of the density matrix, ``<c c>``."""
        from .measure import anomalous

        return anomalous(self, G, **kwargs)

    def observable(self, name, **where):
        """A one-body observable as a dense matrix. See :func:`qutbzoo.measure.operator`."""
        from .measure import operator

        return operator(self.layout, name, **where)

    def expectation(self, G, A, **kwargs):
        """``Tr[A rho]`` for a dense operator in the model basis."""
        from .measure import expectation

        return expectation(self, G, A, **kwargs)

    # -- visualisation --------------------------------------------------

    def plot_bands(self, **kwargs):
        """Band structure along a high-symmetry path. See :mod:`qutbzoo.plot`."""
        from .plot import plot_bands

        return plot_bands(self, **kwargs)

    def plot_fermi_surface(self, **kwargs):
        from .plot import plot_fermi_surface

        return plot_fermi_surface(self, **kwargs)

    def plot_dos(self, **kwargs):
        from .plot import plot_dos

        return plot_dos(self, **kwargs)

    def plot_lattice(self, **kwargs):
        from .plot import plot_lattice

        return plot_lattice(self, **kwargs)

    def plot_pairing(self, **kwargs):
        from .plot import plot_pairing

        return plot_pairing(self, **kwargs)

    def to_ek(self, nk, **kwargs):
        """``H(k)`` on a ``MeshBrZone`` as a ``Gf``. See :mod:`qutbzoo.emit`."""
        from .emit import to_ek

        return to_ek(self, nk, **kwargs)

    def bond_pairing(self, amplitudes, **kwargs):
        """Turn cartesian bond vectors into a ``singlet=`` displacement map.

        See :func:`qutbzoo.pairing.bond_pairing` -- this exists because a
        displacement key means a *supercell* vector after ``supercell()``.
        """
        from .pairing import bond_pairing

        return bond_pairing(self, amplitudes, **kwargs)

    def reduced_nambu(self, singlet=None) -> "LatticeModel":
        """Nambu-double into the solver-ready ``(c_up, c_dn^dag)`` spinor.

        See :func:`qutbzoo.pairing.build_reduced_nambu`.
        """
        from .pairing import build_reduced_nambu

        return build_reduced_nambu(self, singlet=singlet)

    def spiral(self, q) -> "LatticeModel":
        """Rotate into the frame of a spin spiral. See :mod:`qutbzoo.spiral`."""
        from .spiral import build_spiral

        return build_spiral(self, q)

    def nambu(self, singlet=None, triplet=None, d_vector=(0.0, 0.0, 1.0)) -> "LatticeModel":
        """Nambu-double the model. See :func:`qutbzoo.pairing.build_nambu`."""
        from .pairing import build_nambu

        return build_nambu(self, singlet=singlet, triplet=triplet, d_vector=d_vector)

    def _replace(self, **kw) -> "LatticeModel":
        base = dict(
            units=self.units,
            site_positions=self.site_positions,
            hoppings={k: v.copy() for k, v in self.hoppings.items()},
            layout=self.layout,
            dimension=self.dimension,
            name=self.name,
            high_symmetry=self.high_symmetry,
        )
        base.update(kw)
        return LatticeModel(**base)

    def __repr__(self) -> str:
        label = f"{self.name} " if self.name else ""
        return (
            f"<LatticeModel {label}dim={self.dimension} "
            f"n_R={len(self.hoppings)} {self.layout!r}>"
        )
