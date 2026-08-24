"""Plane-wave continuum source for the twisted-TMD three-band fit.

This is the two-layer continuum Hamiltonian used by Wang *et al.* and by the
Crepel--Millis parameter fit.  It intentionally contains only the pieces the
tight-binding bridge needs: converged eigenvalues of the three topmost valence
bands.  Wannier functions and interactions remain the job of a full continuum
workflow such as the user's ``ContinuumModel.py``.

The independent scan coordinates are explicit: ``potential_scale`` multiplies
the intralayer moire potential ``v``, while ``tunneling_scale`` multiplies the
interlayer tunneling ``w``.  Thus moire depth is ``|v| s_v / E_kin(theta)``
rather than an ambiguous common rescaling of all continuum harmonics.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

HBAR = 1.054571817e-34
ELECTRON_MASS = 9.1093837139e-31
ANGSTROM = 1e-10
JOULE_TO_MEV = 6.241509074e21


@dataclass(frozen=True)
class TMDContinuumParameters:
    """Parameters of the two-layer first-harmonic continuum model.

    Defaults are the large-scale-DFT MoTe2 fit of Wang *et al.* used for
    Fig. 3 of arXiv:2403.15546.  Energies are meV, ``a0`` is Angstrom,
    ``psi`` and twist angles are degrees, and ``effective_mass`` is in units
    of the bare electron mass.
    """

    effective_mass: float = 0.6
    a0: float = 3.52
    v: float = 20.8
    psi: float = 107.7
    w: float = -23.8

    @property
    def kinetic_prefactor(self) -> float:
        """Coefficient of ``theta_rad**2 * |q|**2 / 2``, in meV."""
        return (
            JOULE_TO_MEV
            * (HBAR / ANGSTROM) ** 2
            / (ELECTRON_MASS * self.effective_mass * self.a0**2)
        )

    def kinetic_energy(self, theta: float) -> float:
        """Characteristic ``E_kin=(hbar theta)^2/(2 m* a0^2)`` in meV."""
        theta = float(theta)
        if theta <= 0:
            raise ValueError("theta must be positive")
        return 0.5 * self.kinetic_prefactor * np.deg2rad(theta) ** 2

    def moire_depth(self, theta: float, potential_scale: float = 1.0) -> float:
        """Dimensionless ``|v| * potential_scale / E_kin(theta)``."""
        return abs(self.v) * float(potential_scale) / self.kinetic_energy(theta)


class TMDContinuumModel:
    """Truncated plane-wave representation of the two-layer continuum model.

    ``cutoff`` is a radius in units of the first moire reciprocal vector.  A
    value of four gives 55 plane waves per layer and is inexpensive enough for
    fitting.  Production scans should verify representative points at five or
    larger.
    """

    def __init__(
        self,
        parameters: TMDContinuumParameters | None = None,
        *,
        cutoff: float = 4.0,
    ):
        self.parameters = parameters or TMDContinuumParameters()
        self.cutoff = float(cutoff)
        if self.cutoff <= 1.0:
            raise ValueError("the plane-wave cutoff must be larger than one")

        self.reciprocal = (
            np.array([[np.sqrt(3) / 2, 3 / 2], [-np.sqrt(3) / 2, 3 / 2]])
            * 4
            * np.pi
            / 3
        )
        self.layer_k = np.array([[1 / 3, 1 / 3], [2 / 3, 2 / 3]])
        self.integer_g = self._plane_wave_basis()
        self.n_plane_waves = len(self.integer_g)
        self.dimension = 2 * self.n_plane_waves
        self._index = {tuple(g): i for i, g in enumerate(self.integer_g)}
        self._potential_unit, self._tunneling_unit = self._harmonic_matrices()

    def _plane_wave_basis(self):
        radius = self.cutoff * np.linalg.norm(self.reciprocal[0])
        extent = 2 * int(np.ceil(self.cutoff))
        kept = []
        for n1, n2 in product(range(-extent, extent + 1), repeat=2):
            if np.linalg.norm(np.array([n1, n2]) @ self.reciprocal) < radius:
                kept.append((n1, n2))
        return np.asarray(kept, dtype=int)

    def _add_directed_harmonic(self, matrix, shift, layer_out, layer_in, value):
        n = self.n_plane_waves
        shift = np.asarray(shift, dtype=int)
        for source, g in enumerate(self.integer_g):
            target = self._index.get(tuple(g + shift))
            if target is None:
                continue
            row = target + layer_out * n
            column = source + layer_in * n
            matrix[row, column] += value

    def _harmonic_matrices(self):
        dim = self.dimension
        potential = np.zeros((dim, dim), dtype=complex)
        tunneling = np.zeros((dim, dim), dtype=complex)
        phase = np.exp(1j * np.deg2rad(self.parameters.psi))

        for shift in ((1, -1), (0, 1), (-1, 0)):
            self._add_directed_harmonic(potential, shift, 0, 0, -phase)
            self._add_directed_harmonic(
                potential, shift, 1, 1, -phase.conjugate()
            )
        for shift in ((0, 0), (1, 0), (0, 1)):
            self._add_directed_harmonic(tunneling, shift, 1, 0, -1.0)

        potential += potential.conj().T
        tunneling += tunneling.conj().T
        return potential, tunneling

    @staticmethod
    def qutbzoo_to_continuum_k(kpts):
        """Convert qutbzoo reduced coordinates to the continuum basis."""
        kpts = np.atleast_2d(np.asarray(kpts, dtype=float))
        return np.column_stack([kpts[:, 0], kpts[:, 1] - kpts[:, 0]])

    def hamiltonian(
        self,
        k,
        *,
        theta: float,
        potential_scale: float = 1.0,
        tunneling_scale: float = 1.0,
        e_z: float = 0.0,
    ):
        """Positive-kinetic representation used by the continuum notebook."""
        if float(theta) <= 0:
            raise ValueError("theta must be positive")
        q = self.qutbzoo_to_continuum_k(k)[0]
        momenta = (q + self.integer_g) @ self.reciprocal
        kinetic_scale = (
            self.parameters.kinetic_prefactor * np.deg2rad(theta) ** 2
        )
        diagonal = []
        # These signs make e_z agree with (+e_z, -e_z) on (MX, XM) after
        # converting from this representation to valence-hole energy.
        for layer, sign in ((0, -1.0), (1, 1.0)):
            center = self.layer_k[layer] @ self.reciprocal
            energy = 0.5 * kinetic_scale * np.sum((momenta - center) ** 2, axis=1)
            diagonal.append(energy + sign * float(e_z))
        out = np.diag(np.concatenate(diagonal).astype(complex))
        out += (
            float(potential_scale)
            * self.parameters.v
            * self._potential_unit
        )
        out += (
            float(tunneling_scale)
            * self.parameters.w
            * self._tunneling_unit
        )
        return out

    def bands(
        self,
        kpts,
        *,
        theta: float,
        potential_scale: float = 1.0,
        tunneling_scale: float = 1.0,
        e_z: float = 0.0,
        n_bands: int = 3,
    ):
        """Top valence bands, returned from low to high hole energy."""
        return self.eigensystem(
            kpts,
            theta=theta,
            potential_scale=potential_scale,
            tunneling_scale=tunneling_scale,
            e_z=e_z,
            n_bands=n_bands,
        )[0]

    def eigensystem(
        self,
        kpts,
        *,
        theta: float,
        potential_scale: float = 1.0,
        tunneling_scale: float = 1.0,
        e_z: float = 0.0,
        n_bands: int = 3,
    ):
        """Top valence energies and plane-wave eigenvectors.

        Both outputs follow the tight-binding convention: bands run from low
        to high hole energy, and the last index of the vector array is the
        band index.  These eigenvectors allow topology to be checked in the
        continuum model instead of inferred from an energy-only fit.
        """
        if not 1 <= n_bands < self.dimension:
            raise ValueError("n_bands must lie between one and dimension-1")
        energies = []
        vectors = []
        for k in np.atleast_2d(np.asarray(kpts, dtype=float)):
            electron, vector = np.linalg.eigh(
                self.hamiltonian(
                    k,
                    theta=theta,
                    potential_scale=potential_scale,
                    tunneling_scale=tunneling_scale,
                    e_z=e_z,
                )
            )
            energies.append(-electron[:n_bands][::-1])
            vectors.append(vector[:, :n_bands][:, ::-1])
        return np.asarray(energies), np.asarray(vectors)

    def berry_flux(
        self,
        *,
        theta: float,
        potential_scale: float = 1.0,
        tunneling_scale: float = 1.0,
        e_z: float = 0.0,
        n_bands: int = 3,
        nk: int = 16,
    ):
        """Gauge-invariant plaquette Berry flux of individual valence bands.

        Unlike a periodic tight-binding basis, the truncated plane-wave basis
        is only approximately related at opposite Brillouin-zone boundaries.
        The mesh therefore includes both endpoints and integrates local
        plaquettes across one full zone, matching the continuum construction
        in ``ContinuumModel.py`` without imposing a false periodic sewing.

        Returns an array with shape ``(n_bands, nk, nk)`` in radians.
        """
        if int(nk) != nk or nk < 2:
            raise ValueError("nk must be an integer of at least two")
        nk = int(nk)
        grid = np.arange(nk + 1) / nk
        kpts = np.array(
            [(k1, k2, 0.0) for k1 in grid for k2 in grid], dtype=float
        )
        _, vectors = self.eigensystem(
            kpts,
            theta=theta,
            potential_scale=potential_scale,
            tunneling_scale=tunneling_scale,
            e_z=e_z,
            n_bands=n_bands,
        )
        vectors = vectors.reshape(nk + 1, nk + 1, self.dimension, n_bands)
        flux = np.empty((n_bands, nk, nk), dtype=float)

        def link(left, right):
            overlap = np.vdot(left, right)
            if abs(overlap) < 1e-12:
                raise ValueError(
                    "neighboring continuum eigenvectors have zero overlap; "
                    "increase nk or use a grouped-band topology calculation"
                )
            return overlap / abs(overlap)

        for band in range(n_bands):
            for i in range(nk):
                for j in range(nk):
                    v00 = vectors[i, j, :, band]
                    v10 = vectors[i + 1, j, :, band]
                    v11 = vectors[i + 1, j + 1, :, band]
                    v01 = vectors[i, j + 1, :, band]
                    loop = (
                        link(v00, v10)
                        * link(v10, v11)
                        * link(v11, v01)
                        * link(v01, v00)
                    )
                    flux[band, i, j] = np.angle(loop)
        return flux

    def chern_numbers(self, **berry_options):
        """Chern numbers of the selected continuum valence bands."""
        flux = self.berry_flux(**berry_options)
        return tuple(float(value) for value in flux.sum(axis=(1, 2)) / (2 * np.pi))


__all__ = ["TMDContinuumModel", "TMDContinuumParameters"]
