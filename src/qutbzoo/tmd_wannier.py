"""Continuum-to-Wannier models and projected Coulomb interactions for tWSe2.

This module is the bridge between the two-layer continuum Hamiltonian and a
three-site qutbzoo model suitable for multisublattice DMFT.  It follows the
projection used in ``Moire2TRIQS/ContinuumModel.py``: three Gaussian trial
states (MM, XM and MX) are projected into a small set of continuum bands and
orthonormalised by the polar decomposition.  No six-parameter tight-binding
fit is made; the complete Fourier transform on the chosen k mesh is retained.

All public tight-binding and interaction energies are in **eV**.  Continuum
parameters and ``e_z`` are in meV.  Coulomb matrix elements are stored for
epsilon=1, so scanning a dielectric constant only rescales them by 1/epsilon
and never requires rebuilding the Wannier functions.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from itertools import product
from pathlib import Path

import numpy as np

from .interaction import DensityDensity
from .layout import BasisLayout
from .model import LatticeModel
from .tmd import time_reversal_residual
from .tmd_continuum import TMDContinuumModel, TMDContinuumParameters


WSE2_PARAMETERS = TMDContinuumParameters(
    effective_mass=0.39,
    a0=3.320,
    v=9.0,
    psi=-128.0,
    w=-18.0,
)

# Native convention of the continuum code: a1.a2 < 0 and g1.g2 > 0.
WSE2_UNITS = np.array([
    [np.sqrt(3.0) / 2.0, 0.5, 0.0],
    [-np.sqrt(3.0) / 2.0, 0.5, 0.0],
    [0.0, 0.0, 1.0],
])
WSE2_SITE_FRACTIONS = np.array([
    [0.0, 0.0, 0.0],       # MM / triangular (T)
    [2 / 3, 1 / 3, 0.0],   # XM / honeycomb (H1), bottom layer
    [1 / 3, 2 / 3, 0.0],   # MX / honeycomb (H2), top layer
])
WSE2_SITE_POSITIONS = WSE2_SITE_FRACTIONS @ WSE2_UNITS
WSE2_KAPPA_PLUS = np.array([2 / 3, -1 / 3, 0.0])
WSE2_KAPPA_MINUS = -WSE2_KAPPA_PLUS

_E_CHARGE = 1.602176634e-19
_EPSILON_0 = 8.8541878128e-12
_ANGSTROM = 1e-10
_JOULE_TO_EV = 6.241509074e18


def wse2_continuum(*, cutoff=5.0) -> TMDContinuumModel:
    """The continuum model used by the user's tWSe2 workflow."""
    return TMDContinuumModel(WSE2_PARAMETERS, cutoff=cutoff)


def kappa_for_ez(e_z: float) -> np.ndarray:
    """Physical IVC-AFM chirality in the native continuum convention.

    Positive displacement field uses kappa_- as in the supplied derivation;
    negative field uses its time-reversed partner.  At exactly zero the two
    are degenerate and kappa_- is returned as a deterministic default.
    """
    return WSE2_KAPPA_MINUS.copy() if float(e_z) >= 0 else WSE2_KAPPA_PLUS.copy()


def ivc_momentum_shift(model: LatticeModel, q) -> LatticeModel:
    r"""Move a one-Q transverse/IVC order to Gamma without a supercell.

    For q in reduced reciprocal coordinates this applies

    ``t_up(R) -> exp(+i pi q.R) t_up(R)`` and
    ``t_dn(R) -> exp(-i pi q.R) t_dn(R)``.

    The phase depends on the *cell translation R only*, not on the orbital
    position inside the cell.  This is the Wannier transformation in the
    user's derivation, ``|w_Ras>' = exp[-i s Q.R/2] |w_Ras>``.  It is
    intentionally distinct from :meth:`LatticeModel.spiral`, which rotates a
    real-space spin texture and consequently includes intra-cell positions.
    Density-density interactions are invariant and need no transformation.
    """
    layout = model.layout
    if not layout.has_spin or layout.has_nambu:
        raise ValueError("the IVC momentum shift needs a normal spinful model")
    n = layout.n_site_orbitals
    q = np.pad(np.asarray(q, dtype=float).ravel(), (0, max(0, 3 - np.size(q))))[:3]
    shifted = {}
    for R, hopping in model.hoppings.items():
        if np.max(np.abs(hopping[:n, n:])) > 1e-12 or np.max(np.abs(hopping[n:, :n])) > 1e-12:
            raise ValueError("apply the IVC shift before adding transverse spin mixing")
        phase = np.exp(1j * np.pi * np.dot(q, R))
        out = hopping.copy()
        out[:n, :n] *= phase
        out[n:, n:] *= phase.conjugate()
        shifted[R] = out
    return model._replace(hoppings=shifted, name=f"{model.name}_ivc_shift")


def _layout(spinful=True):
    labels = [
        {"stacking": "MM", "sublattice": "T", "layer": "mixed", "wannier": "T"},
        {"stacking": "XM", "sublattice": "H", "layer": "bottom", "wannier": "H1"},
        {"stacking": "MX", "sublattice": "H", "layer": "top", "wannier": "H2"},
    ]
    return BasisLayout((1, 1, 1), has_spin=spinful, orbital_labels=labels)


def _spinful_model(hoppings, *, name):
    full = {}
    for R, t in hoppings.items():
        block = np.zeros((6, 6), dtype=complex)
        block[:3, :3] = t
        block[3:, 3:] = t.conjugate()
        full[R] = block
    return LatticeModel(
        units=WSE2_UNITS,
        site_positions=WSE2_SITE_POSITIONS,
        hoppings=full,
        layout=_layout(True),
        dimension=2,
        name=name,
        high_symmetry={
            "G": (0.0, 0.0, 0.0),
            "M": (0.5, 0.0, 0.0),
            "K+": tuple(WSE2_KAPPA_PLUS),
            "K-": tuple(WSE2_KAPPA_MINUS),
        },
    )


def _spinless_model(hoppings, *, name):
    return LatticeModel(
        units=WSE2_UNITS,
        site_positions=WSE2_SITE_POSITIONS,
        hoppings=hoppings,
        layout=_layout(False),
        dimension=2,
        name=name,
        high_symmetry={"G": (0.0, 0.0, 0.0), "M": (0.5, 0.0, 0.0),
                       "K+": tuple(WSE2_KAPPA_PLUS), "K-": tuple(WSE2_KAPPA_MINUS)},
    )


def _c3_spectral_residual(model, k=(0.173, -0.291, 0.0)):
    """C3 spectral check in the native 120-degree real-space basis."""
    real = WSE2_UNITS[:2, :2]
    reciprocal = 2 * np.pi * np.linalg.inv(real).T
    rotation = np.array([[-0.5, -np.sqrt(3) / 2],
                         [np.sqrt(3) / 2, -0.5]])
    reduced = np.asarray(k, dtype=float)[:2]
    cartesian = reduced @ reciprocal
    rotated = (cartesian @ rotation.T) @ np.linalg.inv(reciprocal)
    return float(np.max(np.abs(
        model.bands([np.r_[reduced, 0.0]])[0]
        - model.bands([np.r_[rotated, 0.0]])[0]
    )))


@dataclass
class WSe2ModelBundle:
    """A spinful tight-binding model and epsilon=1 Coulomb matrix elements."""

    model: LatticeModel
    theta: float
    e_z: float
    onsite_epsilon1: np.ndarray
    interaction_Rs: np.ndarray
    interaction_epsilon1: np.ndarray
    metadata: dict

    @property
    def onsite_u(self) -> np.ndarray:
        """Projected intra-Wannier Hubbard U_i at epsilon=1, in eV."""
        return np.asarray(self.onsite_epsilon1, dtype=float).copy()

    def local_interaction(self, epsilon: float) -> DensityDensity:
        """The three onsite U_i/epsilon terms to be solved dynamically."""
        epsilon = float(epsilon)
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        interaction = DensityDensity(self.model.layout)
        for site, value in enumerate(self.onsite_u / epsilon):
            interaction = interaction.hubbard(float(value), site=site)
        return interaction.check()

    def nearest_neighbor_bonds(self, epsilon: float = 1.0):
        """Unique ``(i, j, R, V_ij(R)/epsilon)`` coloured-lattice NN bonds."""
        epsilon = float(epsilon)
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        lookup = {tuple(R): V for R, V in zip(self.interaction_Rs, self.interaction_epsilon1)}
        nearest = 1 / np.sqrt(3.0)
        bonds = []
        for i, j in product(range(3), repeat=2):
            for n1, n2 in product(range(-1, 2), repeat=2):
                R = (n1, n2, 0)
                displacement = WSE2_SITE_POSITIONS[j] + np.asarray(R) @ WSE2_UNITS - WSE2_SITE_POSITIONS[i]
                if not np.isclose(np.linalg.norm(displacement), nearest, atol=1e-10):
                    continue
                partner = (j, i, -n1, -n2)
                key = (i, j, n1, n2)
                if key > partner:  # one representative of (i,j,R) <-> (j,i,-R)
                    continue
                if R not in lookup:
                    raise ValueError(f"interaction grid does not contain nearest-neighbour R={R}")
                bonds.append((i, j, R, float(lookup[R][i, j] / epsilon)))
        return bonds

    def nearest_neighbor_interaction(self, epsilon: float) -> DensityDensity:
        """Nearest-neighbour V in qutbzoo form, intended for Hartree only."""
        interaction = DensityDensity(self.model.layout)
        for i, j, R, value in self.nearest_neighbor_bonds(epsilon):
            interaction = interaction.between(
                value,
                self.model.layout.select(site=i),
                self.model.layout.select(site=j),
                R=R,
            )
        return interaction.check()

    def save(self, path):
        """Save a portable NumPy archive (no TRIQS/HDF5 dependency)."""
        path = Path(path)
        Rs = np.asarray(sorted(self.model.hoppings), dtype=int)
        hoppings = np.asarray([self.model.hoppings[tuple(R)] for R in Rs])
        np.savez_compressed(
            path,
            theta=float(self.theta),
            e_z=float(self.e_z),
            hopping_Rs=Rs,
            hoppings=hoppings,
            onsite_epsilon1=np.asarray(self.onsite_epsilon1, dtype=float),
            interaction_Rs=np.asarray(self.interaction_Rs, dtype=int),
            interaction_epsilon1=np.asarray(self.interaction_epsilon1, dtype=float),
            metadata=json.dumps(self.metadata, sort_keys=True),
        )

    @classmethod
    def load(cls, path):
        """Load an archive written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as archive:
            theta = float(archive["theta"])
            e_z = float(archive["e_z"])
            hoppings = {
                tuple(int(x) for x in R): t
                for R, t in zip(archive["hopping_Rs"], archive["hoppings"])
            }
            model = LatticeModel(
                units=WSE2_UNITS,
                site_positions=WSE2_SITE_POSITIONS,
                hoppings=hoppings,
                layout=_layout(True),
                dimension=2,
                name=f"twse2_theta{theta:g}_Ez{e_z:g}",
                high_symmetry={"G": (0.0, 0.0, 0.0), "M": (0.5, 0.0, 0.0),
                               "K+": tuple(WSE2_KAPPA_PLUS), "K-": tuple(WSE2_KAPPA_MINUS)},
            )
            metadata = json.loads(str(archive["metadata"]))
            interaction_Rs = archive["interaction_Rs"].copy()
            interaction = archive["interaction_epsilon1"].copy()
            if "onsite_epsilon1" in archive:
                onsite = archive["onsite_epsilon1"].copy()
            else:  # archives from the first development version
                i0 = np.flatnonzero(np.all(interaction_Rs == 0, axis=1))[0]
                onsite = np.diag(interaction[i0]).copy()
            return cls(model, theta, e_z, onsite, interaction_Rs, interaction, metadata)


def _native_hamiltonian(continuum, q, *, theta, e_z):
    """Continuum H at native reduced q; physical Ez matches tb_gen.py."""
    q = np.asarray(q, dtype=float)
    # TMDContinuumModel uses the 60-degree qutbzoo basis and the opposite Ez
    # sign internally.  k=(q1,q1+q2) maps back to native q=(q1,q2).
    return continuum.hamiltonian([q[0], q[0] + q[1], 0.0], theta=theta, e_z=-e_z)


def _gaussian_projection(continuum, *, theta, e_z, nk, n_bands,
                         widths, energy_weight):
    reciprocal = continuum.reciprocal
    det = np.linalg.det(reciprocal)
    ainv = np.array([
        [np.dot(reciprocal[1], reciprocal[1]), np.dot(reciprocal[0], reciprocal[1])],
        [np.dot(reciprocal[0], reciprocal[1]), np.dot(reciprocal[0], reciprocal[0])],
    ]) / det
    centers = WSE2_SITE_FRACTIONS[:, :2]
    layer_vectors = np.array([[1.0, -1.0], [0.0, 1.0], [1.0, 0.0]], dtype=complex)
    layer_vectors[0] /= np.sqrt(2.0)
    layer_weights = np.vstack([
        np.kron(np.conjugate(v), np.ones(continuum.n_plane_waves))
        for v in layer_vectors
    ]).T

    energies = np.empty((nk, nk, n_bands))
    transforms = np.empty((nk, nk, n_bands, 3), dtype=complex)
    wannier_vectors = np.empty((nk, nk, 3, continuum.dimension), dtype=complex)
    h_wannier = np.empty((nk, nk, 3, 3), dtype=complex)

    for i, j in product(range(nk), repeat=2):
        q = np.array([i / nk, j / nk])
        eigenvalues, eigenvectors = np.linalg.eigh(
            _native_hamiltonian(continuum, q, theta=theta, e_z=e_z)
        )
        eigenvalues = eigenvalues[:n_bands]
        band_rows = eigenvectors[:, :n_bands].T
        overlap_pw = np.empty((continuum.dimension, 3), dtype=complex)
        for ig, g in enumerate(continuum.integer_g):
            for layer in range(2):
                reduced = q + g - continuum.layer_k[layer]
                k = 2 * np.pi * reduced
                exponent = k @ ainv @ k
                overlap_pw[ig + layer * continuum.n_plane_waves] = (
                    np.exp(-0.5 * widths**2 * exponent - 1j * k @ centers.T)
                )
        overlap = band_rows @ (layer_weights * overlap_pw)
        if energy_weight is not None:
            weights = np.exp(-np.abs((eigenvalues - eigenvalues.min()) / energy_weight))
            overlap = np.diag(weights) @ overlap
        u, _, vh = np.linalg.svd(overlap.conjugate(), full_matrices=False)
        transform = u @ vh
        energies[i, j] = eigenvalues
        transforms[i, j] = transform
        wannier_vectors[i, j] = transform.T @ band_rows
        h_wannier[i, j] = transform.conjugate().T @ np.diag(eigenvalues) @ transform
    return energies, transforms, wannier_vectors, h_wannier


def _fourier_hoppings(hk, *, energy_scale=1e-3, tol=1e-12):
    nk = hk.shape[0]
    nmax = nk // 2 - 1
    if nmax < 1:
        raise ValueError("nk must be at least four")
    hoppings = {}
    for n1, n2 in product(range(-nmax, nmax + 1), repeat=2):
        phase1 = np.exp(-2j * np.pi * np.arange(nk) * n1 / nk)
        phase2 = np.exp(-2j * np.pi * np.arange(nk) * n2 / nk)
        value = np.einsum("i,j,ijab->ab", phase1, phase2, hk) / nk**2
        value *= energy_scale
        if np.max(np.abs(value)) > tol:
            hoppings[(n1, n2, 0)] = value

    # Truncating the torus before its periodic images can leave roundoff-level
    # mismatch.  Symmetrise every retained +/-R pair before LatticeModel's
    # strict hermiticity check.
    all_R = set(hoppings)
    all_R.update(tuple(-x for x in R) for R in hoppings)
    hermitian = {}
    for R in all_R:
        minus = tuple(-x for x in R)
        a = hoppings.get(R, np.zeros((3, 3), complex))
        b = hoppings.get(minus, np.zeros((3, 3), complex)).conjugate().T
        value = 0.5 * (a + b)
        if np.max(np.abs(value)) > tol:
            hermitian[R] = value
    return hermitian


def _wannier_densities(continuum, vectors, *, n_real, extent):
    nk = vectors.shape[0]
    axis = np.linspace(-extent, extent, n_real, endpoint=True)
    x, y = np.meshgrid(axis, axis)
    wave = np.zeros((3, 2, n_real, n_real), dtype=complex)

    layer_phase = np.empty((nk, nk, 2, n_real, n_real), dtype=complex)
    for i, j, layer in product(range(nk), range(nk), range(2)):
        q = np.array([i / nk, j / nk])
        momentum = (q - continuum.layer_k[layer]) @ continuum.reciprocal
        layer_phase[i, j, layer] = np.exp(-1j * (momentum[0] * x + momentum[1] * y))
    for ig, g in enumerate(continuum.integer_g):
        momentum = g @ continuum.reciprocal
        plane = np.exp(-1j * (momentum[0] * x + momentum[1] * y))
        coefficients = vectors[..., ig::continuum.n_plane_waves]
        wave += plane[None, None] * np.einsum(
            "ijwl,ijlxy->wlxy", coefficients, layer_phase, optimize=True
        )

    dgrid = float(axis[1] - axis[0])
    dvol = dgrid**2
    density = np.sum(np.abs(wave) ** 2, axis=1)
    norms = density.sum(axis=(1, 2)) * dvol
    density /= norms[:, None, None]
    return density, dgrid, dvol, norms


def _lattice_vectors_within(r_cut):
    nmax = int(np.ceil(r_cut / min(np.linalg.norm(WSE2_UNITS[0]), np.linalg.norm(WSE2_UNITS[1]))))
    vectors = []
    for n1, n2 in product(range(-nmax, nmax + 1), repeat=2):
        if np.linalg.norm(np.array([n1, n2, 0]) @ WSE2_UNITS) <= r_cut + 1e-12:
            vectors.append((n1, n2, 0))
    return np.asarray(sorted(vectors, key=lambda R: (np.linalg.norm(np.asarray(R) @ WSE2_UNITS), *R)), dtype=int)


def _gate_correction(rho, d_gate, n_images=400):
    a = 2 * np.arange(1, n_images + 1) * d_gate
    sign = (-1.0) ** np.arange(1, n_images + 1)
    return (2 * np.sum(sign * (1 / np.sqrt(np.asarray(rho)[..., None] ** 2 + a**2) - 1 / a), axis=-1)
            - np.log(2.0) / d_gate)


def _projected_coulomb(density, dgrid, dvol, Rs, *, theta, gate_distance_nm=None):
    try:
        from scipy.signal import fftconvolve
    except ImportError as exc:  # pragma: no cover - exercised in minimal installs
        raise ImportError("projected Coulomb integrals require scipy; install qutbzoo[fit]") from exc

    n_real = density.shape[-1]
    weighted = density * dvol
    corr = np.asarray([
        [fftconvolve(weighted[l], weighted[m][::-1, ::-1], mode="full") for m in range(3)]
        for l in range(3)
    ])
    shifts = np.arange(-(n_real - 1), n_real) * dgrid
    sx, sy = np.meshgrid(shifts, shifts)
    r_cart = np.asarray(Rs) @ WSE2_UNITS
    soft = dgrid / 2

    d_gate = None
    if gate_distance_nm is not None:
        a_m_nm = 0.1 * WSE2_PARAMETERS.a0 / np.deg2rad(theta)
        d_gate = float(gate_distance_nm) / a_m_nm
        if d_gate <= 0:
            raise ValueError("gate_distance_nm must be positive")
        rho_max = np.sqrt(2) * shifts.max() + max(np.linalg.norm(R) for R in r_cart)
        rho_tab = np.linspace(0.0, rho_max, 20001)
        correction = _gate_correction(rho_tab, d_gate)

    matrix = np.empty((len(Rs), 3, 3), dtype=float)
    for index, R in enumerate(r_cart):
        distance2 = (sx - R[0]) ** 2 + (sy - R[1]) ** 2
        kernel = 1 / np.sqrt(distance2 + soft**2)
        if d_gate is not None:
            kernel += np.interp(np.sqrt(distance2), rho_tab, correction)
        matrix[index] = np.einsum("lmxy,xy->lm", corr, kernel, optimize=True)

    scale = (_E_CHARGE**2 * np.deg2rad(theta) * _JOULE_TO_EV
             / (4 * np.pi * _EPSILON_0 * WSE2_PARAMETERS.a0 * _ANGSTROM))
    return scale * matrix


def generate_wse2_model(
    theta: float,
    e_z: float,
    *,
    nk: int = 30,
    n_bands: int = 5,
    cutoff: float = 5.0,
    energy_weight: float | None = 30.0,
    gaussian_width: float = 0.2,
    n_real: int = 81,
    real_extent: float = 2.5,
    interaction_r_cut: float = 1.1,
    gate_distance_nm: float | None = None,
    chern_nk: int = 0,
) -> WSe2ModelBundle:
    """Generate one three-Wannier tWSe2 model and its Coulomb projection.

    ``theta`` is restricted to the range requested for this project.  ``e_z``
    follows the supplied continuum code: layer 0 receives +Ez and layer 1
    receives -Ez.  The result is spin/valley locked, with the second block the
    time-reversed copy of the first.

    ``gate_distance_nm`` is the distance from the bilayer to either of two
    symmetric metallic gates.  As in the user's existing workflow, gate
    screening is applied to the nonlocal V matrix while the impurity U is
    evaluated with the bare short-distance Coulomb kernel.  Leave it unset to
    use bare 1/r for both.
    """
    theta = float(theta)
    e_z = float(e_z)
    if not 0 < theta <= 3.65:
        raise ValueError("this WSe2 scan is restricted to 0 < theta <= 3.65 degrees")
    if int(nk) != nk or nk < 4:
        raise ValueError("nk must be an integer of at least four")
    if n_bands < 3:
        raise ValueError("at least three continuum bands are required")
    widths = np.full(3, float(gaussian_width))
    continuum = wse2_continuum(cutoff=cutoff)
    energies, transforms, vectors, hk = _gaussian_projection(
        continuum, theta=theta, e_z=e_z, nk=int(nk), n_bands=int(n_bands),
        widths=widths, energy_weight=energy_weight,
    )
    hoppings = _fourier_hoppings(hk)
    name = f"twse2_theta{theta:g}_Ez{e_z:g}"
    spinless = _spinless_model(hoppings, name=name + "_valley_plus")
    spinful = _spinful_model(hoppings, name=name)

    density, dgrid, dvol, raw_norms = _wannier_densities(
        continuum, vectors, n_real=int(n_real), extent=float(real_extent)
    )
    interaction_Rs = _lattice_vectors_within(float(interaction_r_cut))
    bare_interaction = _projected_coulomb(
        density, dgrid, dvol, interaction_Rs, theta=theta,
        gate_distance_nm=None,
    )
    if gate_distance_nm is None:
        interaction = bare_interaction
    else:
        interaction = _projected_coulomb(
            density, dgrid, dvol, interaction_Rs, theta=theta,
            gate_distance_nm=gate_distance_nm,
        )
    i0 = np.flatnonzero(np.all(interaction_Rs == 0, axis=1))
    if len(i0) != 1:
        raise RuntimeError("internal interaction grid does not contain a unique R=0")
    onsite = np.diag(bare_interaction[i0[0]]).copy()

    grid = np.arange(int(nk)) / int(nk)
    kpts = np.array([(x, y, 0.0) for x in grid for y in grid])
    target = np.linalg.eigvalsh(hk.reshape(-1, 3, 3)) * 1e-3
    rms = float(np.sqrt(np.mean((spinless.bands(kpts) - target) ** 2)))
    continuum_target = energies[..., :3].reshape(-1, 3) * 1e-3
    projection_error = spinless.bands(kpts) - continuum_target
    metadata = {
        "energy_unit": "eV",
        "continuum_energy_unit": "meV",
        "coulomb_reference_epsilon": 1.0,
        "onsite_coulomb_kernel": "bare_1/r",
        "nonlocal_coulomb_kernel": "bare_1/r" if gate_distance_nm is None else "symmetric_dual_gate",
        "theta_deg": theta,
        "e_z_meV": e_z,
        "nk": int(nk),
        "n_bands": int(n_bands),
        "cutoff": float(cutoff),
        "energy_weight_meV": None if energy_weight is None else float(energy_weight),
        "gaussian_width_am": float(gaussian_width),
        "real_grid": int(n_real),
        "real_extent_am": float(real_extent),
        "interaction_r_cut_am": float(interaction_r_cut),
        "gate_distance_nm": gate_distance_nm,
        "raw_wannier_norms": raw_norms.tolist(),
        "projection_isometry_residual": float(np.max(np.abs(
            np.einsum("ijba,ijbc->ijac", transforms.conjugate(), transforms)
            - np.eye(3)[None, None]
        ))),
        "band_reconstruction_rms_eV": rms,
        "continuum_projection_rms_eV": float(np.sqrt(np.mean(projection_error**2))),
        "continuum_projection_band_rms_eV": np.sqrt(np.mean(projection_error**2, axis=0)).tolist(),
        "time_reversal_residual_eV": time_reversal_residual(spinful, [0.173, -0.291, 0.0]),
        "c3_spectral_residual_eV": _c3_spectral_residual(spinless),
    }
    if chern_nk:
        from .topology import chern_number
        tb_chern = []
        topology_errors = []
        for band in range(3):
            try:
                tb_chern.append(float(chern_number(
                    spinless, [band, band], nk=int(chern_nk)
                )))
            except ValueError as error:
                tb_chern.append(None)
                topology_errors.append(f"TB band {band}: {error}")
        metadata["tight_binding_chern"] = tb_chern
        try:
            metadata["continuum_chern"] = list(reversed(continuum.chern_numbers(
                theta=theta, e_z=-e_z, n_bands=3, nk=int(chern_nk)
            )))
        except ValueError as error:
            metadata["continuum_chern"] = [None, None, None]
            topology_errors.append(f"continuum: {error}")
        if topology_errors:
            metadata["topology_validation_errors"] = topology_errors
        metadata["topology_note"] = (
            "The Wannier TB has zero total Chern by construction. If the three "
            "reported continuum bands have nonzero total Chern, their topology "
            "is obstructed in a valley-preserving three-orbital basis; the "
            "five-band projection is then a disentanglement, not an exact "
            "isolated-subspace Wannierization."
        )
    return WSe2ModelBundle(spinful, theta, e_z, onsite, interaction_Rs, interaction, metadata)


__all__ = [
    "WSE2_PARAMETERS", "WSE2_UNITS", "WSE2_SITE_FRACTIONS",
    "WSE2_SITE_POSITIONS", "WSE2_KAPPA_PLUS", "WSE2_KAPPA_MINUS",
    "WSe2ModelBundle", "wse2_continuum", "kappa_for_ez",
    "ivc_momentum_shift", "generate_wse2_model",
]
