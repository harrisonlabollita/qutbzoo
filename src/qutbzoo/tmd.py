"""Three-orbital model for twisted TMD homobilayers.

This is the local MX--MM--XM model of V. Crepel and A. Millis,
Phys. Rev. Research 6, 033127 (2024), arXiv:2403.15546.  The implementation
uses the real-space form drawn in their Fig. 2 rather than transcribing the
Bloch matrix by hand.  That makes the orbital embedding available to spiral
magnetism and produces qutbzoo's periodic Bloch gauge automatically.

The sites ``(MX, MM, XM)`` are the three colours of a triangular lattice.
The two honeycomb sites are separated by ``a_m / sqrt(3)`` and the MM sites
form a triangular lattice of spacing ``a_m``.  Hoppings are named exactly as
in Eq. (2): ``t_hh_1``, ``t_th_1``, ``t_tt_1``, ``t_th_2`` and ``t_hh_3``.

Spin and valley are locked.  The spin-up block is the valley-plus model in
the paper; spin down is its time-reversed partner, not a duplicate of it.
Consequently callers should use ``crepel_millis(..., spinful=True)`` instead
of applying :meth:`LatticeModel.to_spinful` to the valley-plus model.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from .interaction import DensityDensity
from .layout import BasisLayout
from .model import LatticeModel

SQRT3 = np.sqrt(3.0)

# Primitive moire vectors (rows), in units of a_m.  The orientation is chosen
# so that the six MM--H bonds lie at integer multiples of pi/3, as in Fig. 2.
UNITS = np.array(
    [[SQRT3 / 2, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
)

# MX, MM, XM.  Together these are a triangular lattice of spacing a_m/sqrt(3).
SITE_POSITIONS = np.array(
    [[1 / SQRT3, 0.0, 0.0], [0.0, 0.0, 0.0], [1 / (2 * SQRT3), 0.5, 0.0]]
)

K_POINT = np.array([1 / 3, -1 / 3, 0.0])


def _add_bond(hoppings, R, i, j, value, dim=3):
    """Add ``i(0)--j(R)`` and its Hermitian partner."""
    R = tuple(int(x) for x in R)
    minus = tuple(-x for x in R)
    hoppings.setdefault(R, np.zeros((dim, dim), dtype=complex))[i, j] += value
    hoppings.setdefault(minus, np.zeros((dim, dim), dtype=complex))[j, i] += np.conj(value)


def _matching_translations(i, j, distance, radius=2):
    """Translations for bonds of a given Cartesian length."""
    for n1, n2 in product(range(-radius, radius + 1), repeat=2):
        R = (n1, n2, 0)
        displacement = SITE_POSITIONS[j] + np.asarray(R) @ UNITS - SITE_POSITIONS[i]
        if np.isclose(np.linalg.norm(displacement), distance, atol=1e-12):
            yield R, displacement


def _layout(spinful=False):
    labels = [
        {"stacking": "MX", "sublattice": "H", "layer": "top"},
        {"stacking": "MM", "sublattice": "T", "layer": "mixed"},
        {"stacking": "XM", "sublattice": "H", "layer": "bottom"},
    ]
    return BasisLayout((1, 1, 1), has_spin=spinful, orbital_labels=labels)


def onsite_interaction(model, u_h, u_t) -> DensityDensity:
    """Local ``U_H``/``U_T`` interaction of Eq. (5), ready for DMFT."""
    if not model.layout.has_spin:
        raise ValueError("the Hubbard interaction needs the spinful model")
    return (DensityDensity(model.layout)
            .hubbard(u_h, sublattice="H")
            .hubbard(u_t, sublattice="T"))


_PHASE_ALIASES = {
    "fm_z": "fm_z",
    "fmz": "fm_z",
    "fm_xy": "fm_xy",
    "fmxy": "fm_xy",
    "120_afm": "120_afm",
    "afm_120": "120_afm",
    "120_afm_xy": "120_afm",
}


def magnetic_model(model, phase, *, field=0.0, q=K_POINT) -> LatticeModel:
    """Prepare ``FM_z``, ``FM_xy`` or 120-degree ``AFM_xy`` order.

    ``field`` is an optional symmetry-breaking seed (the coefficient of a
    Pauli matrix).  At zero field the returned model is the bare DMFT lattice
    in the appropriate frame.  The 120-degree state uses the one-Q IVC
    transformation: the two spin/valley sectors are shifted by ``+/-q/2`` so
    the transverse order is uniform.  The phase depends only on the cell
    translation, as in ``|w_Ras>' = exp(-i sigma q.R/2)|w_Ras>``; consequently
    density-density interactions are unchanged and no magnetic supercell is
    required.
    """
    if not model.layout.has_spin or model.layout.has_nambu:
        raise ValueError("magnetic phases need a normal, spinful model")
    try:
        phase = _PHASE_ALIASES[str(phase).lower()]
    except KeyError as exc:
        raise ValueError("phase must be 'fm_z', 'fm_xy' or '120_afm'") from exc

    if phase == "fm_z":
        out = model.add_zeeman([0.0, 0.0, field]) if field else model
    elif phase == "fm_xy":
        out = model.add_zeeman([field, 0.0, 0.0]) if field else model
    else:
        # Lazy import avoids a module-level tmd <-> tmd_wannier cycle.
        from .tmd_wannier import ivc_momentum_shift

        out = ivc_momentum_shift(model, q)
        if field:
            out = out.add_zeeman([field, 0.0, 0.0])
    return out._replace(name=f"{model.name}_{phase}")


def magnetic_block_structure(model, phase):
    """Solver blocks capable of carrying the selected magnetic self-energy."""
    try:
        phase = _PHASE_ALIASES[str(phase).lower()]
    except KeyError as exc:
        raise ValueError("phase must be 'fm_z', 'fm_xy' or '120_afm'") from exc
    if phase == "fm_z":
        return model.block_structure()
    # Transverse magnetism is spin off-diagonal.  Merge every state so the
    # impurity self-energy has slots for those components even before seeding.
    return model.block_structure(merge=[list(range(model.layout.dim))])


def time_reversal_residual(model, k) -> float:
    """Maximum violation of ``H_dn(k) = H_up(-k)^*``."""
    if not model.layout.has_spin or model.layout.has_nambu:
        raise ValueError("time-reversal validation needs a normal spinful model")
    up = model.layout.select(spin="up")
    dn = model.layout.select(spin="dn")
    hk = model.hk(k)[np.ix_(dn, dn)]
    hmk = model.hk(-np.asarray(k, dtype=float))[np.ix_(up, up)].conj()
    return float(np.max(np.abs(hk - hmk)))


def c3_spectral_residual(model, k) -> float:
    """Gauge-independent C3 check from spectra at ``k`` and ``C3 k``."""
    k = np.asarray(k, dtype=float).ravel()
    if k.size < 3:
        k = np.pad(k, (0, 3 - k.size))
    # For the real-space basis used above, C3 sends a1 -> a2-a1 and
    # a2 -> -a1.  Reciprocal reduced coordinates transform contragrediently.
    c3_reciprocal = np.array([[0.0, 1.0], [-1.0, -1.0]])
    rotated = k.copy()
    rotated[:2] = k[:2] @ c3_reciprocal
    return float(np.max(np.abs(model.bands([k])[0] - model.bands([rotated])[0])))


__all__ = [
    "K_POINT",
    "onsite_interaction",
    "magnetic_model",
    "magnetic_block_structure",
    "time_reversal_residual",
    "c3_spectral_residual",
]
