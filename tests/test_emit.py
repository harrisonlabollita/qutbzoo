"""Emitter tests.

``to_tb_lattice`` is checked by round-tripping through TRIQS's *own* Fourier
transform: if the Bloch conventions disagreed anywhere, ``TBLattice.fourier``
and ``LatticeModel.hk`` would part company. That makes this the strongest
external check in the suite -- it compares against code neither of us wrote.
"""

import numpy as np
import pytest

pytest.importorskip("triqs", reason="TRIQS not available")

from qutbzoo import chain, honeycomb, square, triangular      # noqa: E402
from qutbzoo.emit import to_ek, to_tb_lattice                 # noqa: E402

RNG = np.random.default_rng(97)


@pytest.mark.parametrize(
    "model",
    [
        chain(t=1.0),
        square(t=1.0, tp=-0.3),
        triangular(t=1.2),
        honeycomb(t=0.9),
        square(t=1.0).supercell(2, 2),
        honeycomb(t=1.0).to_spinful(),
        square(t=1.0).to_spinful().nambu(singlet={(1, 0, 0): 0.1, (0, 1, 0): -0.1}),
        triangular(t=1.0).to_spinful().spiral([1 / 3, 1 / 3, 0]).add_zeeman([0.4, 0, 0]),
    ],
)
def test_tb_lattice_fourier_reproduces_hk(model):
    tbl = to_tb_lattice(model)
    assert tbl.n_orbitals == model.layout.dim
    ks = RNG.uniform(-0.5, 0.5, size=(8, 3))
    ks[:, model.dimension:] = 0.0
    theirs = tbl.fourier(ks)
    for i, k in enumerate(ks):
        assert np.allclose(theirs[i], model.hk(k), atol=1e-12)


def test_tb_lattice_truncates_displacements_to_the_lattice_dimension():
    """TBLattice keys hoppings by displacements of its own dimension and
    raises 'displacement of incorrect size' on a 3-tuple, so a 2d model must
    hand over 2-tuples."""
    tbl = to_tb_lattice(square(t=1.0))
    assert all(len(R) == 2 for R in tbl.hoppings)
    assert to_tb_lattice(chain(t=1.0)).ndim == 1


def test_tb_lattice_carries_geometry_and_readable_orbital_names():
    m = honeycomb(t=1.0).to_spinful()
    tbl = to_tb_lattice(m)
    # TRIQS stores units at the lattice's own dimension, so (2, 2) not (2, 3)
    assert np.allclose(np.asarray(tbl.units), m.units[:2, :2])
    names = list(tbl.orbital_names)
    assert len(set(names)) == len(names) == m.layout.dim
    # labels and the spin axis both show up
    assert any("A" in n and "up" in n for n in names)
    assert any("B" in n and "dn" in n for n in names)


def test_ek_matches_hk_on_the_brillouin_zone_mesh():
    m = square(t=1.0, tp=-0.25)
    ek = to_ek(m, 6)
    assert ek.data.shape == (36, 1, 1)
    for k, value in zip(ek.mesh, ek.data):
        reduced = np.asarray(k.value) @ np.linalg.inv(np.asarray(ek.mesh.bz.units))
        assert np.allclose(value, m.hk(reduced), atol=1e-12)


def test_ek_for_a_multi_orbital_model():
    m = honeycomb(t=1.0).to_spinful()
    ek = to_ek(m, 4)
    assert ek.data.shape == (16, 4, 4)
    assert np.allclose(ek.data, np.conj(np.transpose(ek.data, (0, 2, 1))), atol=1e-12)
