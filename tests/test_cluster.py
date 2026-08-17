"""Cluster-momentum basis tests.

The point of this basis is that it turns one unsolvable 8x8 impurity into
blocks of 1,1,1,1,2,2. Two things carry that and are checked directly: the
transform is unitary and the blocking discards nothing from G_loc, and the
block sizes come out of the *pairing channel* rather than being asserted.
"""

import numpy as np
import pytest

from qutbzoo import square
from qutbzoo.cluster import cluster_block_structure, cluster_momenta, cluster_transform
from qutbzoo.supercell import normalize_supercell_matrix

DELTA = 0.1


def plaquette(delta=DELTA, tp=-0.3, wave="d"):
    base = square(t=1.0, tp=tp).supercell(2, 2).to_spinful()
    if wave == "d":
        amps = {(1, 0, 0): +delta, (0, 1, 0): -delta}
    elif wave == "s":
        amps = {(1, 0, 0): delta, (0, 1, 0): delta}     # extended s
    else:
        amps = None
    pair = base.bond_pairing(amps) if amps else None
    return base.reduced_nambu(singlet=pair)


def test_cluster_momenta_of_a_2x2_cell():
    M = normalize_supercell_matrix((2, 2), 2)
    got = sorted(tuple(np.round(K[:2], 6)) for K in cluster_momenta(M))
    assert got == [(0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (0.5, 0.5)]


def test_transform_is_unitary():
    m = plaquette()
    Q, _ = cluster_transform(m, [[2, 0], [0, 2]])
    assert np.allclose(Q.conj().T @ Q, np.eye(m.layout.dim), atol=1e-12)
    assert np.allclose(Q @ Q.conj().T, np.eye(m.layout.dim), atol=1e-12)


def test_dwave_gives_the_1111_22_block_structure():
    """The sizes follow from the d-wave form factor vanishing at (0,0) and
    (pi,pi): particle and hole decouple there, giving 1x1 blocks, while at
    (pi,0) and (0,pi) the gap is maximal and they mix, giving 2x2.
    """
    bs = cluster_block_structure(plaquette(wave="d"), [[2, 0], [0, 2]])
    assert sorted(size for _, size in bs.gf_struct) == [1, 1, 1, 1, 2, 2]
    two = [name for name, size in bs.gf_struct if size == 2]
    assert sorted(two) == ["K(0,pi)", "K(pi,0)"]        # exactly the nodal-line momenta


def test_extended_s_wave_blocks_differently_from_d_wave():
    """The blocking is read off the pairing channel, not the geometry: an
    extended-s gap is nonzero at (0,0) and (pi,pi) and vanishes at (pi,0),
    (0,pi), which is the opposite pattern."""
    bs = cluster_block_structure(plaquette(wave="s"), [[2, 0], [0, 2]])
    assert sorted(size for _, size in bs.gf_struct) == [1, 1, 1, 1, 2, 2]
    two = sorted(name for name, size in bs.gf_struct if size == 2)
    assert two == ["K(0,0)", "K(pi,pi)"]


def test_pairing_free_cluster_splits_into_particle_and_hole():
    bs = cluster_block_structure(plaquette(wave=None), [[2, 0], [0, 2]])
    assert sorted(size for _, size in bs.gf_struct) == [1] * 8


def test_bond_pairing_targets_actual_bonds():
    """A displacement key means a *supercell* vector after supercell(), so
    writing d-wave that way pairs cells two apart and leaves the intended
    bonds empty. bond_pairing keys on the cartesian bond vector instead."""
    base = square(t=1.0).supercell(2, 2).to_spinful()
    pair = base.bond_pairing({(1, 0, 0): 0.1, (0, 1, 0): -0.1})
    n_so = base.layout.n_site_orbitals
    m = base.reduced_nambu(singlet=pair)
    anomalous = m.hoppings[(0, 0, 0)][:n_so, n_so:]
    assert np.max(np.abs(anomalous)) == pytest.approx(0.1)
    # both signs are present: the x and y bonds carry opposite amplitude
    assert anomalous.real.min() < -0.05 < 0.05 < anomalous.real.max()

    with pytest.raises(ValueError, match="no bond of any listed vector"):
        base.bond_pairing({(5.0, 0, 0): 0.1})


class TestWithTriqs:
    @staticmethod
    def _mesh():
        from triqs.mesh import MeshImFreq

        return MeshImFreq(beta=10.0, statistic="Fermion", n_iw=256)

    def test_blocking_discards_nothing_from_gloc(self):
        """For a cluster tiling a translationally invariant lattice the
        k-summed G_loc is exactly cluster-momentum diagonal, so the blocking
        loses nothing -- verified rather than assumed."""
        pytest.importorskip("triqs")
        m = plaquette()
        bs = cluster_block_structure(m, [[2, 0], [0, 2]])
        msh = self._mesh()
        full = m.block_structure()
        G = m.gloc(msh, mu=-0.5, nk=8, block_structure=full)
        data = G["block0"].data
        worst = max(bs.off_block_weight(data[i]) for i in range(0, len(msh), 37))
        assert worst < 1e-12, worst
        assert np.abs(data).max() > 0.1          # there was something to discard

    def test_density_agrees_between_blockings(self):
        pytest.importorskip("triqs")
        m = plaquette()
        msh = self._mesh()
        a = m.density(msh, mu=-0.5, nk=8, block_structure=m.block_structure())
        b = m.density(msh, mu=-0.5, nk=8,
                      block_structure=cluster_block_structure(m, [[2, 0], [0, 2]]))
        assert abs(a - b) < 1e-8


def test_cluster_block_names_are_valid_hdf5_keys():
    """Momenta are labelled in pi units with '_' for the fraction bar, so the
    names can be used directly as HDF5 group keys."""
    bs = cluster_block_structure(plaquette(), [[2, 0], [0, 2]])
    for name, _ in bs.gf_struct:
        assert "/" not in name, name
    assert {"K(0,pi)", "K(pi,0)"} <= {n for n, _ in bs.gf_struct}


def test_labels_of_third_momenta_avoid_slashes():
    """Thirds are where a naive fraction label reintroduces '/'."""
    from qutbzoo.cluster import _label

    assert _label([0.0, 0.0, 0.0]) == "K(0,0)"
    assert _label([0.5, 0.0, 0.0]) == "K(pi,0)"
    assert _label([1 / 3, 1 / 3, 0.0]) == "K(2pi_3,2pi_3)"
    assert _label([0.25, 0.75, 0.0]) == "K(pi_2,3pi_2)"


def test_non_diagonal_supercell_transform_is_unitary():
    """The dual momenta are K = M^-1 g, not M^-T g. Those coincide for a
    diagonal M, so only a non-diagonal cell -- here sqrt3 x sqrt3 on the
    triangular lattice -- catches the transpose."""
    from qutbzoo import triangular
    from qutbzoo.cluster import cluster_transform

    M = [[2, 1], [-1, 1]]
    m = triangular(t=1.0).supercell(M).to_spinful().reduced_nambu()
    Q, Ks = cluster_transform(m, M)
    assert np.allclose(Q.conj().T @ Q, np.eye(m.layout.dim), atol=1e-10)
    assert len(Ks) == 3
    bs = cluster_block_structure(m, M)
    assert all("/" not in n for n, _ in bs.gf_struct)
