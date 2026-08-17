import pytest

from qutbzoo import BasisLayout


def test_dimensions_multiply():
    plain = BasisLayout((1, 1))
    assert plain.dim == 2
    assert plain.with_spin().dim == 4
    assert plain.with_spin().with_nambu().dim == 8
    assert BasisLayout((3, 1, 1)).dim == 5


def test_index_round_trip_is_a_bijection():
    """Every (site, orbital, spin, nambu) maps to a distinct index, and
    states() enumerates exactly the range [0, dim)."""
    layout = BasisLayout((2, 1), has_spin=True, has_nambu=True)
    seen = {}
    for idx, site, orb, spin, nambu in layout.states():
        assert layout.index(site, orb, spin, nambu) == idx
        assert (site, orb, spin, nambu) not in seen
        seen[(site, orb, spin, nambu)] = idx
    assert sorted(seen.values()) == list(range(layout.dim))


def test_canonical_ordering_is_nambu_spin_site_orbital():
    """The documented ordering is load-bearing: the particle block must be
    the leading half and spin-up the leading half within it."""
    layout = BasisLayout((1, 1), has_spin=True, has_nambu=True)  # 2 sites, dim 8
    assert layout.index(0, 0, spin=0, nambu=0) == 0
    assert layout.index(1, 0, spin=0, nambu=0) == 1
    assert layout.index(0, 0, spin=1, nambu=0) == 2
    assert layout.index(0, 0, spin=0, nambu=1) == 4


def test_sector_slices():
    layout = BasisLayout((2,), has_spin=True, has_nambu=True)
    assert layout.particle_slice == slice(0, 4)
    assert layout.hole_slice == slice(4, 8)
    assert layout.spin_slice(0) == slice(0, 2)
    assert layout.spin_slice(1) == slice(2, 4)


def test_particle_slice_is_whole_basis_without_nambu():
    layout = BasisLayout((2,), has_spin=True)
    assert layout.particle_slice == slice(0, layout.dim)


def test_nambu_without_spin_is_the_reduced_spinor():
    """Nambu with no spin axis is the (c_up, c_dn^dag) form: half the size,
    singlet-only, and -- unlike the full spinor -- not redundant, which is
    what an impurity solver needs."""
    full = BasisLayout((2,), has_spin=True, has_nambu=True)
    reduced = BasisLayout((2,), has_spin=False, has_nambu=True)
    assert full.dim == 8 and reduced.dim == 4
    assert not full.nambu_is_reduced and reduced.nambu_is_reduced
    assert reduced.particle_slice == slice(0, 2)
    assert reduced.hole_slice == slice(2, 4)
    assert reduced.select(nambu="hole") == [2, 3]
    with pytest.raises(IndexError):
        reduced.index(0, spin=1)          # no independent spin axis


def test_spin_kind_matches_basis_content():
    assert BasisLayout((1,)).spin_kind == "NonPolarized"
    assert BasisLayout((1,), has_spin=True).spin_kind == "Polarized"
    assert BasisLayout((1,), True, True).spin_kind == "NonColinear"


def test_out_of_range_indices_raise():
    layout = BasisLayout((1,))
    with pytest.raises(IndexError):
        layout.index(0, orbital=1)
    with pytest.raises(IndexError):
        layout.index(0, spin=1)  # this layout has no spin index
    with pytest.raises(IndexError):
        layout.site_offset(5)
