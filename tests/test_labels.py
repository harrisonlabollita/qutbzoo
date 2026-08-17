"""Orbital-label tests.

Labels exist so that downstream code can ask "which indices are valley +?"
Encoding a flavour as a bigger ``orbitals_per_site`` gets the dimensions
right but loses that, so what matters here is that ``select`` returns the
*right indices*, that labels survive the transforms, and that a mistyped
label is an error rather than an empty answer.
"""

import numpy as np
import pytest

from qutbzoo import BasisLayout, honeycomb, square


def thf_flavours():
    """Four f site-orbitals: orbital alpha in {A, B} times valley in {+, -}.
    With the spin axis this is the eight-flavour f shell of a topological
    heavy-fermion model.
    """
    return BasisLayout(
        (4,),
        has_spin=True,
        orbital_labels=[
            {"orb": "A", "valley": "+"},
            {"orb": "A", "valley": "-"},
            {"orb": "B", "valley": "+"},
            {"orb": "B", "valley": "-"},
        ],
    )


def test_label_vocabulary():
    layout = thf_flavours()
    assert layout.label_names == ("orb", "valley")
    assert layout.label_values("orb") == ("A", "B")
    assert layout.label_values("valley") == ("+", "-")
    assert layout.labels_of(2) == {"orb": "B", "valley": "+"}


def test_select_partitions_the_basis():
    """Selecting on one label must split the basis exactly in half here, and
    the union over a label's values must recover everything."""
    layout = thf_flavours()
    assert layout.dim == 8
    plus, minus = layout.select(valley="+"), layout.select(valley="-")
    assert len(plus) == len(minus) == 4
    assert not set(plus) & set(minus)
    assert sorted(plus + minus) == list(range(8))


def test_select_combines_labels_with_built_in_axes():
    layout = thf_flavours()
    got = layout.select(orb="A", valley="+", spin="up")
    assert len(got) == 1
    idx = got[0]
    # cross-check against the explicit index of that site-orbital
    assert idx == layout.index(site=0, orbital=0, spin=0)
    assert layout.select(spin="dn") == layout.select(spin=1)
    assert sorted(layout.select(spin="up") + layout.select(spin="dn")) == list(range(8))


def test_select_respects_the_nambu_axis():
    layout = BasisLayout(
        (2,), has_spin=True, has_nambu=True,
        orbital_labels=[{"valley": "+"}, {"valley": "-"}],
    )
    assert layout.dim == 8
    particle = layout.select(nambu="particle")
    assert particle == list(range(4))
    assert layout.select(nambu="hole") == list(range(4, 8))
    assert layout.select(valley="+", nambu="hole") == [4, 6]


def test_unknown_label_raises_rather_than_selecting_nothing():
    """A typo returning [] would read as 'no such states' instead of 'no
    such label' -- the difference between an empty operator and a bug."""
    layout = thf_flavours()
    with pytest.raises(KeyError, match="valley_typo"):
        layout.select(valley_typo="+")
    with pytest.raises(KeyError, match="unknown orbital label"):
        layout.label_values("nope")


def test_reserved_names_are_rejected():
    for reserved in ("spin", "nambu", "site"):
        with pytest.raises(ValueError, match="built-in axis"):
            BasisLayout((1,), orbital_labels=[{reserved: "x"}])


def test_label_count_must_match_the_site_orbital_sector():
    with pytest.raises(ValueError, match="one per site-orbital"):
        BasisLayout((2, 1), orbital_labels=[{"a": 1}, {"a": 2}])   # needs 3


def test_labels_are_optional_and_default_empty():
    layout = BasisLayout((2,))
    assert layout.label_names == ()
    assert layout.labels_of(0) == {}
    with pytest.raises(KeyError):
        layout.select(anything="x")


def test_labels_survive_spin_and_nambu_doubling():
    base = BasisLayout((2,), orbital_labels=[{"valley": "+"}, {"valley": "-"}])
    doubled = base.with_spin().with_nambu()
    assert doubled.label_names == ("valley",)
    assert doubled.labels_of(1) == {"valley": "-"}
    assert len(doubled.select(valley="+")) == 4      # 1 orbital x spin x Nambu


def test_labels_survive_supercell_and_track_the_right_sites():
    """Cell-major ordering means labels repeat per cell; check they land on
    the sites they describe rather than merely having the right count."""
    sc = honeycomb(t=1.0).supercell(2, 2)
    assert sc.layout.n_sites == 8
    a_sites = sc.layout.select(sublattice="A")
    b_sites = sc.layout.select(sublattice="B")
    assert len(a_sites) == len(b_sites) == 4

    # every A site must sit one bond length from a B site in the same cell
    prim = honeycomb(t=1.0)
    ab = prim.site_positions[1] - prim.site_positions[0]
    for a, b in zip(a_sites, b_sites):
        assert np.allclose(sc.site_positions[b] - sc.site_positions[a], ab)


def test_labels_survive_the_full_transform_chain():
    m = honeycomb(t=1.0).supercell(2, 2).to_spinful().nambu()
    assert m.layout.dim == 32                  # 8 sites x 2 spin x 2 Nambu
    assert m.layout.label_names == ("sublattice",)
    assert len(m.layout.select(sublattice="A")) == 16
    assert len(m.layout.select(sublattice="A", spin="up", nambu="particle")) == 4


def test_unlabelled_lattices_still_work():
    m = square(t=1.0).supercell(2, 2).to_spinful()
    assert m.layout.orbital_labels is None
    assert m.layout.label_names == ()
