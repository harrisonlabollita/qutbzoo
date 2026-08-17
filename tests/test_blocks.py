"""Block-structure tests.

The decisive property is that ``H(k)`` really is block diagonal in the
inferred blocks -- for every k, not just at a convenient one. A blocking that
is too fine silently deletes matrix elements, which is the failure mode this
whole module exists to prevent, so it is checked directly via
``off_block_weight`` rather than inferred from spectra.
"""

import numpy as np
import pytest

from qutbzoo import BasisLayout, chain, honeycomb, square, triangular
from qutbzoo.blocks import BlockStructure

RNG = np.random.default_rng(606)
KPTS = RNG.uniform(-0.5, 0.5, size=(10, 3))


def test_spinless_model_is_one_block():
    bs = square(t=1.0).block_structure()
    assert bs.gf_struct == [("block0", 1)]


def test_collinear_spin_splits_into_up_and_dn():
    bs = honeycomb(t=1.0).to_spinful().block_structure()
    assert bs.gf_struct == [("up", 2), ("dn", 2)]
    assert bs.block("up") == (0, 1)
    assert bs.block("dn") == (2, 3)


def test_longitudinal_field_keeps_the_spin_blocks():
    bs = square(t=1.0).to_spinful().add_zeeman([0, 0, 0.3]).block_structure()
    assert [n for n, _ in bs.gf_struct] == ["up", "dn"]


def test_transverse_field_merges_the_spin_blocks():
    """Spin mixing must collapse to a single 'ud' block: keeping up/dn would
    discard exactly the term that was added."""
    bs = square(t=1.0).to_spinful().add_zeeman([0.3, 0, 0]).block_structure()
    assert bs.gf_struct == [("ud", 2)]


def test_spiral_merges_the_spin_blocks_only_once_a_field_is_present():
    q = [0.25, 0.0, 0.0]
    bare = triangular(t=1.0).to_spinful().spiral(q)
    assert [n for n, _ in bare.block_structure().gf_struct] == ["up", "dn"]
    ordered = bare.add_zeeman([0.4, 0.0, 0.0])
    assert ordered.block_structure().gf_struct == [("ud", 2)]


@pytest.mark.parametrize(
    "model",
    [
        square(t=1.0),
        honeycomb(t=1.0).to_spinful(),
        square(t=1.0).to_spinful().add_zeeman([0.2, 0.0, 0.3]),
        triangular(t=1.0).to_spinful().spiral([1 / 3, 1 / 3, 0]).add_zeeman([0.4, 0, 0]),
        square(t=1.0).supercell(2, 2).to_spinful(),
        square(t=1.0).to_spinful().nambu(singlet={(1, 0, 0): 0.1, (0, 1, 0): -0.1}),
        honeycomb(t=1.0).supercell(2, 2).to_spinful().nambu(),
    ],
)
def test_hk_is_block_diagonal_in_the_inferred_blocks(model):
    """Nothing may be discarded by the blocking, at any k."""
    bs = model.block_structure()
    for k in KPTS:
        assert bs.off_block_weight(model.hk(k)) < 1e-12


def test_blocks_partition_the_basis():
    for model in (honeycomb(t=1.0).to_spinful(),
                  square(t=1.0).supercell(2, 2).to_spinful().nambu()):
        bs = model.block_structure()
        flat = [i for b in bs.blocks for i in b]
        assert sorted(flat) == list(range(model.layout.dim))
        assert len(flat) == len(set(flat))
        assert sum(size for _, size in bs.gf_struct) == model.layout.dim


def test_nambu_merges_particle_and_hole_even_without_pairing():
    """Nambu doubling exists so that an anomalous Sigma can appear; blocking
    a pairing-free H by its own symmetry would forbid it."""
    pairing_free = square(t=1.0).to_spinful().nambu()
    assert pairing_free.block_structure().gf_struct == [("ud", 4)]
    paired = square(t=1.0).to_spinful().nambu(singlet={(0, 0, 0): 0.2})
    assert paired.block_structure().gf_struct == [("ud", 4)]


@pytest.mark.parametrize(
    "channel, d_vector",
    [("singlet", None), ("triplet", [1.0, 0.0, 0.0]), ("triplet", [0.0, 0.0, 1.0])],
)
def test_every_pairing_channel_fits_inside_a_block(channel, d_vector):
    """The reason the local Nambu-spin space is kept whole: an anomalous
    Sigma in *any* channel must have somewhere to live. Singlet couples
    (up, particle) to (dn, hole); equal-spin triplet couples (up, particle)
    to (up, hole). A blocking that splits either one would silently zero the
    order parameter it is meant to find.
    """
    kwargs = {channel: {(0, 0, 0) if channel == "singlet" else (1, 0, 0): 0.2}}
    if d_vector is not None:
        kwargs["d_vector"] = d_vector
    m = square(t=1.0).to_spinful().nambu(**kwargs)
    bs = m.block_structure()
    layout = m.layout

    anomalous = m.hoppings[(0, 0, 0) if channel == "singlet" else (1, 0, 0)]
    N = layout.dim // 2
    rows, cols = np.nonzero(np.abs(anomalous[:N, N:]) > 1e-12)
    assert rows.size, "test model has no anomalous amplitude to check"
    for r, c in zip(rows, cols):
        # both partners of every anomalous element must share a block
        assert bs.index_of(int(r))[0] == bs.index_of(int(c) + N)[0]


def test_merge_coarsens_an_over_fine_blocking():
    """When Sigma is expected to break a symmetry H keeps, the user has to
    be able to say so."""
    m = honeycomb(t=1.0).to_spinful()
    assert len(m.block_structure().blocks) == 2
    merged = m.block_structure(merge=[[0, 2]])      # tie an up index to a dn one
    assert merged.gf_struct == [("ud", 4)]


def test_block_names_pick_up_constant_labels():
    """A block confined to one sublattice should say so -- that is what makes
    a valley- or orbital-resolved gf_struct readable."""
    layout = BasisLayout(
        (1, 1), has_spin=True,
        orbital_labels=[{"sub": "A"}, {"sub": "B"}],
    )
    blocks = [
        layout.select(spin="up", sub="A"), layout.select(spin="up", sub="B"),
        layout.select(spin="dn", sub="A"), layout.select(spin="dn", sub="B"),
    ]
    bs = BlockStructure(layout, blocks)
    assert bs.gf_struct == [("up_A", 1), ("up_B", 1), ("dn_A", 1), ("dn_B", 1)]


def test_block_round_trip_is_exact_for_block_diagonal_matrices():
    m = honeycomb(t=1.0).to_spinful()
    bs = m.block_structure()
    for k in KPTS:
        h = m.hk(k)
        assert np.allclose(bs.from_blocks(bs.to_blocks(h)), h, atol=1e-13)


def test_off_block_weight_reports_what_would_be_discarded():
    """The guard itself must work: plant a term the blocking cannot hold and
    check it is reported, not ignored."""
    m = honeycomb(t=1.0).to_spinful()
    bs = m.block_structure()                       # up / dn
    spoiled = m.hk(KPTS[0]).copy()
    spoiled[0, 2] = 0.7                            # an up-dn element
    spoiled[2, 0] = 0.7
    assert bs.off_block_weight(spoiled) == pytest.approx(0.7)


def test_bad_partitions_are_rejected():
    layout = honeycomb(t=1.0).to_spinful().layout
    with pytest.raises(ValueError, match="partition the basis"):
        BlockStructure(layout, [[0, 1]])                       # incomplete
    with pytest.raises(ValueError, match="partition the basis"):
        BlockStructure(layout, [[0, 1], [1, 2, 3]])            # overlapping
    with pytest.raises(ValueError, match="not unique"):
        BlockStructure(layout, [[0, 1], [2, 3]], names=["a", "a"])


def test_block_names_may_not_contain_a_slash():
    """Names become HDF5 keys when a DMFT loop is checkpointed, and '/' is
    the group separator -- so a name like 'K(0,1/2)' corrupts the archive."""
    layout = honeycomb(t=1.0).to_spinful().layout
    with pytest.raises(ValueError, match="may not contain"):
        BlockStructure(layout, [[0, 1], [2, 3]], names=["K(0,1/2)", "b"])
