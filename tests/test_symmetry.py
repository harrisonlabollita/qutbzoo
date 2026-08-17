"""Symmetrization tests.

Two separable claims. ``symmetrize`` must be a no-op on data that already
obeys the symmetries and must remove a deliberately planted violation --
that pair is what makes it safe to apply unconditionally. ``project_channel``
must reproduce a d-wave input untouched, and must annihilate an extended-s
one, which is the honest statement of what it discards.
"""

import numpy as np
import pytest

pytest.importorskip("triqs", reason="TRIQS not available")

from triqs.gfs import BlockGf                                   # noqa: E402
from triqs.mesh import MeshImFreq                               # noqa: E402

from qutbzoo import square                                      # noqa: E402
from qutbzoo.cluster import cluster_block_structure             # noqa: E402
from qutbzoo.symmetry import form_factor, project_channel, symmetrize  # noqa: E402

D_WAVE = {(1, 0, 0): +1.0, (0, 1, 0): -1.0}
EXT_S = {(1, 0, 0): +1.0, (0, 1, 0): +1.0}


def plaquette(delta=0.1, bonds=None):
    base = square(t=1.0, tp=-0.3).supercell(2, 2).to_spinful()
    pair = base.bond_pairing({k: delta * w for k, w in (bonds or D_WAVE).items()})
    probe = base.reduced_nambu(singlet=pair)
    return base.reduced_nambu(), cluster_block_structure(probe, [[2, 0], [0, 2]])


def mesh(n_iw=64):
    return MeshImFreq(beta=10.0, statistic="Fermion", n_iw=n_iw)


def physical_sigma(bs, msh, delta=0.05, U=4.0, channel=D_WAVE, units=None):
    """A Sigma that already satisfies every symmetry, built by construction."""
    S = BlockGf(mesh=msh, gf_struct=bs.gf_struct)
    S.zero()
    n_so = bs.layout.dim // 2
    iw = np.array([complex(w) for w in msh.values()])
    for name, block in zip(bs.names, bs.blocks):
        g = S[name]
        parts = [i for i, m in enumerate(block) if m < n_so]
        holes = [i for i, m in enumerate(block) if m >= n_so]
        # a frequency-dependent particle self-energy, and its p-h partner
        sig = 0.5 * U + 0.6 / (iw - 0.3)
        for e in parts:
            g.data[:, e, e] = sig
        for h in holes:
            g.data[:, h, h] = -sig.conj()
        if parts and holes and name in bs.cluster_momenta:
            f = form_factor(channel, bs.cluster_momenta[name], units).real
            g.data[:, parts[0], holes[0]] = f * delta
            g.data[:, holes[0], parts[0]] = f * delta
    return S


def test_form_factor_vanishes_where_the_gap_has_nodes():
    """d-wave is zero at (0,0) and (pi,pi); extended s is zero at (pi,0) and
    (0,pi). That complementarity is what makes the projection selective."""
    units = np.eye(3)
    for K, d_zero in [((0, 0, 0), True), ((0.5, 0.5, 0), True),
                      ((0.5, 0, 0), False), ((0, 0.5, 0), False)]:
        fd = form_factor(D_WAVE, K, units).real
        fs = form_factor(EXT_S, K, units).real
        assert (abs(fd) < 1e-9) == d_zero, (K, fd)
        assert (abs(fs) < 1e-9) == (not d_zero), (K, fs)


def test_symmetrize_is_idempotent_on_physical_data():
    m, bs = plaquette()
    S = physical_sigma(bs, mesh(), units=bs.primitive_units)
    once = symmetrize(S, bs)
    for name, _ in once:
        assert np.allclose(once[name].data, S[name].data, atol=1e-10), name
    twice = symmetrize(once, bs)
    for name, _ in twice:
        assert np.allclose(twice[name].data, once[name].data, atol=1e-12)


def test_symmetrize_removes_a_planted_particle_hole_violation():
    m, bs = plaquette()
    msh = mesh()
    S = physical_sigma(bs, msh, units=bs.primitive_units)
    spoiled = S.copy()
    name = "K(0,0)_h"
    spoiled[name].data[:, 0, 0] += 0.37            # break Sigma_hh = -conj(Sigma_ee)
    assert not np.allclose(spoiled[name].data, S[name].data)

    fixed = symmetrize(spoiled, bs)
    n_so = bs.layout.dim // 2
    dense = bs.rotate_gf_data(fixed)
    ee = dense[:, :n_so, :n_so]
    hh = dense[:, n_so:, n_so:]
    assert np.allclose(hh, -ee.conj(), atol=1e-10)


def test_symmetrize_enforces_analyticity():
    """Sigma(iw) = Sigma(-iw)^dagger, broken here by construction."""
    m, bs = plaquette()
    msh = mesh()
    S = physical_sigma(bs, msh, units=bs.primitive_units)
    spoiled = S.copy()
    spoiled["K(0,pi)"].data[3, 0, 1] += 0.5 + 0.2j

    assert not np.allclose(spoiled["K(0,pi)"].data[3],
                           spoiled["K(0,pi)"].data[len(msh) - 4].conj().T)

    fixed = symmetrize(spoiled, bs)
    L = len(msh)
    for name, g in fixed:
        # every index, not a stride: the first version checked n = 0, 7, 14...
        # and the violation was planted at n = 3, so it passed with
        # make_hermitian disabled entirely
        for n in range(L):
            assert np.allclose(g.data[n], g.data[L - 1 - n].conj().T, atol=1e-10), name


def test_projection_leaves_a_pure_d_wave_sigma_alone():
    m, bs = plaquette()
    S = physical_sigma(bs, mesh(), channel=D_WAVE, units=bs.primitive_units)
    out = project_channel(S, bs, D_WAVE)
    for name, _ in out:
        assert np.allclose(out[name].data, S[name].data, atol=1e-10), name


def test_the_blocking_already_selects_the_channel():
    """The competing channel cannot even be represented, let alone projected
    out: extended s lives at K = (0,0) and (pi,pi), which the d-wave blocking
    makes 1x1 -- pure particle or pure hole, with no anomalous element at all.

    So the channel is chosen when the *blocking* is chosen, and asking to
    project onto a channel the blocking has no room for is an error rather
    than a silent zero. (An earlier version of this test claimed to show the
    projection annihilating extended s; it was vacuous, because there was
    never any extended-s weight to annihilate.)
    """
    m, bs = plaquette(bonds=D_WAVE)
    d_blocks = {name for name, size in bs.gf_struct if size == 2}
    assert d_blocks == {"K(0,pi)", "K(pi,0)"}

    s_bs = plaquette(bonds=EXT_S)[1]
    s_blocks = {name for name, size in s_bs.gf_struct if size == 2}
    assert s_blocks == {"K(0,0)", "K(pi,pi)"}
    assert not (d_blocks & s_blocks)            # disjoint: no room for both

    S = physical_sigma(bs, mesh(), channel=D_WAVE, units=bs.primitive_units)
    with pytest.raises(ValueError, match="no weight on any cluster momentum"):
        project_channel(S, bs, EXT_S)


def test_projection_restores_the_dwave_sign_structure_from_noise():
    """The point of projecting: noisy, unequal amplitudes on the two nodal
    momenta come back equal and opposite."""
    m, bs = plaquette()
    S = physical_sigma(bs, mesh(), channel=D_WAVE, units=bs.primitive_units)
    rng = np.random.default_rng(4)
    for name, size in bs.gf_struct:
        if size == 2:
            S[name].data[:, 0, 1] += rng.normal(scale=0.02, size=len(S[name].mesh))
            S[name].data[:, 1, 0] = S[name].data[:, 0, 1].conj()

    out = project_channel(S, bs, D_WAVE)
    a = out["K(0,pi)"].data[:, 0, 1]
    b = out["K(pi,0)"].data[:, 0, 1]
    assert np.allclose(a, -b, atol=1e-12)          # equal and opposite, exactly
    assert np.abs(a).max() > 1e-3                  # and not merely zeroed


def test_projection_needs_cluster_momenta():
    m = square(t=1.0).to_spinful().reduced_nambu()
    S = BlockGf(mesh=mesh(), gf_struct=m.block_structure().gf_struct)
    with pytest.raises(ValueError, match="no cluster momenta"):
        project_channel(S, m.block_structure(), D_WAVE)


def test_projection_rejects_a_channel_with_no_weight():
    m, bs = plaquette()
    S = physical_sigma(bs, mesh(), units=bs.primitive_units)
    # a bond vector no cluster momentum resolves
    with pytest.raises(ValueError, match="no weight on any cluster momentum"):
        project_channel(S, bs, {(2, 0, 0): 1.0, (0, 2, 0): -1.0})
