"""Wannier90 reader tests.

Every test writes its own ``_hr.dat`` from a model whose H(k) is already
known, reads it back, and compares -- so the reference is a qutbzoo model
rather than a stored file, and the tests do not depend on a DFT run being
available.

Two of the checks exist because the corresponding mistakes are invisible in a
band structure: dropping the Wigner-Seitz degeneracy weights, and building
H(R) from the line order instead of each line's own (m, n) labels. The second
gives H(R)^T, hence H(k) -> H(-k), which leaves every eigenvalue unchanged.
"""

import numpy as np
import pytest

from _models import complex_chain, haldane_like
from qutbzoo import honeycomb, square
from qutbzoo.wannier90 import read_hr_dat, read_wannier90

W90_ORDER = "w90"


def write_hr_dat(filename, hoppings, n_wann, deg=None, order=W90_ORDER, seed=0):
    """Write a Wannier90 ``_hr.dat``.

    The file stores ``deg(R) * H(R)``, since a reader is meant to divide the
    weight back out. ``order`` controls the ordering of the (m, n) lines
    within an R block: ``"w90"`` is Wannier90's own (m fastest), ``"reshape"``
    puts n fastest, and ``"shuffled"`` randomises it. All three carry the same
    labels, so all three must read back identically.
    """
    Rs = sorted(hoppings)
    deg = deg or {}
    weights = [deg.get(R, 1) for R in Rs]

    out = ["written by a qutbzoo test\n", f"{n_wann:12d}\n", f"{len(Rs):12d}\n"]
    for start in range(0, len(weights), 15):
        out.append("".join(f"{w:5d}" for w in weights[start:start + 15]) + "\n")

    rng = np.random.default_rng(seed)
    for R, weight in zip(Rs, weights):
        H = np.asarray(hoppings[R]) * weight
        if order == "reshape":
            pairs = [(m, n) for m in range(n_wann) for n in range(n_wann)]
        else:
            pairs = [(m, n) for n in range(n_wann) for m in range(n_wann)]
        if order == "shuffled":
            rng.shuffle(pairs)
        for m, n in pairs:
            out.append(
                f"{R[0]:5d}{R[1]:5d}{R[2]:5d}{m + 1:5d}{n + 1:5d}"
                f"{H[m, n].real:22.12f}{H[m, n].imag:22.12f}\n"
            )
    with open(filename, "w") as fd:
        fd.writelines(out)


def write_tb_dat(filename, units):
    with open(filename, "w") as fd:
        fd.write("written by a qutbzoo test\n")
        for row in np.asarray(units):
            fd.write("  ".join(f"{x:20.12f}" for x in row) + "\n")


def write_win(filename, fractional_centres):
    with open(filename, "w") as fd:
        fd.write("begin projections\n")
        for centre in fractional_centres:
            fd.write("f=" + ",".join(f"{x}" for x in centre) + ":dxy\n")
        fd.write("end projections\n")


def lay_out(tmp_path, model, seed="test", deg=None, order=W90_ORDER, centres=None):
    """Write a full Wannier90 set for ``model`` and return the directory."""
    write_hr_dat(tmp_path / f"{seed}_hr.dat", model.hoppings, model.layout.dim,
                 deg=deg, order=order)
    write_tb_dat(tmp_path / f"{seed}_tb.dat", model.units)
    if centres is not None:
        write_win(tmp_path / f"{seed}.win", centres)
    return str(tmp_path)


def assert_same_hk(a, b, atol=1e-9, n=30):
    rng = np.random.default_rng(1)
    worst = max(np.max(np.abs(a.hk(k) - b.hk(k))) for k in rng.uniform(-1, 1, (n, 3)))
    assert worst < atol, worst


# --- round trip -------------------------------------------------------------


@pytest.mark.parametrize("build", [square, honeycomb, complex_chain, haldane_like])
def test_round_trip_reproduces_hk(tmp_path, build):
    """Writing a model out and reading it back must give the same H(k)."""
    model = build() if build in (complex_chain, haldane_like) else build(t=1.0)
    path = lay_out(tmp_path, model)
    got = read_wannier90("test", path, dimension=model.dimension)
    assert got.layout.dim == model.layout.dim
    assert_same_hk(got, model)


def test_lattice_vectors_come_back_from_tb_dat(tmp_path):
    model = honeycomb(t=1.0)
    path = lay_out(tmp_path, model)
    assert np.allclose(read_wannier90("test", path, dimension=2).units,
                       model.units, atol=1e-9)


# --- the two silent mistakes ------------------------------------------------


def test_degeneracy_weights_are_divided_out(tmp_path):
    """The file stores deg(R) H(R); ignoring the weight block leaves those
    hoppings too large by deg. Half the displacements here carry deg = 2, and
    the model must come back unchanged."""
    model = haldane_like()
    deg = {R: (2 if i % 2 else 1) for i, R in enumerate(sorted(model.hoppings))}
    assert 2 in deg.values()
    path = lay_out(tmp_path, model, deg=deg)
    assert_same_hk(read_wannier90("test", path, dimension=2), model)


def test_ignoring_degeneracy_weights_would_be_caught(tmp_path):
    """Guard on the guard: with deg = 2 everywhere, a reader that skipped the
    weights would return exactly 2 H(R), so the test above has real teeth."""
    model = haldane_like()
    deg = dict.fromkeys(model.hoppings, 2)
    path = lay_out(tmp_path, model, deg=deg)
    hoppings, _ = read_hr_dat(f"{path}/test_hr.dat")
    for R, t in model.hoppings.items():
        assert np.allclose(hoppings[R], t, atol=1e-9)
        assert not np.allclose(hoppings[R], 2 * t, atol=1e-6) or np.allclose(t, 0)


@pytest.mark.parametrize("order", ["w90", "reshape", "shuffled"])
def test_matrix_is_built_from_the_mn_labels_not_the_line_order(tmp_path, order):
    """Each line carries its own (m, n), so any ordering of the lines within
    an R block must read back identically.

    This is the transpose check. A parser that reshapes the block instead of
    reading the labels gets H(R)^T whenever the fast index is m -- and since
    H(R)^T = conj(H(-R)), that is H(k) -> H(-k): every eigenvalue survives, so
    a band structure looks perfect. The model here has a deliberately
    asymmetric H(R), without which the mistake cannot be seen at all.
    """
    model = haldane_like()
    asym = max(np.max(np.abs(t - t.T)) for t in model.hoppings.values())
    assert asym > 0.1, "the reference model must have asymmetric H(R)"

    path = lay_out(tmp_path, model, order=order)
    assert_same_hk(read_wannier90("test", path, dimension=2), model)


def test_a_transposed_read_would_change_hk_but_not_the_bands(tmp_path):
    """Demonstrates why the test above cannot be an eigenvalue comparison."""
    model = haldane_like()
    path = lay_out(tmp_path, model)
    got = read_wannier90("test", path, dimension=2)
    flipped = got._replace(hoppings={R: t.T for R, t in got.hoppings.items()})

    rng = np.random.default_rng(2)
    ks = rng.uniform(-1, 1, (20, 3)) * np.array([1, 1, 0])
    assert max(np.max(np.abs(flipped.hk(k) - got.hk(k))) for k in ks) > 0.1
    assert max(np.max(np.abs(np.sort(np.linalg.eigvalsh(flipped.hk(k)))
                             - np.sort(np.linalg.eigvalsh(got.hk(k)))))
               for k in ks) < 1e-10


# --- layout from the Wannier centres ---------------------------------------


def test_centres_group_into_sites(tmp_path):
    """Wannier functions sharing a centre are the orbitals of one site --
    three t2g functions on one transition-metal atom, say."""
    # deliberately non-identity, non-orthogonal lattice vectors: with the
    # identity the fractional-to-cartesian conversion is a no-op and this
    # test cannot see whether it happened at all
    units = np.array([[3.1, 0.0, 0.0], [1.4, 2.7, 0.0], [0.0, 0.0, 5.2]])
    model = square(t=1.0)
    six = model._replace(
        units=units,
        hoppings={R: np.kron(np.eye(6), t) for R, t in model.hoppings.items()},
        layout=type(model.layout)((6,)),
        site_positions=[[0.0, 0.0, 0.0]],
    )
    centres = [[0.5, 0.5, 0.5]] * 3 + [[0.0, 0.0, 0.0]] * 3
    path = lay_out(tmp_path, six, centres=centres)

    got = read_wannier90("test", path)
    assert got.layout.orbitals_per_site == (3, 3)
    assert got.layout.n_sites == 2
    # fractional -> cartesian through the lattice vectors
    assert np.allclose(got.site_positions[0], np.array([0.5, 0.5, 0.5]) @ six.units)
    assert np.allclose(got.site_positions[1], 0.0)


def test_no_win_file_gives_a_single_site(tmp_path):
    model = honeycomb(t=1.0)
    got = read_wannier90("test", lay_out(tmp_path, model), dimension=2)
    assert got.layout.orbitals_per_site == (2,)
    assert np.allclose(got.site_positions, 0.0)


def test_interleaved_centres_are_rejected(tmp_path):
    """Grouping those into sites would need the basis permuted, which would no
    longer match the hopping matrices -- so it raises rather than guessing."""
    model = honeycomb(t=1.0)
    path = lay_out(tmp_path, model, centres=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    read_wannier90("test", path, dimension=2)            # contiguous: fine

    four = model._replace(
        hoppings={R: np.kron(np.eye(2), t) for R, t in model.hoppings.items()},
        layout=type(model.layout)((4,)),
        site_positions=[[0.0, 0.0, 0.0]],
    )
    path = lay_out(tmp_path, four, seed="inter",
                   centres=[[0.0, 0, 0], [0.5, 0, 0], [0.0, 0, 0], [0.5, 0, 0]])
    with pytest.raises(ValueError, match="revisit the centre"):
        read_wannier90("inter", path, dimension=2)


def test_centre_count_must_match(tmp_path):
    model = honeycomb(t=1.0)
    path = lay_out(tmp_path, model, centres=[[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="projections in the .win"):
        read_wannier90("test", path, dimension=2)


# --- hermiticity and dimension ---------------------------------------------


def test_small_non_hermiticity_is_symmetrised(tmp_path):
    """A disentangled fit is Hermitian only to ~1e-8, while LatticeModel
    checks at 1e-12, so the reader has to close that gap itself."""
    model = honeycomb(t=1.0)
    broken = {R: t.copy() for R, t in model.hoppings.items()}
    broken[(1, 0, 0)] = broken[(1, 0, 0)] + 1e-9

    write_hr_dat(tmp_path / "test_hr.dat", broken, model.layout.dim)
    write_tb_dat(tmp_path / "test_tb.dat", model.units)
    got = read_wannier90("test", str(tmp_path), dimension=2)     # must not raise
    got.check_hermiticity(atol=1e-12)


def test_large_non_hermiticity_raises(tmp_path):
    model = honeycomb(t=1.0)
    broken = {R: t.copy() for R, t in model.hoppings.items()}
    broken[(1, 0, 0)] = broken[(1, 0, 0)] + 0.3

    write_hr_dat(tmp_path / "test_hr.dat", broken, model.layout.dim)
    write_tb_dat(tmp_path / "test_tb.dat", model.units)
    with pytest.raises(ValueError, match="non-Hermitian by"):
        read_wannier90("test", str(tmp_path), dimension=2)


def test_symmetrise_can_be_turned_off(tmp_path):
    model = honeycomb(t=1.0)
    broken = {R: t.copy() for R, t in model.hoppings.items()}
    broken[(1, 0, 0)] = broken[(1, 0, 0)] + 1e-9
    write_hr_dat(tmp_path / "test_hr.dat", broken, model.layout.dim)
    write_tb_dat(tmp_path / "test_tb.dat", model.units)
    with pytest.raises(ValueError, match="Hermitian conjugates"):
        read_wannier90("test", str(tmp_path), dimension=2, symmetrize=False)


def test_dimension_below_three_must_have_no_weight_there(tmp_path):
    """Wannier90 always writes three periodic directions, so dropping one has
    to be checked rather than assumed."""
    model = honeycomb(t=1.0)
    with_z = {R: t.copy() for R, t in model.hoppings.items()}
    z = np.array([[0.2, 0.0], [0.0, 0.2]], dtype=complex)
    with_z[(0, 0, 1)] = z
    with_z[(0, 0, -1)] = z.conj().T

    write_hr_dat(tmp_path / "test_hr.dat", with_z, model.layout.dim)
    write_tb_dat(tmp_path / "test_tb.dat", model.units)
    with pytest.raises(ValueError, match="hop along a dropped direction"):
        read_wannier90("test", str(tmp_path), dimension=2)
    read_wannier90("test", str(tmp_path), dimension=3)           # fine in 3d


# --- file handling ----------------------------------------------------------


def test_missing_files_say_which(tmp_path):
    with pytest.raises(FileNotFoundError, match="no Wannier90 Hamiltonian"):
        read_wannier90("absent", str(tmp_path))

    model = honeycomb(t=1.0)
    write_hr_dat(tmp_path / "test_hr.dat", model.hoppings, model.layout.dim)
    with pytest.raises(FileNotFoundError, match="no lattice vectors"):
        read_wannier90("test", str(tmp_path), dimension=2)
    # ... unless they are supplied directly
    read_wannier90("test", str(tmp_path), dimension=2, units=model.units)


def test_a_truncated_file_is_reported(tmp_path):
    model = honeycomb(t=1.0)
    name = tmp_path / "test_hr.dat"
    write_hr_dat(name, model.hoppings, model.layout.dim)
    lines = open(name).readlines()
    open(name, "w").writelines(lines[:-4])                # lose the last rows
    with pytest.raises(ValueError, match="truncated"):
        read_hr_dat(str(name))


def test_explicit_layout_overrides_the_grouping(tmp_path):
    model = honeycomb(t=1.0)
    path = lay_out(tmp_path, model)
    layout = type(model.layout)((1, 1))
    got = read_wannier90("test", path, dimension=2, layout=layout)
    assert got.layout.orbitals_per_site == (1, 1)
    with pytest.raises(ValueError, match="layout has dimension"):
        read_wannier90("test", path, dimension=2, layout=type(model.layout)((3,)))


def write_wout(filename, units, centres):
    """A minimal .wout carrying lattice vectors and a Final State block."""
    with open(filename, "w") as fd:
        fd.write(" Lattice Vectors (Ang)\n")
        for i, row in enumerate(np.asarray(units)):
            fd.write(f"  a_{i+1}  " + "  ".join(f"{x:14.8f}" for x in row) + "\n")
        fd.write("\n Final State\n")
        for i, c in enumerate(centres):
            fd.write(f"  WF centre and spread {i+1:4d}  ( {c[0]:12.6f},"
                     f" {c[1]:12.6f}, {c[2]:12.6f} )     1.00000000\n")
        fd.write("  Sum of centres and spreads (  0.0, 0.0, 0.0 )   1.0\n")


def test_minimised_centres_are_preferred_over_the_nominal_ones(tmp_path):
    """The .win holds the projection sites the run *started* from; the .wout
    holds where the Wannier functions actually ended up. For bond-centred
    functions those differ, and only the latter are the real positions."""
    units = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
    model = honeycomb(t=1.0)._replace(units=units)
    write_hr_dat(tmp_path / "test_hr.dat", model.hoppings, model.layout.dim)
    write_win(tmp_path / "test.win", [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])

    # nominal: sites at 0 and 2 Angstrom along x
    got = read_wannier90("test", str(tmp_path), dimension=2, units=units)
    assert np.allclose(got.site_positions[1], [2.0, 0.0, 0.0])

    # the run actually relaxed the second function to 1.3 Angstrom
    write_wout(tmp_path / "test.wout", units,
               [[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]])
    got = read_wannier90("test", str(tmp_path), dimension=2, units=units)
    assert np.allclose(got.site_positions[1], [1.3, 0.0, 0.0])
    assert got.layout.orbitals_per_site == (1, 1)


def test_centres_at_the_same_place_group_even_when_read_from_wout(tmp_path):
    units = np.eye(3) * 4.0
    model = honeycomb(t=1.0)._replace(units=units)
    write_hr_dat(tmp_path / "test_hr.dat", model.hoppings, model.layout.dim)
    write_wout(tmp_path / "test.wout", units, [[1.0, 0.0, 0.0]] * 2)
    got = read_wannier90("test", str(tmp_path), dimension=2, units=units)
    assert got.layout.orbitals_per_site == (2,)
    assert np.allclose(got.site_positions[0], [1.0, 0.0, 0.0])


def test_centre_tol_controls_the_grouping(tmp_path):
    """Two functions 0.05 Ang apart are one site only under a loose tolerance."""
    units = np.eye(3) * 4.0
    model = honeycomb(t=1.0)._replace(units=units)
    write_hr_dat(tmp_path / "test_hr.dat", model.hoppings, model.layout.dim)
    write_wout(tmp_path / "test.wout", units, [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]])

    tight = read_wannier90("test", str(tmp_path), dimension=2, units=units)
    assert tight.layout.orbitals_per_site == (1, 1)
    loose = read_wannier90("test", str(tmp_path), dimension=2, units=units,
                           centre_tol=0.1)
    assert loose.layout.orbitals_per_site == (2,)


# --- the Hamiltonian from a _tb.dat -----------------------------------------


def write_full_tb_dat(filename, hoppings, n_wann, units, centres=None, deg=None):
    """Write a complete ``_tb.dat``: header, H(R) blocks, position blocks.

    Like ``_hr.dat``, the file stores ``deg(R) H(R)``. The position blocks
    carry the centres on the ``R = 0`` diagonal and deliberate junk everywhere
    else, so a reader that picked up the wrong element would be caught.
    """
    Rs = sorted(hoppings)
    deg = deg or {}
    weights = [deg.get(R, 1) for R in Rs]

    out = ["written by a qutbzoo test\n"]
    for row in np.asarray(units):
        out.append("  ".join(f"{x:20.12f}" for x in row) + "\n")
    out += [f"{n_wann:12d}\n", f"{len(Rs):12d}\n"]
    for start in range(0, len(weights), 15):
        out.append("".join(f"{w:5d}" for w in weights[start:start + 15]) + "\n")

    for R, weight in zip(Rs, weights):
        H = np.asarray(hoppings[R]) * weight
        out.append("\n")
        out.append(f"{R[0]:5d}{R[1]:5d}{R[2]:5d}\n")
        for n in range(n_wann):
            for m in range(n_wann):
                out.append(f"{m + 1:5d}{n + 1:5d}"
                           f"{H[m, n].real:22.12f}{H[m, n].imag:22.12f}\n")

    centres = np.zeros((n_wann, 3)) if centres is None else np.asarray(centres)
    for R in Rs:
        out.append("\n")
        out.append(f"{R[0]:5d}{R[1]:5d}{R[2]:5d}\n")
        for n in range(n_wann):
            for m in range(n_wann):
                on_site = (R == (0, 0, 0)) and m == n
                r = centres[m] if on_site else np.full(3, -7.5)
                out.append(f"{m + 1:5d}{n + 1:5d}" + "".join(
                    f"{value:22.12f}{0.0:22.12f}" for value in r) + "\n")

    with open(filename, "w") as fd:
        fd.writelines(out)


@pytest.mark.parametrize("build", [square, honeycomb, complex_chain, haldane_like])
def test_tb_dat_round_trip_reproduces_hk(tmp_path, build):
    """With no _hr.dat present, the Hamiltonian comes from the _tb.dat."""
    model = build() if build in (complex_chain, haldane_like) else build(t=1.0)
    write_full_tb_dat(tmp_path / "test_tb.dat", model.hoppings,
                      model.layout.dim, model.units)
    got = read_wannier90("test", str(tmp_path), dimension=model.dimension)
    assert got.layout.dim == model.layout.dim
    assert np.allclose(got.units, model.units, atol=1e-9)
    assert_same_hk(got, model)


@pytest.mark.parametrize("order", ["w90", "reshape"])
def test_tb_dat_is_built_from_the_mn_labels(tmp_path, order):
    """The transpose trap again: H(R) must come from each line's (m, n)."""
    model = haldane_like()
    assert max(np.max(np.abs(t - t.T)) for t in model.hoppings.values()) > 0.1
    hoppings = ({R: t.T for R, t in model.hoppings.items()}
                if order == "reshape" else model.hoppings)
    write_full_tb_dat(tmp_path / "test_tb.dat", hoppings, model.layout.dim,
                      model.units)
    got = read_wannier90("test", str(tmp_path), dimension=2)
    expected = model if order == "w90" else model._replace(hoppings=hoppings)
    assert_same_hk(got, expected)


def test_tb_dat_degeneracy_weights_are_divided_out(tmp_path):
    """Same weight convention as the _hr.dat, and it is not optional: RuO2 has
    98 of 539 displacements at deg = 2. Half of these carry deg = 4."""
    model = haldane_like()
    deg = {R: (4 if i % 2 else 1) for i, R in enumerate(sorted(model.hoppings))}
    write_full_tb_dat(tmp_path / "test_tb.dat", model.hoppings,
                      model.layout.dim, model.units, deg=deg)
    assert_same_hk(read_wannier90("test", str(tmp_path), dimension=2), model)


def test_tb_dat_centres_become_sites(tmp_path):
    """The reason to prefer a _tb.dat: it is the only file that carries the
    hoppings *and* the centres, and the centres are what make "site" mean
    "layer" for a trilayer fit rather than collapsing three layers into one
    site with three orbitals."""
    model = square(t=1.0)
    layers = np.array([[0.0, 0.0, -0.07], [0.0, 0.0, 3.16], [0.0, 0.0, 6.4]])
    three = model._replace(
        hoppings={R: np.kron(np.eye(3), t) for R, t in model.hoppings.items()},
        layout=type(model.layout)((3,)),
    # a layer-dependent on-site energy, as the real trilayer has (13.669 eV on
    # the inner layer against 13.709 on the outer): it also puts an R = 0 block
    # in the file, which is where the centres live
    ).add_onsite(np.diag([0.1, 0.2, 0.3]))
    write_full_tb_dat(tmp_path / "test_tb.dat", three.hoppings, 3,
                      three.units, centres=layers)
    got = read_wannier90("test", str(tmp_path), dimension=2)
    assert got.layout.orbitals_per_site == (1, 1, 1)
    assert got.layout.n_sites == 3
    assert np.allclose(got.site_positions, layers, atol=1e-9)


def test_tb_dat_centres_at_one_place_give_one_site(tmp_path):
    """Guard on the guard above: the grouping has to follow the centres, not
    the file having been a _tb.dat."""
    model = square(t=1.0)
    three = model._replace(
        hoppings={R: np.kron(np.eye(3), t) for R, t in model.hoppings.items()},
        layout=type(model.layout)((3,)),
    ).add_onsite(np.diag([0.1, 0.2, 0.3]))
    write_full_tb_dat(tmp_path / "test_tb.dat", three.hoppings, 3, three.units,
                      centres=np.zeros((3, 3)))
    got = read_wannier90("test", str(tmp_path), dimension=2)
    assert got.layout.orbitals_per_site == (3,)


def test_hr_dat_is_preferred_when_both_are_present(tmp_path):
    """Documented precedence: the _tb.dat supplies the Hamiltonian only when
    there is no _hr.dat. Written here from two *different* models, so the
    precedence is observable rather than assumed."""
    from_hr = square(t=1.0)
    from_tb = square(t=2.0)
    write_hr_dat(tmp_path / "test_hr.dat", from_hr.hoppings, from_hr.layout.dim)
    write_full_tb_dat(tmp_path / "test_tb.dat", from_tb.hoppings,
                      from_tb.layout.dim, from_tb.units)
    got = read_wannier90("test", str(tmp_path), dimension=2)
    assert_same_hk(got, from_hr)


def test_a_truncated_tb_dat_is_reported(tmp_path):
    model = honeycomb(t=1.0)
    name = tmp_path / "test_tb.dat"
    write_full_tb_dat(name, model.hoppings, model.layout.dim, model.units)
    lines = open(name).readlines()
    open(name, "w").writelines(lines[:len(lines) // 3])
    with pytest.raises(ValueError, match="truncated|expected"):
        read_wannier90("test", str(tmp_path), dimension=2)


def test_tb_dat_without_an_R0_position_block_gives_one_site(tmp_path):
    """No R = 0 block means no centres were reported. Reading that as three
    functions at the origin would be a grouping claim made from missing data,
    so the reader returns None and the layout falls back to a single site."""
    from qutbzoo.wannier90 import read_tb_dat

    model = square(t=1.0)                       # no on-site term, so no R = 0
    three = model._replace(
        hoppings={R: np.kron(np.eye(3), t) for R, t in model.hoppings.items()},
        layout=type(model.layout)((3,)),
    )
    assert (0, 0, 0) not in three.hoppings
    write_full_tb_dat(tmp_path / "test_tb.dat", three.hoppings, 3, three.units,
                      centres=np.array([[0, 0, 0], [0, 0, 3.1], [0, 0, 6.2]]))
    assert read_tb_dat(str(tmp_path / "test_tb.dat"))[3] is None
    got = read_wannier90("test", str(tmp_path), dimension=2)
    assert got.layout.orbitals_per_site == (3,)
