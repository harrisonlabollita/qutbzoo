"""Topological Kondo insulator in AB-stacked MoTe2/WSe2.

Reproduces the displacement-field evolution of the gap at hole density nu = 2:
the non-local Fock exchange generates spin loop currents, which reconstruct the
effective bandstructure into a topological Kondo insulator. DMFT treats the
local f-band interaction; everything non-local is Hartree-Fock, and the two
self-consistencies are converged together.

Model (honeycomb moire lattice, f = MoTe2 layer, c = WSe2 layer):

    eps_f(k)   = -2 t_f sum_n cos(k.gamma_n)
    eps_c(k,s) = -2 t_c sum_n cos(k.gamma_n + s 2pi/3)     spin-dependent phase
    V_k        = -t_perp sum_n exp(i k.u_n)                three NN f-c bonds
    xi_f = eps_f - Delta/2 - mu,   xi_c = eps_c + Delta/2 - mu

with U^f_loc (DMFT), and U^c_loc, U^cf_n (NN) and U^f_nn (NNN in f) by HF.

Two things are worth knowing before reading the loop.

**The Fock term at finite displacement is the physics.** U^f_nn's exchange
contribution is the spin loop current: it enters as
``-2 U^f_nn chi^ff sum_n cos(k.gamma_n + s phi^f)``, and a phase ``phi^f != 0``
is what lifts the accidental degeneracy between the two zone corners and opens
the topological gap. Hartree alone gives no gap at all. Nothing seeds it --
``phi^f`` comes out non-zero on its own, because the quantum geometry already
in ``eps_c`` and ``V_k`` makes ``<f^dag_l f_l'>`` complex.

**The impurity carries both orbitals.** ``U^f_loc`` acts on f only, so
``Sigma_cc`` and ``Sigma_fc`` are identically zero and this gives the same
``Sigma_ff`` as the paper's single-orbital f impurity with c folded into the
hybridisation. It is just more expensive: a proper f-only projection would
need a G_loc restricted to the f block, which this package cannot do yet
because f and c are hybridised and therefore share a solver block.

What has been checked without a solver (see the module docstrings for the
library pieces): H(k) reproduces the paper's closed forms for eps_f, eps_c
and |V_k| to 4.5e-14, and the U^f_nn Fock term reproduces the published
``Sigma^f_k = -2 U^f_nn chi^ff sum_n cos(k.gamma_n + s phi^f)`` to 1.0e-12.
Run this with `python -c` on the pieces if you want to re-check.

CAVEAT, found by running the loop with Sigma held at zero: the Hartree part
alone is bistable in nu_f. Between Delta = 40 and 80 meV it jumps from
nu_f ~ 0 straight to nu_f ~ 2, never settling near 1 -- the inter-layer
U^cf_n Hartree is positive feedback on the layer polarisation. The nu_f ~ 1
state the paper works at is stabilised by U^f_loc, i.e. by the DMFT half of
the loop, so this only converges sensibly with the solver in. It is also why
the paper's phase diagram is drawn against nu_f with Delta in an inset: at
fixed Delta the filling is the dependent, and stiff, variable.

Reference parameters are in meV.
Paper: arXiv:2604.11739.
"""

import argparse

import numpy as np
from _dmft_io import save, save_metadata
from triqs.gfs import BlockGf, inverse
from triqs.mesh import MeshImFreq
from triqs.utility import mpi

from qutbzoo import BasisLayout, LatticeModel
from qutbzoo.greens import kmesh
from qutbzoo.interaction import DensityDensity
from qutbzoo.topology import quasiparticle_hamiltonian, spin_chern_number

# --- parameters (meV) -------------------------------------------------------
T_C, T_F, T_PERP = 8.3, 4.0, 2.0
U_F_LOC, U_C_LOC, U_CF_N, U_F_NN = 90.0, 65.0, 45.0, 20.0
A_M = 1.0                       # moire constant; lengths are in units of a_M

# gamma_n = C3z^{n-1} a2: the three next-nearest-neighbour (intra-sublattice)
# translations. u_n = C3z^{n-1} u_1: the three f -> c bonds. u_1 lies inside
# the cell, hence the (0,0,0).
GAMMA = [(0, 1, 0), (-1, -1, 0), (1, 0, 0)]
UBOND = [(0, 0, 0), (0, 1, 0), (-1, 0, 0)]


def build(delta):
    """One-body model at displacement field ``delta``.

    The spin-dependent phase on the c band is why the hoppings are built
    spin-resolved by hand rather than with ``to_spinful()``: the two spins are
    not degenerate copies of one another.
    """
    a1 = A_M * np.array([+np.sqrt(3) / 2, 0.5, 0.0])
    a2 = A_M * np.array([-np.sqrt(3) / 2, 0.5, 0.0])
    units = np.array([a1, a2, [0.0, 0.0, 1.0]])

    layout = BasisLayout((1, 1), has_spin=True,
                         orbital_labels=[{"layer": "f"}, {"layer": "c"}])
    d = layout.dim
    hop = {}

    def add(R, i, j, value):
        R = tuple(R)
        hop.setdefault(R, np.zeros((d, d), complex))[i, j] += value
        minus = tuple(-np.asarray(R))
        hop.setdefault(minus, np.zeros((d, d), complex))[j, i] += np.conj(value)

    f = {s: layout.index(0, 0, spin=s) for s in (0, 1)}
    c = {s: layout.index(1, 0, spin=s) for s in (0, 1)}

    for spin, s in ((0, +1), (1, -1)):            # s_up = +1, s_dn = -1
        for R in GAMMA:
            add(R, f[spin], f[spin], -T_F)
            add(R, c[spin], c[spin], -T_C * np.exp(1j * s * 2 * np.pi / 3))
        for R in UBOND:
            add(R, c[spin], f[spin], -T_PERP)     # V_k : c^dag f

    onsite = np.zeros((d, d), complex)
    for spin in (0, 1):
        onsite[f[spin], f[spin]] = -delta / 2     # f layer
        onsite[c[spin], c[spin]] = +delta / 2     # c layer
    hop[(0, 0, 0)] = hop.get((0, 0, 0), np.zeros((d, d), complex)) + onsite

    return LatticeModel(units=units,
                        site_positions=[[0, 0, 0], [A_M / np.sqrt(3), 0, 0]],
                        hoppings=hop, layout=layout, dimension=2,
                        name="MoTe2/WSe2",
                        # kappa = (1/3, 1/3) for these lattice vectors (a1, a2
                        # at 120 degrees), not the (1/3, -1/3) of qutbzoo's
                        # own hexagonal builders, whose vectors are at 60
                        high_symmetry={"G": (0, 0, 0), "M": (0.5, 0, 0),
                                       "K": (1 / 3, 1 / 3, 0),
                                       "K'": (-1 / 3, -1 / 3, 0)})


def interactions(layout):
    """Local part -> solver; non-local part -> Hartree-Fock.

    The split is the paper's: U^f_loc dynamically, everything else statically.
    """
    f_all, c_all = layout.select(layer="f"), layout.select(layer="c")

    local = DensityDensity(layout).hubbard(U_F_LOC, layer="f")      # -> DMFT
    static = DensityDensity(layout).hubbard(U_C_LOC, layer="c")     # c layer, HF
    for R in UBOND:                                                 # NN f-c
        static = static.between(U_CF_N, f_all, c_all, R=R)
    for R in GAMMA:                                                 # NNN in f
        static = static.between(U_F_NN, f_all, f_all, R=R)
    return local.check(), static.check()


# every displacement the static interaction reaches; hartree_fock() fills in
# the -R partners itself, since rho(-R) = rho(R)^dagger exactly
DISPLACEMENTS = sorted({(0, 0, 0), *GAMMA, *UBOND})


def spectral_gap(h_eff, mu, nk):
    """Indirect gap of the effective Hamiltonian about the chemical potential."""
    e = h_eff.bands(kmesh(2, nk)) - mu
    below, above = e[e < 0], e[e > 0]
    return float(above.min() - below.max()) if below.size and above.size else 0.0


def solve(delta, *, beta, nk, n_iw, n_loops, mix, solver_params, out):
    from triqs_cthyb import Solver

    model0 = build(delta)
    layout = model0.layout
    bs = model0.block_structure()
    local, static = interactions(layout)

    mesh = MeshImFreq(beta=beta, statistic="Fermion", n_iw=n_iw)
    h_int = local.local_operator(bs)
    S = Solver(beta=beta, gf_struct=bs.gf_struct, n_iw=n_iw)

    Sigma = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)
    Sigma.zero()
    model, mu, hf = model0, 0.0, None

    for it in range(n_loops):
        # ---- lattice, with the current static mean field --------------------
        mu, nu = model.find_mu(2.0, mesh, sigma=Sigma, nk=nk,        # nu = 2 holes
                               mu_init=mu, block_structure=bs)
        G = model.gloc(mesh, sigma=Sigma, mu=mu, nk=nk, block_structure=bs)

        # ---- Hartree-Fock, converged together with DMFT ---------------------
        # rho at finite displacement is what the Fock term needs; the U^f_nn
        # exchange on the GAMMA bonds is the spin loop current
        rho = model.density_matrices(mesh, DISPLACEMENTS, sigma=Sigma, mu=mu,
                                     nk=nk, block_structure=bs)
        new_hf = static.hartree_fock(rho, fock=True)
        if hf is not None:                                    # damp, as for Sigma
            new_hf = {R: mix * t + (1 - mix) * hf[R] for R, t in new_hf.items()}
        hf = new_hf
        # add_hoppings, not add_hopping: hf already lists both +R and -R
        model = model0.add_hoppings(hf)

        # ---- impurity -------------------------------------------------------
        S.G0_iw << inverse(inverse(G) + Sigma)
        S.solve(h_int=h_int, **solver_params)
        Sigma << mix * S.Sigma_iw + (1.0 - mix) * Sigma

        h_eff = quasiparticle_hamiltonian(model, Sigma, block_structure=bs)
        gap = spectral_gap(h_eff, mu, nk)
        chi = loop_current(rho, layout)
        n_f = model.occupation(G, block_structure=bs, layer="f")
        n_c = model.occupation(G, block_structure=bs, layer="c")
        mpi.report(f"  iter {it+1}: mu = {mu:+8.3f}  nu = {nu:.4f}  "
                   f"nu_f = {n_f:.3f}  nu_c = {n_c:.3f}  "
                   f"|chi| = {abs(chi):.4f}  phi = {np.angle(chi):+.3f}  "
                   f"gap = {gap:8.4f}")
        save(out, f"delta{delta:.3f}_iter{it}", G_loc=G, Sigma=Sigma, mu=mu,
             density=nu, n_f=n_f, n_c=n_c, gap=gap, chi_ff=chi,
             delta=delta, iteration=it)

    # ---- topology of the converged effective Hamiltonian --------------------
    # H_eff = H_0 + Sigma_HF + Re Sigma(0): an ordinary Hermitian matrix, so
    # the invariant is a band calculation -- no interacting-G formalism. One
    # band per spin is filled at nu = 2, hence bands=[0, 0].
    C_spin, C_up, C_dn = spin_chern_number(h_eff, bands=[0, 0], nk=64)
    return dict(delta=delta, mu=mu, n_f=n_f, n_c=n_c, gap=gap, chi_ff=chi,
                C_up=C_up, C_dn=C_dn, C_spin=C_spin)


def loop_current(rho, layout):
    """``chi^ff exp(i phi^f)``: the f-f bond order on a +gamma_n bond.

    Its phase is the spin loop current -- ``J^s = 4 t_f chi^ff sin phi^f`` --
    and ``phi^f = 0`` means no topological gap however large U^f_nn is.
    """
    f_up = layout.select(layer="f", spin="up")[0]
    return complex(rho[GAMMA[0]][f_up, f_up])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--delta", type=float, nargs="+",
                   default=list(np.linspace(0.0, 120.0, 7)),
                   help="displacement field (meV). The default spans the "
                        "layer-polarisation transition; nu_f is the dependent "
                        "variable here, so check it in the output")
    p.add_argument("--beta", type=float, default=20.0,
                   help="1/T in 1/meV (20 is T = 0.58 K; the paper's TKI "
                        "survives to ~10-15 K, i.e. beta down to ~1)")
    p.add_argument("--nk", type=int, default=24)
    # The Matsubara cutoff must comfortably exceed the spread of H - mu, and
    # the Hartree shift here is ~250 meV: n_iw = 4096 at beta = 20 puts the
    # largest frequency at 1287 meV, which reproduces a direct Fermi-sum
    # density to 3e-6. Too short a mesh does not degrade gracefully -- it
    # returns negative densities and find_mu raises.
    p.add_argument("--n-iw", dest="n_iw", type=int, default=4096)
    p.add_argument("--n-loops", dest="n_loops", type=int, default=20)
    p.add_argument("--mix", type=float, default=0.3)
    p.add_argument("--out", default="tmd_tki.h5")
    args = p.parse_args()

    solver_params = dict(n_cycles=int(1e7 / max(mpi.size, 1)), n_warmup_cycles=10000,
                         length_cycle=200, move_double=True, perform_tail_fit=True,
                         fit_min_w=20.0, fit_max_w=40.0)

    mpi.report(f"MoTe2/WSe2 TKI: t_c={T_C}, t_f={T_F}, t_perp={T_PERP} meV; "
               f"U_f={U_F_LOC}, U_c={U_C_LOC}, U_cf={U_CF_N}, U_fnn={U_F_NN} meV")
    mpi.report(f"beta = {args.beta} /meV  (T = {1/args.beta:.4f} meV "
               f"= {11.604/args.beta:.2f} K)\n")
    save_metadata(args.out, beta=args.beta, nk=args.nk, t_c=T_C, t_f=T_F,
                  t_perp=T_PERP, U_f_loc=U_F_LOC, U_c_loc=U_C_LOC,
                  U_cf_n=U_CF_N, U_f_nn=U_F_NN, delta_grid=np.array(args.delta))

    results = []
    for delta in args.delta:
        mpi.report(f"Delta = {delta:.3f} meV")
        results.append(solve(delta, beta=args.beta, nk=args.nk, n_iw=args.n_iw,
                             n_loops=args.n_loops, mix=args.mix,
                             solver_params=solver_params, out=args.out))

    mpi.report("\n  Delta     nu_f      gap    |chi|      phi   C_up   C_dn  C_spin")
    for r in results:
        mpi.report(f"  {r['delta']:6.2f} {r['n_f']:8.3f} {r['gap']:8.4f} "
                   f"{abs(r['chi_ff']):8.4f} {np.angle(r['chi_ff']):+8.3f} "
                   f"{r['C_up']:6.1f} {r['C_dn']:6.1f} {r['C_spin']:7.1f}")
    mpi.report("\nA topological Kondo insulator is a nonzero spin Chern number with a "
               "full gap; the gap closing marks the transition to the trivial side. "
               "A phi that converges to zero means no loop current and no gap, "
               "whatever U^f_nn is.")


if __name__ == "__main__":
    main()
