"""Magnetic phase diagram of the anisotropic triangular Hubbard model.

Reproduces the (U/t, t'/t) plane at half filling, with DMFT in place of the
Gutzwiller approximation: at each point the spiral wavevector is scanned and
the ground state chosen by *total energy*, giving the ordering vector q_min
and hence PM / AFM / spiral.

    # generate (resumable -- rerunning skips points already in the archive)
    mpirun -n 32 python examples/spiral_phase_diagram.py --out pd.h5
    # then render
    python examples/spiral_phase_diagram.py --out pd.h5 --plot

Parameterisation. The classical ordering vector of this lattice lies along
``q = (Q, -Q)``: minimising ``J(q) = 2J[cos 2pi q1 + cos 2pi q2] +
2J' cos 2pi(q1 - q2)`` gives ``sin(2 pi Q)[J + 2J' cos(2 pi Q)] = 0``, so

    Q = 1/2                      (M point, Neel)   for  t'/t <= 1/sqrt(2)
    cos(2 pi Q) = -t^2/(2 t'^2)  (spiral)          for  t'/t >  1/sqrt(2)

reaching Q = 1/3 (the K point) at t' = t. Plotted as ``2Q``, which runs from
1.0 at M to 0.667 at K -- the colour axis of the reference figure. The
spiral onset at ``t'/t = 1/sqrt(2) = 0.707`` is a cheap check that the whole
setup is right: it should show up as the AFM/spiral boundary becoming
vertical at large U.

Cost. Every (U, t', Q) is a full DMFT convergence, so the default grid is
already thousands of solves. It is worth starting from ``--quick``, then a
single ``--tp`` cut, before committing to the plane. Each Q continues from
the previous one's self-energy, which cuts the iterations needed
substantially.
"""

import argparse
import itertools
import os

import numpy as np
from _dmft_io import save, save_metadata
from h5 import HDFArchive
from triqs.gfs import BlockGf, inverse
from triqs.mesh import MeshImFreq
from triqs.utility import mpi

from qutbzoo import triangular
from qutbzoo.interaction import DensityDensity

MOMENT_THRESHOLD = 0.05      # below this the state is called paramagnetic


def classical_Q(tp, t=1.0):
    """Large-U prediction for the ordering wavevector. See the module docstring."""
    if tp <= 0:
        return 0.5
    x = -(t**2) / (2 * tp**2)
    return 0.5 if abs(x) > 1 else float(np.arccos(x) / (2 * np.pi))


def spiral_model(t, tp, Q):
    """Rotated-frame model at q = (Q, -Q), and the block structure it needs.

    H stays spin-diagonal -- the spiral only phases the hoppings -- so the
    inferred blocking would separate up from down. The order parameter is
    transverse in this frame, i.e. a spin off-diagonal self-energy, which
    needs the two merged.
    """
    m = triangular(t=t, tp=tp).to_spinful().spiral([Q, -Q, 0.0])
    return m, m.block_structure(merge=[[0, 1]])


def converge(U, tp, Q, *, beta, nk, n_iw, n_loops, mix, seed, solver_params,
             sigma_start=None, t=1.0):
    """One DMFT solution. Returns energy, moment, mu and the final Sigma."""
    from triqs_cthyb import Solver

    mesh = MeshImFreq(beta=beta, statistic="Fermion", n_iw=n_iw)
    m, bs = spiral_model(t, tp, Q)
    h_int = DensityDensity(m.layout).hubbard(U).local_operator(bs)
    S = Solver(beta=beta, gf_struct=bs.gf_struct, n_iw=n_iw)

    Sigma = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)
    if sigma_start is not None:
        Sigma << sigma_start                 # continue from the previous Q
    else:
        Sigma.zero()
        Sigma["ud"].data[:, 0, 1] = seed     # transverse: seeds the spiral
        Sigma["ud"].data[:, 1, 0] = seed
        Sigma["ud"].data[:, 0, 0] += 0.5 * U
        Sigma["ud"].data[:, 1, 1] += 0.5 * U

    mu = 0.0
    for _ in range(n_loops):
        mu, n = m.find_mu(1.0, mesh, sigma=Sigma, nk=nk, mu_init=mu,
                          block_structure=bs)          # half filling
        G = m.gloc(mesh, sigma=Sigma, mu=mu, nk=nk, block_structure=bs)
        S.G0_iw << inverse(inverse(G) + Sigma)
        S.solve(h_int=h_int, **solver_params)
        # linear mixing: without it a symmetry-broken solution oscillates
        # rather than settling, and the energy comparison across Q is noise
        Sigma << mix * S.Sigma_iw + (1.0 - mix) * Sigma

    e_tot, e_kin, e_pot = m.total_energy(mesh, Sigma, mu=mu, nk=nk,
                                         block_structure=bs, G=G)
    moment = float(np.linalg.norm(m.magnetization(G, block_structure=bs)))
    return dict(energy=e_tot, e_kin=e_kin, e_pot=e_pot, moment=moment,
                mu=mu, density=n), Sigma


def point_key(U, tp, Q):
    return f"U{U:.4f}_tp{tp:.4f}_Q{Q:.5f}"


def existing_keys(path):
    """Keys already in the archive, so a rerun resumes instead of redoing."""
    if not mpi.is_master_node() or not os.path.exists(path):
        return set()
    with HDFArchive(path, "r") as A:
        return set(A.keys())


def generate(args):
    Us = np.array(args.U, dtype=float)
    tps = np.array(args.tp, dtype=float)
    Qs = np.linspace(args.qmin, 0.5, args.nq)

    done = mpi.bcast(existing_keys(args.out))
    total = len(Us) * len(tps) * len(Qs)
    mpi.report(f"anisotropic triangular Hubbard, half filling, beta={args.beta}")
    mpi.report(f"grid: {len(Us)} U x {len(tps)} t' x {len(Qs)} Q = {total} DMFT points")
    mpi.report(f"already in {args.out}: {len(done & set(
        point_key(u, tp, q) for u, tp, q in itertools.product(Us, tps, Qs)))}")
    save_metadata(args.out, beta=args.beta, nk=args.nk, n_iw=args.n_iw,
                  n_loops=args.n_loops, mix=args.mix, U_grid=Us, tp_grid=tps,
                  Q_grid=Qs, filling=1.0)

    for tp in tps:
        for U in Us:
            sigma = None                       # warm-start along the Q scan
            mpi.report(f"\nU/t = {U:.3f}, t'/t = {tp:.3f}  "
                       f"(classical Q -> {classical_Q(tp):.4f})")
            for Q in Qs:
                key = point_key(U, tp, Q)
                if key in done and not args.force:
                    mpi.report(f"   Q = {Q:.4f}  (cached)")
                    continue
                res, sigma = converge(
                    U, tp, Q, beta=args.beta, nk=args.nk, n_iw=args.n_iw,
                    n_loops=args.n_loops, mix=args.mix, seed=args.seed,
                    solver_params=solver_params(args), sigma_start=sigma)
                mpi.report(f"   Q = {Q:.4f}  E = {res['energy']:+.6f}  "
                           f"m = {res['moment']:.4f}  mu = {res['mu']:+.4f}")
                save(args.out, key, U=U, tp=tp, Q=Q, **res)
                done.add(key)


def solver_params(args):
    if args.quick:
        return dict(n_cycles=400, n_warmup_cycles=200, length_cycle=10)
    return dict(n_cycles=args.n_cycles, n_warmup_cycles=5000,
                length_cycle=int(2 * args.beta), move_double=True)


def collect(path):
    """Read the archive into ``{(U, tp): [(Q, energy, moment), ...]}``."""
    out = {}
    with HDFArchive(path, "r") as A:
        for key in A.keys():
            # point groups only: "U_grid" and friends are metadata and also
            # start with "U"
            if not (key.startswith("U") and "_tp" in key and "_Q" in key):
                continue
            g = A[key]
            out.setdefault((float(g["U"]), float(g["tp"])), []).append(
                (float(g["Q"]), float(g["energy"]), float(g["moment"]))
            )
    return {k: sorted(v) for k, v in out.items()}


def classify(scan):
    """``(Q_min, moment, phase)`` from one (U, t') energy-vs-Q scan.

    The moment is checked *before* the energy: in the paramagnet the energy
    is flat in Q, so its argmin is noise rather than an ordering vector.
    """
    Qs = np.array([s[0] for s in scan])
    E = np.array([s[1] for s in scan])
    M = np.array([s[2] for s in scan])
    if M.max() < MOMENT_THRESHOLD:
        return float("nan"), M.max(), "PM"
    i = int(np.argmin(E))
    phase = "AFM" if abs(Qs[i] - 0.5) < 1e-6 else "spiral"
    return float(Qs[i]), float(M[i]), phase


def plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = collect(args.out)
    Us = sorted({k[0] for k in data})
    tps = sorted({k[1] for k in data})
    grid = np.full((len(tps), len(Us)), np.nan)
    pm = np.zeros_like(grid, dtype=bool)
    for (U, tp), scan in data.items():
        i, j = tps.index(tp), Us.index(U)
        Q, _, phase = classify(scan)
        pm[i, j] = phase == "PM"
        grid[i, j] = 2 * Q                     # the figure's axis is 2Q

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    mesh = ax.pcolormesh(Us, tps, np.ma.masked_invalid(grid), cmap="spring_r",
                         vmin=0.60, vmax=1.00, shading="nearest")
    ax.pcolormesh(Us, tps, np.ma.masked_where(~pm, np.ones_like(grid)),
                  cmap="Greens", vmin=0, vmax=2, shading="nearest")
    ax.axhline(1 / np.sqrt(2), color="0.3", ls=":", lw=1,
               label=r"classical spiral onset $t'/t=1/\sqrt{2}$")
    cb = fig.colorbar(mesh, ax=ax, label=r"$q_{min}$  ($2Q$)")
    cb.set_ticks([0.6, 0.667, 0.8, 1.0])
    cb.set_ticklabels(["0.60", "K", "0.80", "M"])
    ax.set_xlabel(r"$U/t$")
    ax.set_ylabel(r"$t'/t$")
    ax.set_title("DMFT, half filling (green = PM)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.figure, dpi=140)
    print(f"wrote {args.figure}")

    print("\n   U/t    tp/t      2Q    moment  phase")
    for (U, tp), scan in sorted(data.items()):
        Q, m, phase = classify(scan)
        q = "  --  " if np.isnan(Q) else f"{2*Q:6.3f}"
        print(f"{U:6.2f} {tp:7.3f} {q} {m:8.4f}  {phase}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--U", type=float, nargs="+",
                   default=[2.0, 4.0, 6.0, 8.0, 10.0, 14.0])
    p.add_argument("--tp", type=float, nargs="+",
                   default=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    p.add_argument("--nq", type=int, default=9)
    p.add_argument("--qmin", type=float, default=0.28,
                   help="lowest Q scanned; 1/3 is K, 1/2 is M")
    p.add_argument("--beta", type=float, default=10.0)
    p.add_argument("--nk", type=int, default=24)
    p.add_argument("--n-iw", dest="n_iw", type=int, default=512)
    p.add_argument("--n-loops", dest="n_loops", type=int, default=10)
    p.add_argument("--n-cycles", dest="n_cycles", type=int, default=20000)
    p.add_argument("--mix", type=float, default=0.5)
    p.add_argument("--seed", type=float, default=0.3)
    p.add_argument("--out", default="spiral_phase_diagram.h5")
    p.add_argument("--figure", default="spiral_phase_diagram.png")
    p.add_argument("--force", action="store_true", help="recompute cached points")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    if args.quick:
        args.U, args.tp, args.nq = [8.0], [0.0, 1.0], 3
        args.nk, args.n_iw, args.n_loops = 6, 64, 1

    if args.plot:
        plot(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
