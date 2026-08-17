"""d-wave superconductivity: 2x2 plaquette cellular DMFT in the Nambu basis.

    python examples/plaquette_dwave_cdmft.py [--quick] [--U 5.6] [--beta 5]

Three pieces make this tractable, and each is the reason for a design choice
elsewhere in the package:

* the **reduced** ``(c_up, c_dn^dag)`` spinor. The four-component spinor is
  the right basis for the lattice -- it is the only one general enough for
  triplet or spin-orbit pairing -- but it describes two physical states with
  four operators, so its BdG spectrum is doubled and a solver handed it would
  treat four independent fermions where there are two.

* **bond pairing** by cartesian bond vector. After ``supercell(2,2)`` a
  displacement key means a *supercell* vector, so writing d-wave as
  ``{(1,0,0): d, (0,1,0): -d}`` would pair cells two apart and leave the
  intended bonds empty.

* the **cluster-momentum basis**. The plain blocking is a single 8x8 impurity,
  which is not solvable. Fourier transforming the cluster sites splits it by
  cluster momentum, and because the d-wave form factor vanishes at (0,0) and
  (pi,pi), particle and hole decouple there -- giving blocks of 1,1,1,1,2,2.
  The block sizes come out of the pairing channel, not the geometry: an
  extended-s gap gives the opposite pattern.

The anomalous self-energy is seeded in Sigma rather than put in H; the model
carrying a d-wave amplitude is used only to *derive the blocking*, i.e. to
state which channel is being looked for.
"""

import argparse

import numpy as np
from _dmft_io import save, save_metadata
from triqs.gfs import BlockGf, inverse
from triqs.mesh import MeshImFreq
from triqs.utility import mpi

from qutbzoo import square
from qutbzoo.cluster import cluster_block_structure
from qutbzoo.interaction import reduced_nambu_hubbard

SUPER = [[2, 0], [0, 2]]


def build(t=1.0, tp=-0.3, probe_delta=0.1):
    """Returns (model without pairing, cluster block structure)."""
    base = square(t=t, tp=tp).supercell(2, 2).to_spinful()
    dwave = base.bond_pairing({(1, 0, 0): +probe_delta, (0, 1, 0): -probe_delta})

    # the probe carries the channel we are looking for; its only role is to
    # tell the blocking which cluster momenta mix particle with hole
    probe = base.reduced_nambu(singlet=dwave)
    bs = cluster_block_structure(probe, SUPER)

    # the calculation itself runs with no pairing in H -- Sigma supplies it
    model = base.reduced_nambu()
    return model, bs, probe


def seed_sigma(mesh, bs, model, delta, U):
    """Seed the d-wave channel: anomalous amplitude in the 2x2 blocks only."""
    Sigma = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)
    Sigma.zero()
    for name, size in bs.gf_struct:
        g = Sigma[name]
        g.data[:] += 0.5 * U * np.eye(size)          # Hartree starting point
        if size == 2:
            # particle-hole off-diagonal within a cluster momentum: this is
            # the anomalous channel, and only the nodal-line momenta have one
            sign = +1.0 if name == "K(0,pi)" else -1.0
            g.data[:, 0, 1] += sign * delta
            g.data[:, 1, 0] += sign * delta
    return Sigma


def anomalous_amplitude(G, bs):
    """|G_eh| summed over the blocks that carry the anomalous channel."""
    total = 0.0
    for name, size in bs.gf_struct:
        if size == 2:
            total += float(np.abs(G[name].density()[0, 1]))
    return total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--U", type=float, default=5.6)
    p.add_argument("--beta", type=float, default=5.0)
    p.add_argument("--delta", type=float, default=0.05, help="anomalous seed")
    p.add_argument("--out", default="plaquette_dwave.h5", help="output archive")
    args = p.parse_args()

    if args.quick:
        nk, n_iw, n_loops = 6, 128, 1
        solver_params = dict(n_cycles=400, n_warmup_cycles=200, length_cycle=10)
    else:
        nk, n_iw, n_loops = 24, 1024, 12
        n_cycles, n_warmup, length_cycle = map(int, [1e8/mpi.size, 5e3, 1e2])
        solver_params = dict(n_cycles=n_cycles, n_warmup_cycles=n_warmup, length_cycle=length_cycle,
                            move_double=True, perform_tail_fit=True, fit_min_w = 10, 
                            fit_max_w = 14)

    from triqs_cthyb import Solver

    mesh = MeshImFreq(beta=args.beta, statistic="Fermion", n_iw=n_iw)
    model, bs, probe = build()

    mpi.report(f"square lattice, t=1, t'=-0.3, U={args.U}, beta={args.beta}")
    mpi.report(f"basis                : {model.layout.dim} "
               f"(4 sites x reduced Nambu), reduced={model.layout.nambu_is_reduced}")
    mpi.report(f"plain blocking       : {model.block_structure().gf_struct}")
    mpi.report(f"cluster blocking     : {bs.gf_struct}")
    mpi.report(f"writing to           : {args.out}")

    h_int = reduced_nambu_hubbard(args.U, model.layout, bs)
    mpi.report(f"h_int has {len(list(h_int))} terms in the cluster basis")

    save_metadata(args.out, U=args.U, beta=args.beta, nk=nk, n_iw=n_iw,
                  seed_delta=args.delta, gf_struct=bs.gf_struct,
                  block_names=list(bs.names))

    S = Solver(beta=args.beta, gf_struct=bs.gf_struct, n_iw=n_iw)
    Sigma = seed_sigma(mesh, bs, model, args.delta, args.U)

    mu = 0.0
    for it in range(n_loops):
        mu, n = model.find_mu(4.0, mesh, sigma=Sigma, nk=nk,
                                        mu_init=mu, block_structure=bs)
        G = model.gloc(mesh, sigma=Sigma, mu=mu, nk=nk, block_structure=bs)
        S.G0_iw << inverse(inverse(G) + Sigma)
        S.solve(h_int=h_int, **solver_params)
        Sigma << S.Sigma_iw
        anomalous = anomalous_amplitude(G, bs)
        mpi.report(f"  iter {it + 1}: mu = {mu:+.4f}  n = {n:.4f}  "
                   f"anomalous = {anomalous:.5f}")
        save(args.out, f"iter_{it}", G_loc=G, Sigma=Sigma, G0=S.G0_iw,
             G_imp=S.G_iw, mu=mu, density=n, anomalous=anomalous,
             iteration=it)

    mpi.report("\nfinal anomalous amplitude per nodal-line cluster momentum:")
    per_block = {}
    for name, size in bs.gf_struct:
        if size == 2:
            per_block[name] = float(abs(G[name].density()[0, 1]))
            mpi.report(f"  {name}: {per_block[name]:.6f}")
    save_metadata(args.out, n_iterations=n_loops, final_anomalous=per_block)


if __name__ == "__main__":
    main()
