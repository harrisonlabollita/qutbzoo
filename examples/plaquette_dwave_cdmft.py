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
from qutbzoo.symmetry import project_channel, symmetrize

SUPER = [[2, 0], [0, 2]]
D_WAVE = {(1, 0, 0): +1.0, (0, 1, 0): -1.0}


def build(t=1.0, tp=0.0, probe_delta=0.1):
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
    """Seed the d-wave channel, with a particle-hole-correct Hartree shift.

    The Hartree term is ``+U/2`` on particle states and ``-U/2`` on holes --
    it obeys the same particle-hole relation as the rest of the self-energy.
    Adding ``+U/2`` to every diagonal entry instead displaces the whole hole
    sector by ``U``, which destroys the Nambu structure on the first
    iteration and suppresses the pairing it was supposed to seed.
    """
    Sigma = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)
    Sigma.zero()
    n_so = model.layout.dim // 2
    for name, size in bs.gf_struct:
        g = Sigma[name]
        block = bs.block(name)
        for i, matrix_index in enumerate(block):
            g.data[:, i, i] += (0.5 * U) if matrix_index < n_so else (-0.5 * U)
        if size == 2:
            # particle-hole off-diagonal within a cluster momentum: this is
            # the anomalous channel, and only the nodal-line momenta have one.
            # 2*delta matches the reference, whose site-basis Delta maps to
            # twice that amplitude in the cluster basis.
            sign = +1.0 if name == "K(0,pi)" else -1.0
            g.data[:, 0, 1] += sign * 2.0 * delta
            g.data[:, 1, 0] += sign * 2.0 * delta
    return Sigma


def anomalous_amplitude(model, G, bs):
    """The d-wave amplitude, read on the bonds it lives on.

    ``anomalous`` returns <c c> in the *site* basis -- un-rotated out of the
    cluster-momentum basis the solver works in -- so this is the pairing on
    nearest-neighbour bonds, with the x/y sign structure that makes it
    d-wave rather than an amplitude summed over opaque block indices.
    """
    F = model.anomalous(G, block_structure=bs)
    pos = model.site_positions
    x_bonds, y_bonds = [], []
    for a in range(F.shape[0]):
        for b in range(F.shape[1]):
            sep = pos[b] - pos[a]
            if np.isclose(np.linalg.norm(sep), 1.0):
                (x_bonds if abs(sep[0]) > 0.5 else y_bonds).append(F[a, b].real)
    x, y = float(np.mean(x_bonds)), float(np.mean(y_bonds))
    return 0.5 * (abs(x) + abs(y)), x, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--U", type=float, default=5.6)
    p.add_argument("--beta", type=float, default=5.0)
    p.add_argument("--delta", type=float, default=0.01, help="anomalous seed")
    p.add_argument("--out", default="plaquette_dwave.h5", help="output archive")
    p.add_argument("--mix", type=float, default=0.5,
                   help="linear mixing of Sigma. A weak pairing instability "
                        "at low temperature oscillates rather than settling "
                        "without it.")
    p.add_argument("--project", action="store_true",
                   help="project Sigma onto the d-wave channel each iteration. "
                        "Stabilises the loop, but enforces the relative signs "
                        "rather than letting them emerge -- leave it off for "
                        "the honest run, switch it on to match a reference "
                        "calculation that did the same.")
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

    mpi.report(f"square lattice, t=1, t'=0, U={args.U}, beta={args.beta}")
    mpi.report(f"basis                : {model.layout.dim} "
               f"(4 sites x reduced Nambu), reduced={model.layout.nambu_is_reduced}")
    mpi.report(f"plain blocking       : {model.block_structure().gf_struct}")
    mpi.report(f"cluster blocking     : {bs.gf_struct}")
    mpi.report(f"writing to           : {args.out}")
    mpi.report(f"d-wave projection    : {'on' if args.project else 'off'}")
    mpi.report(f"Sigma mixing         : {args.mix}")

    h_int = reduced_nambu_hubbard(args.U, model.layout, bs)
    mpi.report(f"h_int has {len(list(h_int))} terms in the cluster basis")

    save_metadata(args.out, U=args.U, beta=args.beta, nk=nk, n_iw=n_iw,
                  projected=bool(args.project), mix=args.mix,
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

        # always: hermiticity and the Nambu particle-hole relation. These are
        # exact properties of a self-energy, so enforcing them only removes
        # QMC noise -- which would otherwise accumulate through the loop.
        new = symmetrize(S.Sigma_iw, bs)
        if args.project:
            new = project_channel(new, bs, D_WAVE)
        Sigma << args.mix * new + (1.0 - args.mix) * Sigma
        anomalous, d_x, d_y = anomalous_amplitude(model, G, bs)
        mpi.report(f"  iter {it + 1}: mu = {mu:+.4f}  n = {n:.4f}  "
                   f"|d| = {anomalous:.5f}  (x-bond {d_x:+.5f}, y-bond {d_y:+.5f})")
        save(args.out, f"iter_{it}", G_loc=G, Sigma=Sigma, G0=S.G0_iw,
             G_imp=S.G_iw, mu=mu, density=n, anomalous=anomalous,
             iteration=it)

    amp, d_x, d_y = anomalous_amplitude(model, G, bs)
    mpi.report(f"\nfinal pairing on the bonds: x = {d_x:+.6f}, y = {d_y:+.6f}")
    mpi.report("  opposite signs of equal magnitude is d_{x2-y2}; equal signs "
               "would be extended s")
    save_metadata(args.out, n_iterations=n_loops, final_amplitude=amp,
                  final_x_bond=d_x, final_y_bond=d_y)


if __name__ == "__main__":
    main()
