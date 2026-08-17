"""Square-lattice Hubbard model: antiferromagnetism via single-site DMFT.

    python examples/square_afm_dmft.py [--quick] [--U 6.0]

Neel order is imposed as a q = (1/2, 1/2) spiral in the rotating frame, which
keeps the problem to one site instead of the two a staggered supercell would
need. d-wave superconductivity on the same lattice is in
``plaquette_dwave_cdmft.py``.
"""

import argparse

import numpy as np
from _dmft_io import save, save_metadata
from triqs.gfs import BlockGf, inverse
from triqs.mesh import MeshImFreq
from triqs.utility import mpi

from qutbzoo import square
from qutbzoo.interaction import DensityDensity

T, TP, BETA = 1.0, -0.3, 10.0


# --------------------------------------------------------------------------
# antiferromagnetism: two-sublattice Neel order on a doubled cell
# --------------------------------------------------------------------------

def run_afm(U, nk, n_iw, n_loops, solver_params, seed=0.4, out="square_afm.h5"):
    """Neel order as a q = (1/2, 1/2) spiral in the rotating frame.

    A 2x2 supercell with staggered moments would work too, at two impurities
    instead of one. The spiral frame keeps it to a single site, and the same
    code covers any other q.
    """
    from triqs_cthyb import Solver

    mesh = MeshImFreq(beta=BETA, statistic="Fermion", n_iw=n_iw)
    m = square(t=T, tp=TP).to_spinful().spiral([0.5, 0.5, 0.0])
    # the order parameter is transverse in the rotated frame, so the up/dn
    # blocks H would allow have to be merged -- see the spiral example
    bs = m.block_structure(merge=[[0, 1]])
    h_int = DensityDensity(m.layout).hubbard(U).local_operator(bs)
    mpi.report(f"gf_struct = {bs.gf_struct},  h_int = {h_int}")
    mpi.report(f"writing to {out}")
    save_metadata(out, U=U, beta=BETA, nk=nk, n_iw=n_iw, t=T, tp=TP,
                  gf_struct=bs.gf_struct, q=np.array([0.5, 0.5, 0.0]))

    S = Solver(beta=BETA, gf_struct=bs.gf_struct, n_iw=n_iw)
    Sigma = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)
    Sigma.zero()
    Sigma["ud"].data[:, 0, 1] = seed
    Sigma["ud"].data[:, 1, 0] = seed
    Sigma["ud"].data[:, 0, 0] += 0.5 * U
    Sigma["ud"].data[:, 1, 1] += 0.5 * U

    mu = 0.0
    for it in range(n_loops):
        mu, n = m.find_mu(1.0, mesh, sigma=Sigma, nk=nk, mu_init=mu, block_structure=bs)
        G = m.gloc(mesh, sigma=Sigma, mu=mu, nk=nk, block_structure=bs)
        S.G0_iw << inverse(inverse(G) + Sigma)
        S.solve(h_int=h_int, **solver_params)
        Sigma << S.Sigma_iw
        moment = float(np.linalg.norm(m.magnetization(G, block_structure=bs)))
        mpi.report(f"  iter {it + 1}: mu = {mu:+.4f}  n = {n:.4f}  "
                   f"staggered m = {moment:.4f}")
        save(out, f"iter_{it}", G_loc=G, Sigma=Sigma, G0=S.G0_iw, G_imp=S.G_iw,
             mu=mu, density=n, moment=moment, iteration=it)
    return G


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--U", type=float, default=6.0)
    p.add_argument("--out", default="square_afm.h5", help="output archive")
    args = p.parse_args()

    if args.quick:
        run_afm(args.U, nk=6, n_iw=64, n_loops=1, out=args.out,
                solver_params=dict(n_cycles=300, n_warmup_cycles=100, length_cycle=10))
    else:
        run_afm(args.U, nk=24, n_iw=512, n_loops=10, out=args.out,
                solver_params=dict(n_cycles=20000, n_warmup_cycles=5000, length_cycle=50))


if __name__ == "__main__":
    main()
