"""Repulsive AF and attractive s-wave DMFT under particle-hole mapping.

    python examples/afm_swave_particle_hole.py --quick

At half filling on a bipartite lattice,

    c_{i,dn} -> (-1)^i c_{i,dn}^dag

maps ``+U`` to ``-U`` and a transverse Neel moment to uniform s-wave
pairing.  This script converges both representations with the same numerical
settings.  In the exact, fully converged result

    |m_perp| = 2 |<c_up c_dn>|.

The quick run is only a smoke test; one noisy iteration is not expected to
satisfy the final equality accurately.  ``t'=0`` is intentional and must not
be changed for this validation because same-sublattice hopping breaks the
mapping.
"""

import argparse

import numpy as np
from _dmft_io import save, save_metadata
from triqs.gfs import BlockGf, inverse
from triqs.mesh import MeshImFreq
from triqs.utility import mpi

from qutbzoo import square
from qutbzoo.interaction import DensityDensity, reduced_nambu_hubbard
from qutbzoo.symmetry import symmetrize


def afm_problem(U, mesh, seed):
    model = square(t=1.0, tp=0.0).to_spinful().spiral([0.5, 0.5, 0.0])
    bs = model.block_structure(merge=[[0, 1]])
    h_int = DensityDensity(model.layout).hubbard(U).local_operator(bs)
    Sigma = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)
    Sigma.zero()
    Sigma[bs.names[0]].data[:, 0, 0] = 0.5 * U
    Sigma[bs.names[0]].data[:, 1, 1] = 0.5 * U
    Sigma[bs.names[0]].data[:, 0, 1] = seed
    Sigma[bs.names[0]].data[:, 1, 0] = seed
    return model, bs, h_int, Sigma


def swave_problem(U, mesh, seed):
    model = square(t=1.0, tp=0.0).to_spinful().reduced_nambu()
    bs = model.block_structure()
    h_int = reduced_nambu_hubbard(-U, model.layout, bs)
    Sigma = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)
    Sigma.zero()
    Sigma[bs.names[0]].data[:, 0, 0] = -0.5 * U
    Sigma[bs.names[0]].data[:, 1, 1] = +0.5 * U
    Sigma[bs.names[0]].data[:, 0, 1] = seed
    Sigma[bs.names[0]].data[:, 1, 0] = seed
    return model, bs, h_int, Sigma


def run(*, U=4.0, beta=10.0, seed=0.2, mix=0.6, nk=16, n_iw=512,
        n_loops=10, solver_params=None, out="particle_hole_afm_swave.h5"):
    from triqs_cthyb import Solver

    solver_params = dict(solver_params or {})
    mesh = MeshImFreq(beta=beta, statistic="Fermion", n_iw=n_iw)
    af, af_bs, af_h_int, af_sigma = afm_problem(U, mesh, seed)
    sc, sc_bs, sc_h_int, sc_sigma = swave_problem(U, mesh, seed)
    af_solver = Solver(beta=beta, gf_struct=af_bs.gf_struct, n_iw=n_iw)
    sc_solver = Solver(beta=beta, gf_struct=sc_bs.gf_struct, n_iw=n_iw)

    save_metadata(out, U=U, beta=beta, nk=nk, n_iw=n_iw, seed=seed,
                  mix=mix, t=1.0, tp=0.0,
                  mapping="c_i,dn -> (-1)^i c_i,dn^dag")
    af_mu, sc_mu = 0.5 * U, -0.5 * U

    for it in range(n_loops):
        af_mu, af_n = af.find_mu(1.0, mesh, sigma=af_sigma, nk=nk,
                                 mu_init=af_mu, block_structure=af_bs)
        af_G = af.gloc(mesh, sigma=af_sigma, mu=af_mu, nk=nk,
                       block_structure=af_bs)
        af_solver.G0_iw << inverse(inverse(af_G) + af_sigma)
        af_solver.solve(h_int=af_h_int, **solver_params)
        af_new = symmetrize(af_solver.Sigma_iw, af_bs)
        af_sigma << mix * af_new + (1.0 - mix) * af_sigma

        sc_mu, sc_n = sc.find_mu(1.0, mesh, sigma=sc_sigma, nk=nk,
                                 mu_init=sc_mu, block_structure=sc_bs)
        sc_G = sc.gloc(mesh, sigma=sc_sigma, mu=sc_mu, nk=nk,
                       block_structure=sc_bs)
        sc_solver.G0_iw << inverse(inverse(sc_G) + sc_sigma)
        sc_solver.solve(h_int=sc_h_int, **solver_params)
        sc_new = symmetrize(sc_solver.Sigma_iw, sc_bs)
        sc_sigma << mix * sc_new + (1.0 - mix) * sc_sigma

        moment = float(np.linalg.norm(af.magnetization(af_G, block_structure=af_bs)))
        pair = complex(sc.anomalous(sc_G, block_structure=sc_bs)[0, 0])
        residual = abs(moment - 2.0 * abs(pair))
        mpi.report(
            f"  iter {it + 1}: m_perp={moment:.6f}, "
            f"2|<c_up c_dn>|={2 * abs(pair):.6f}, residual={residual:.3e}"
        )
        save(out, f"iter_{it}", af_G=af_G, af_Sigma=af_sigma,
             sc_G=sc_G, sc_Sigma=sc_sigma, af_mu=af_mu, sc_mu=sc_mu,
             af_density=af_n, sc_density=sc_n, moment=moment,
             pair_real=pair.real, pair_imag=pair.imag,
             mapping_residual=residual, iteration=it)

    mpi.report("\nThe residual is a convergence diagnostic, not a quick-run assertion.")
    save_metadata(out, n_iterations=n_loops, final_moment=moment,
                  final_pair_abs=abs(pair), final_mapping_residual=residual)
    return {"moment": moment, "pair": pair, "residual": residual,
            "af_density": af_n, "sc_density": sc_n}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--U", type=float, default=4.0)
    p.add_argument("--beta", type=float, default=10.0)
    p.add_argument("--seed", type=float, default=0.2)
    p.add_argument("--mix", type=float, default=0.6)
    p.add_argument("--out", default="particle_hole_afm_swave.h5")
    args = p.parse_args()

    if args.quick:
        settings = dict(nk=6, n_iw=64, n_loops=1)
        solver = dict(n_cycles=400, n_warmup_cycles=200, length_cycle=10)
    else:
        settings = dict(nk=24, n_iw=512, n_loops=10)
        solver = dict(n_cycles=30000, n_warmup_cycles=5000, length_cycle=50,
                      move_double=True, perform_tail_fit=True)
    run(U=args.U, beta=args.beta, seed=args.seed, mix=args.mix,
        solver_params=solver, out=args.out, **settings)


if __name__ == "__main__":
    main()
