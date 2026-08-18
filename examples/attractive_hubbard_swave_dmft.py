"""Attractive Hubbard model: uniform s-wave superconductivity in DMFT.

    python examples/attractive_hubbard_swave_dmft.py --quick
    python examples/attractive_hubbard_swave_dmft.py --U -4 --beta 10

The impurity uses the reduced ``(c_up, c_dn^dag)`` spinor.  Pairing is not
placed in the lattice Hamiltonian: a small anomalous self-energy selects the
broken-symmetry solution, after which the DMFT loop must sustain it.  Setting
``--delta 0`` is the corresponding normal-state control run.

At half filling and ``t'=0`` this calculation is related exactly to the
repulsive antiferromagnet by a partial particle-hole transformation.  The
side-by-side check is implemented in ``afm_swave_particle_hole.py``.
"""

import argparse

import numpy as np
from _dmft_io import save, save_metadata
from triqs.gfs import BlockGf, inverse
from triqs.mesh import MeshImFreq
from triqs.utility import mpi

from qutbzoo import square
from qutbzoo.interaction import reduced_nambu_hubbard
from qutbzoo.symmetry import symmetrize


def build(t=1.0, tp=0.0):
    model = square(t=t, tp=tp).to_spinful().reduced_nambu()
    return model, model.block_structure()


def seed_sigma(mesh, bs, U, delta):
    """Particle-hole-correct Hartree and on-site anomalous seed."""
    Sigma = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)
    Sigma.zero()
    block = Sigma[bs.names[0]]
    block.data[:, 0, 0] = 0.5 * U
    block.data[:, 1, 1] = -0.5 * U
    block.data[:, 0, 1] = delta
    block.data[:, 1, 0] = np.conj(delta)
    return Sigma


def pairing_amplitude(model, G, bs):
    return complex(model.anomalous(G, block_structure=bs)[0, 0])


def run_swave(*, U=-4.0, beta=10.0, t=1.0, tp=0.0, target_density=1.0,
              delta=0.1, mix=0.6, nk=16, n_iw=512, n_loops=10,
              solver_params=None, out="attractive_swave.h5"):
    """Converge the s-wave loop and return its final observables."""
    from triqs_cthyb import Solver

    if U >= 0:
        raise ValueError("this example is the attractive Hubbard model; use U < 0")
    solver_params = dict(solver_params or {})
    mesh = MeshImFreq(beta=beta, statistic="Fermion", n_iw=n_iw)
    model, bs = build(t=t, tp=tp)
    h_int = reduced_nambu_hubbard(U, model.layout, bs)

    mpi.report(f"attractive square Hubbard: t={t}, t'={tp}, U={U}, beta={beta}")
    mpi.report(f"gf_struct = {bs.gf_struct}, writing to {out}")
    save_metadata(out, U=U, beta=beta, t=t, tp=tp, target_density=target_density,
                  nk=nk, n_iw=n_iw, seed_delta=delta, mix=mix,
                  gf_struct=bs.gf_struct)

    solver = Solver(beta=beta, gf_struct=bs.gf_struct, n_iw=n_iw)
    Sigma = seed_sigma(mesh, bs, U, delta)
    mu = 0.5 * U if target_density == 1.0 and tp == 0.0 else 0.0

    for it in range(n_loops):
        mu, density = model.find_mu(
            target_density, mesh, sigma=Sigma, nk=nk, mu_init=mu,
            block_structure=bs,
        )
        G = model.gloc(mesh, sigma=Sigma, mu=mu, nk=nk, block_structure=bs)
        solver.G0_iw << inverse(inverse(G) + Sigma)
        solver.solve(h_int=h_int, **solver_params)

        new = symmetrize(solver.Sigma_iw, bs)
        Sigma << mix * new + (1.0 - mix) * Sigma
        pair = pairing_amplitude(model, G, bs)
        sigma_a = complex(Sigma[bs.names[0]].data[len(mesh) // 2, 0, 1])
        mpi.report(
            f"  iter {it + 1}: mu={mu:+.5f} n={density:.5f} "
            f"<c_up c_dn>={pair.real:+.6f}{pair.imag:+.6f}j "
            f"Sigma_A(iw0)={sigma_a.real:+.6f}{sigma_a.imag:+.6f}j"
        )
        save(out, f"iter_{it}", G_loc=G, G_imp=solver.G_iw,
             G0=solver.G0_iw, Sigma=Sigma, mu=mu, density=density,
             pair_real=pair.real, pair_imag=pair.imag, iteration=it)

    result = {
        "model": model,
        "block_structure": bs,
        "G": G,
        "Sigma": Sigma,
        "mu": float(mu),
        "density": float(density),
        "pair": pairing_amplitude(model, G, bs),
    }
    save_metadata(out, n_iterations=n_loops, final_mu=result["mu"],
                  final_density=result["density"],
                  final_pair_real=result["pair"].real,
                  final_pair_imag=result["pair"].imag)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--U", type=float, default=-4.0)
    p.add_argument("--beta", type=float, default=10.0)
    p.add_argument("--tp", type=float, default=0.0)
    p.add_argument("--density", type=float, default=1.0)
    p.add_argument("--delta", type=float, default=0.1, help="anomalous seed")
    p.add_argument("--mix", type=float, default=0.6)
    p.add_argument("--out", default="attractive_swave.h5")
    args = p.parse_args()

    if args.quick:
        settings = dict(nk=6, n_iw=64, n_loops=1)
        solver = dict(n_cycles=400, n_warmup_cycles=200, length_cycle=10)
    else:
        settings = dict(nk=24, n_iw=512, n_loops=10)
        solver = dict(n_cycles=20000, n_warmup_cycles=5000, length_cycle=50,
                      move_double=True, perform_tail_fit=True)
    run_swave(U=args.U, beta=args.beta, tp=args.tp,
              target_density=args.density, delta=args.delta, mix=args.mix,
              solver_params=solver, out=args.out, **settings)


if __name__ == "__main__":
    main()
