"""Spin spirals on the anisotropic triangular Hubbard model, single-site DMFT
in the rotating spin frame.

The magnetic state is imposed as a spiral of wavevector ``q`` and the frame is
rotated so that the order becomes uniform. The model then stays **one site per
cell** for any ``q``, commensurate or not, which is what makes a continuous
scan over the ordering wavevector possible at all -- a supercell can only
represent commensurate order, and the sqrt3 x sqrt3 cell needed for 120-degree
order would cost three impurities instead of one.

Anisotropy ``tp/t`` tunes frustration: ``tp = 0`` is the square lattice
(Neel), ``tp = t`` the isotropic triangular lattice (120 degrees).

Run with ``python examples/spiral_triangular_dmft.py``; add ``--quick`` for a
smoke-test-sized run.
"""

import argparse

import numpy as np
from _dmft_io import save, save_metadata
from triqs.gfs import BlockGf, inverse
from triqs.mesh import MeshImFreq
from triqs.utility import mpi

from qutbzoo import triangular
from qutbzoo.interaction import DensityDensity


def spiral_model(t, tp, q):
    """Rotated-frame model and the block structure a magnetic solution needs.

    ``H`` alone is spin diagonal here -- the spiral only puts phases on the
    hoppings -- so the inferred blocking would be ``[('up',1), ('dn',1)]``.
    But in the rotated frame the order parameter is *transverse* (sigma_x),
    which is exactly a spin off-diagonal self-energy, and that has nowhere to
    live in separate up/dn blocks. Merging is the explicit statement that the
    solution is expected to break a symmetry ``H`` still has.
    """
    m = triangular(t=t, tp=tp).to_spinful().spiral(q)
    bs = m.block_structure(merge=[[0, 1]])          # -> [('ud', 2)]
    return m, bs


def transverse_moment(m, G, bs):
    """|<sigma>| in the rotated frame -- the spiral's ordered moment.

    Transverse by construction there, so the norm of the vector is the
    ordered moment without having to know which component to read.
    """
    return float(np.linalg.norm(m.magnetization(G, block_structure=bs)))


def converge(q, iq, *, t, tp, U, beta, n_target, nk, n_iw, n_loops, seed,
             solver_params, out):
    from triqs_cthyb import Solver

    mesh = MeshImFreq(beta=beta, statistic="Fermion", n_iw=n_iw)
    m, bs = spiral_model(t, tp, q)
    h_int = DensityDensity(m.layout).hubbard(U).local_operator(bs)

    S = Solver(beta=beta, gf_struct=bs.gf_struct, n_iw=n_iw)

    Sigma = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)
    Sigma.zero()
    # seed the transverse channel; an unseeded run stays in the paramagnet,
    # which is always a solution of the self-consistency
    Sigma["ud"].data[:, 0, 1] = seed
    Sigma["ud"].data[:, 1, 0] = seed
    Sigma["ud"].data[:, 0, 0] += 0.5 * U            # Hartree starting point
    Sigma["ud"].data[:, 1, 1] += 0.5 * U

    mu = 0.0
    for it in range(n_loops):
        mu, n = m.find_mu(n_target, mesh, sigma=Sigma, nk=nk,
                          mu_init=mu, block_structure=bs)
        G = m.gloc(mesh, sigma=Sigma, mu=mu, nk=nk, block_structure=bs)
        S.G0_iw << inverse(inverse(G) + Sigma)
        S.solve(h_int=h_int, **solver_params)
        Sigma << S.Sigma_iw
        moment = transverse_moment(m, G, bs)
        mpi.report(f"    iter {it + 1}: mu = {mu:+.4f}  n = {n:.4f}  "
                   f"m_perp = {moment:.4f}")
        save(out, f"q{iq}_iter{it}", G_loc=G, Sigma=Sigma, G0=S.G0_iw,
             G_imp=S.G_iw, mu=mu, density=n, moment=moment, q=np.asarray(q),
             iteration=it)

    e_tot, e_kin, e_pot = m.total_energy(
        mesh, Sigma, mu=mu, nk=nk, block_structure=bs, G=G)
    result = {"q": q, "mu": mu, "moment": transverse_moment(m, G, bs),
              "energy": e_tot, "e_kin": e_kin, "e_pot": e_pot}
    save(out, f"q{iq}_final", q=np.asarray(q), mu=mu, moment=result["moment"],
         e_kin=e_kin, e_pot=e_pot, e_total=e_tot, G_loc=G, Sigma=Sigma)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="smoke-test sized run")
    p.add_argument("--tp", type=float, default=0.8, help="anisotropy tp/t")
    p.add_argument("--U", type=float, default=6.0)
    p.add_argument("--beta", type=float, default=10.0)
    p.add_argument("--out", default="spiral_triangular.h5", help="output archive")
    args = p.parse_args()

    if args.quick:
        qs = [[0.0, 0.0, 0.0], [1 / 3, -1 / 3, 0.0]]
        settings = dict(nk=6, n_iw=64, n_loops=1)
        solver_params = dict(n_cycles=300, n_warmup_cycles=100, length_cycle=10)
    else:
        # along (x, -x, 0): this is the line through the zone corner
        # K = (1/3, -1/3), the 120-degree ordering vector. The (x, x, 0) line
        # does *not* contain K -- it passes through a generic point.
        qs = [[x, -x, 0.0] for x in np.linspace(0.0, 0.5, 11)]
        settings = dict(nk=24, n_iw=512, n_loops=8)
        solver_params = dict(n_cycles=20000, n_warmup_cycles=5000, length_cycle=50)

    mpi.report(f"anisotropic triangular Hubbard: t=1, tp={args.tp}, U={args.U}, "
               f"beta={args.beta}\nscanning the spiral wavevector q = (x, -x, 0)"
               f"\nwriting to {args.out}\n")
    save_metadata(args.out, U=args.U, tp=args.tp, beta=args.beta,
                  q_scan=np.asarray(qs), **{k: v for k, v in settings.items()})

    results = []
    for iq, q in enumerate(qs):
        mpi.report(f"  q = ({q[0]:.4f}, {q[1]:.4f})")
        results.append(converge(
            q, iq, t=1.0, tp=args.tp, U=args.U, beta=args.beta, n_target=1.0,
            seed=0.3, solver_params=solver_params, out=args.out, **settings))

    mpi.report("\n  q_x       moment      E_kin       E_pot       E_total")
    for r in results:
        mpi.report(f"  {r['q'][0]:.4f}    {r['moment']:.5f}   {r['e_kin']:+.6f}   "
                   f"{r['e_pot']:+.6f}   {r['energy']:+.6f}")
    save_metadata(
        args.out,
        scan_q=np.array([r["q"] for r in results]),
        scan_moment=np.array([r["moment"] for r in results]),
        scan_e_kin=np.array([r["e_kin"] for r in results]),
        scan_e_pot=np.array([r["e_pot"] for r in results]),
        scan_e_total=np.array([r["energy"] for r in results]),
    )

    best = min(results, key=lambda r: r["energy"])
    loudest = max(results, key=lambda r: r["moment"])
    mpi.report(f"\nground state (lowest total energy) at q = ({best['q'][0]:.4f}, "
               f"{best['q'][1]:.4f}), E = {best['energy']:+.6f}")
    if not np.allclose(best["q"], loudest["q"]):
        mpi.report(f"  (the largest ordered moment is elsewhere, at q_x = "
                   f"{loudest['q'][0]:.4f} -- which is why the selection is made "
                   f"on\n   energy rather than on the order parameter)")


if __name__ == "__main__":
    main()
