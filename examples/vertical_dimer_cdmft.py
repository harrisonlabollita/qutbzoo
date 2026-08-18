"""A vertical Hubbard dimer embedded in a two-dimensional bilayer lattice.

    python examples/vertical_dimer_cdmft.py --check-only
    python examples/vertical_dimer_cdmft.py --quick

The two sites in the unit cell are the cluster impurity.  In-plane hopping
connects equivalent sites in neighbouring cells and ``t_perp`` connects the
two layers inside the impurity.  Before running DMFT the script verifies the
exact noninteracting bonding/antibonding dispersion.  Useful limiting cases
are ``t_perp=0`` (two independent layers), ``t=0`` (isolated dimers), and
``U=0`` (the exact bilayer bands checked here).
"""

import argparse

import numpy as np

from qutbzoo import BasisLayout, LatticeModel
from qutbzoo.blocks import BlockStructure


def bilayer_square(t=1.0, t_perp=1.5):
    """Spinless square bilayer with the vertical bond inside the unit cell."""
    onsite = np.array([[0.0, -t_perp], [-t_perp, 0.0]], dtype=complex)
    in_plane = -t * np.eye(2, dtype=complex)
    hoppings = {(0, 0, 0): onsite}
    for R in ((1, 0, 0), (0, 1, 0)):
        minus = tuple(-x for x in R)
        hoppings[R] = in_plane.copy()
        hoppings[minus] = in_plane.copy()
    return LatticeModel(
        units=np.eye(3),
        site_positions=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        hoppings=hoppings,
        layout=BasisLayout(
            (1, 1), orbital_labels=[{"layer": "top"}, {"layer": "bottom"}]
        ),
        dimension=2,
        name="square_bilayer",
        high_symmetry={"G": (0.0, 0.0, 0.0), "X": (0.5, 0.0, 0.0),
                       "M": (0.5, 0.5, 0.0)},
    )


def validate_noninteracting(t=1.0, t_perp=1.5, n_random=32, seed=2718):
    model = bilayer_square(t=t, t_perp=t_perp)
    rng = np.random.default_rng(seed)
    kpts = rng.uniform(-0.5, 0.5, size=(n_random, 3))
    kpts[:, 2] = 0.0
    worst = 0.0
    for k in kpts:
        eps = -2.0 * t * (np.cos(2 * np.pi * k[0]) + np.cos(2 * np.pi * k[1]))
        want = np.sort([eps - t_perp, eps + t_perp])
        worst = max(worst, float(np.max(np.abs(model.bands([k])[0] - want))))
    if worst > 1e-11:
        raise AssertionError(f"bilayer dispersion residual {worst:.3e}")
    return worst


def dimer_block_structure(model):
    """Bonding/antibonding blocks for a layer-symmetric spinful dimer.

    In the site basis the off-diagonal hybridization causes a needless sign
    problem.  Layer exchange is an exact symmetry, so bonding and
    antibonding sectors do not mix in the Green function or self-energy.
    The transformed Hubbard interaction is no longer density-density, so it
    is constructed explicitly by :func:`rotated_hubbard` below.
    """
    q = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    Q = np.zeros((4, 4), dtype=complex)
    Q[:2, :2] = q
    Q[2:, 2:] = q
    return BlockStructure(
        model.layout,
        [[0], [1], [2], [3]],
        names=["up_bonding", "up_antibonding", "dn_bonding", "dn_antibonding"],
        transform=Q,
    )


def rotated_hubbard(U, model, block_structure, tol=1e-12):
    """On-site Hubbard terms written in the bonding/antibonding basis.

    If ``c_a = sum_j Q[a,j] d_j``, the physical site occupation is
    ``n_a = sum_jk Q[a,j]* Q[a,k] d_j^dag d_k``.  Keeping this full
    expression is essential: in the dimer basis it generates inter-orbital
    density, spin-exchange, and pair-hopping terms in addition to the two
    intra-orbital density terms.
    """
    from triqs.operators import Operator, c, c_dag

    Q = block_structure.transform

    def physical_number(a):
        op = Operator()
        for j in range(Q.shape[1]):
            if abs(Q[a, j]) <= tol:
                continue
            block_j, inner_j = block_structure.index_of(j)
            for k in range(Q.shape[1]):
                if abs(Q[a, k]) <= tol:
                    continue
                block_k, inner_k = block_structure.index_of(k)
                op += (
                    np.conj(Q[a, j]) * Q[a, k]
                    * c_dag(block_j, inner_j) * c(block_k, inner_k)
                )
        return op

    ups = model.layout.select(spin="up")
    dns = model.layout.select(spin="dn")
    h_int = Operator()
    for up, dn in zip(ups, dns):
        h_int += U * physical_number(up) * physical_number(dn)
    if not h_int.imag.is_zero():
        raise ValueError("the transformed dimer interaction is genuinely complex")
    return h_int.real


def run_dmft(*, U=4.0, beta=10.0, t=1.0, t_perp=1.5, nk=16, n_iw=512,
             n_loops=10, solver_params=None, out="vertical_dimer.h5"):
    from _dmft_io import save, save_metadata
    from triqs.gfs import BlockGf, inverse
    from triqs.mesh import MeshImFreq
    from triqs.utility import mpi
    from triqs_cthyb import Solver

    solver_params = dict(solver_params or {})
    model = bilayer_square(t=t, t_perp=t_perp).to_spinful()
    bs = dimer_block_structure(model)
    mesh = MeshImFreq(beta=beta, statistic="Fermion", n_iw=n_iw)
    h_int = rotated_hubbard(U, model, bs)

    mpi.report(f"vertical dimer CDMFT: t={t}, t_perp={t_perp}, U={U}, beta={beta}")
    mpi.report(f"gf_struct = {bs.gf_struct}, writing to {out}")
    save_metadata(out, U=U, beta=beta, t=t, t_perp=t_perp, nk=nk, n_iw=n_iw,
                  gf_struct=bs.gf_struct)

    solver = Solver(beta=beta, gf_struct=bs.gf_struct, n_iw=n_iw)
    Sigma = BlockGf(mesh=mesh, gf_struct=bs.gf_struct)
    Sigma.zero()
    for _, block in Sigma:
        block.data[:, 0, 0] = 0.5 * U

    mu = 0.5 * U
    for it in range(n_loops):
        mu, density = model.find_mu(2.0, mesh, sigma=Sigma, nk=nk,
                                    mu_init=mu, block_structure=bs)
        G = model.gloc(mesh, sigma=Sigma, mu=mu, nk=nk, block_structure=bs)
        solver.G0_iw << inverse(inverse(G) + Sigma)
        solver.solve(h_int=h_int, **solver_params)
        Sigma << solver.Sigma_iw

        iw0 = len(mesh) // 2
        # Return to the physical layer basis before reading the interlayer
        # self-energy; every solver block is 1x1 in the symmetry basis.
        dense_sigma = bs.rotate_gf_data(Sigma)
        physical_sigma = bs.unrotate(dense_sigma[iw0])
        sigma_perp = 0.5 * (physical_sigma[0, 1] + physical_sigma[2, 3])
        mpi.report(
            f"  iter {it + 1}: mu={mu:+.5f} n={density:.5f} "
            f"Sigma_perp(iw0)={sigma_perp.real:+.6f}{sigma_perp.imag:+.6f}j"
        )
        save(out, f"iter_{it}", G_loc=G, G_imp=solver.G_iw,
             G0=solver.G0_iw, Sigma=Sigma, mu=mu, density=density,
             sigma_perp_real=sigma_perp.real,
             sigma_perp_imag=sigma_perp.imag, iteration=it)
    return {"model": model, "G": G, "Sigma": Sigma, "mu": mu,
            "density": density}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-only", action="store_true",
                   help="run exact U=0 checks without TRIQS or a solver")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--U", type=float, default=4.0)
    p.add_argument("--beta", type=float, default=10.0)
    p.add_argument("--t", type=float, default=1.0)
    p.add_argument("--t-perp", type=float, default=1.5)
    p.add_argument("--out", default="vertical_dimer.h5")
    args = p.parse_args()

    residual = validate_noninteracting(t=args.t, t_perp=args.t_perp)
    print(f"exact bonding/antibonding check passed (residual {residual:.3e})")
    if args.check_only:
        return

    if args.quick:
        settings = dict(nk=6, n_iw=64, n_loops=1)
        solver = dict(n_cycles=400, n_warmup_cycles=200, length_cycle=10)
    else:
        settings = dict(nk=20, n_iw=512, n_loops=10)
        solver = dict(n_cycles=30000, n_warmup_cycles=5000, length_cycle=50,
                      perform_tail_fit=True)
    run_dmft(U=args.U, beta=args.beta, t=args.t, t_perp=args.t_perp,
             solver_params=solver, out=args.out, **settings)


if __name__ == "__main__":
    main()
