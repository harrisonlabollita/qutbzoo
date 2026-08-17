"""Render every plot type for a few models, to see what the tools look like.

    python examples/gallery.py [--out gallery]

Writes one PNG per figure. Nothing here needs a solver -- these are all
properties of the model itself, which is the point: they are for looking at a
model *while building it*, before any DMFT is run.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

from qutbzoo import chain, honeycomb, square, triangular   # noqa: E402


def band_gallery(out):
    models = [
        ("chain", chain(t=1.0)),
        ("square (t'=-0.3)", square(t=1.0, tp=-0.3)),
        ("triangular (tp/t=0.8)", triangular(t=1.0, tp=0.8)),
        ("honeycomb", honeycomb(t=1.0)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    for ax, (label, m) in zip(axes, models):
        m.plot_bands(ax=ax, mu=0.0)
        ax.set_title(label, fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}_bands.png", dpi=130)
    plt.close(fig)


def surface_and_dos(out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for col, (label, m, mu) in enumerate([
        ("square, mu=0", square(t=1.0), 0.0),
        ("square t'=-0.3, mu=-0.8", square(t=1.0, tp=-0.3), -0.8),
        ("triangular tp/t=0.8, mu=-1", triangular(t=1.0, tp=0.8), -1.0),
    ]):
        m.plot_fermi_surface(mu=mu, ax=axes[0, col])
        axes[0, col].set_title(label, fontsize=10)
        m.plot_dos(nk=80, broadening=0.05, ax=axes[1, col], mu=mu)
    fig.tight_layout()
    fig.savefig(f"{out}_fermi_dos.png", dpi=130)
    plt.close(fig)


def real_space(out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))

    honeycomb(t=1.0).plot_lattice(ax=axes[0], nrep=3)
    axes[0].set_title("honeycomb, 3x3 cells", fontsize=10)

    square(t=1.0).supercell(2, 2).plot_lattice(ax=axes[1], nrep=2, annotate=True)
    axes[1].set_title("square, 2x2 supercell (site indices)", fontsize=10)

    # the d-wave plaquette: x-bonds one colour, y-bonds the other
    base = square(t=1.0).supercell(2, 2).to_spinful()
    dwave = base.reduced_nambu(
        singlet=base.bond_pairing({(1, 0, 0): +0.3, (0, 1, 0): -0.3})
    )
    dwave.plot_pairing(ax=axes[2], nrep=2)
    axes[2].set_title(r"$d_{x^2-y^2}$ pairing on the plaquette", fontsize=10)

    fig.tight_layout()
    fig.savefig(f"{out}_real_space.png", dpi=130)
    plt.close(fig)


def spiral_bands(out):
    """The spiral splits the spin bands by shifting them +/- q/2."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, q in zip(axes, ([0, 0, 0], [1 / 6, -1 / 6, 0], [1 / 3, -1 / 3, 0])):
        m = triangular(t=1.0, tp=0.8).to_spinful().spiral(q)
        m.plot_bands(ax=ax, mu=0.0)
        ax.set_title(f"spiral q = ({q[0]:.3f}, {q[1]:.3f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}_spiral.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="gallery")
    args = p.parse_args()
    band_gallery(args.out)
    surface_and_dos(args.out)
    real_space(args.out)
    spiral_bands(args.out)
    print(f"wrote {args.out}_bands.png, {args.out}_fermi_dos.png, "
          f"{args.out}_real_space.png, {args.out}_spiral.png")
