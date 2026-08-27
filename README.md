# QuTbZoo

A zoo of tight-binding lattice models that emit TRIQS objects.

Build a lattice model, transform it (spin, Nambu, spin spirals, supercells), and
emit what a solver needs — `H(k)`, `gf_struct`, `h_int`, measurement operators.
The aim is to go from a lattice to a TRIQS impurity problem without hand-deriving
index conventions along the way, so that exotic phases — unconventional
superconductivity, non-collinear magnetism — are set up correctly by construction.

```python
from qutbzoo import square
from triqs.mesh import MeshImFreq

m = (square(t=1.0, tp=-0.3)
       .supercell(2, 2)
       .to_spinful()
       .nambu(singlet={(1, 0, 0): 0.1, (0, 1, 0): -0.1}))   # d-wave plaquette

mesh = MeshImFreq(beta=10.0, statistic="Fermion", n_iw=1024)
mu, n = m.find_mu(1.0, mesh, nk=16)
G = m.gloc(mesh, mu=mu, nk=16)      # a TRIQS BlockGf, ready for a solver
```

Requires a TRIQS installation for the emitters (`gloc`, `TBLattice`, `e_k`);
model construction itself needs only numpy.

## Itinerant carrier + correlated dimer

`itinerant_dimer` represents a two-site dimer cut from a multi-orbital
material. Each physical endpoint carries an itinerant orbital `c` and a
dimerizing orbital `d`, so the spinless basis is `(c1, d1, c2, d2)`:

```python
from qutbzoo import DimerParameters, itinerant_dimer

p = DimerParameters(
    carrier_hopping=1.0,
    carrier_intradimer_hopping=0.1,
    dimer_hopping=0.05,
    intradimer_hopping=1.5,
    hybridization=0.0,  # optional same-site c-d one-body mixing
    U_c=0.0,
    U_d=6.0,
    U_cd=2.0,
    J_H=0.5,    # positive is ferromagnetic Hund exchange
)
dimer = itinerant_dimer(p)

h_k = dimer.bloch_hamiltonian([0.25, 0.0])  # 4x4, one distinct spin
bands = dimer.bands([[0.0, 0.0], [0.5, 0.0]])

# Solver/magnetic-order side: spinful lattice plus separate interactions.
model = dimer.model
all_local_density = dimer.density_interaction  # U_c + U_d + same-site U_cd
hund = dimer.hund_exchange                     # same-site -J_H S_c.S_d
```

In the `(c1, d1, c2, d2)` basis the bare Bloch Hamiltonian is

```text
H0(k) = [[ ec(k), V,       -t_perp_c, 0          ],
         [ V*,    ed(k),    0,         -t_perp_d ],
         [-t_perp_c, 0,     ec(k),      V         ],
         [ 0,    -t_perp_d, V*,         ed(k)     ]].
```

For equivalent endpoints, parity separates this into bonding and antibonding
`2x2` carrier/dimer blocks; the closed-form result is available as
`dimer.symmetric_bands(kpts)`. Useful regimes are:

- `V=0`: distinct itinerant and dimerized orbital sectors;
- `t_d << t_c`: broad carrier bands moving through a narrow dimer background;
- `U_d << t_perp_d`: weakly interacting molecular-orbital dimer;
- `U_d >> t_perp_d`: correlated spin dimer with
  `Delta_ST -> 4*t_perp_d**2/U_d`.

Every interaction is strictly local to one endpoint:
`U_c*n_c_up*n_c_dn + U_d*n_d_up*n_d_dn + U_cd*n_c*n_d - J_H*S_c.S_d`.
There is no interaction across the dimer bond and no intercell interaction;
dimer correlations emerge from local `U_d` combined with the one-body
`t_perp_d`. `density_interaction` is ready for `local_operator`, while
`hund_exchange` is available for magnetic Hartree--Fock work.

The bare-band and isolated-dimer crossover figure is reproducible with

```bash
python examples/itinerant_correlated_dimer.py
```

## Validation examples

The examples form a progression from exact matrix checks to ordered cluster
DMFT calculations:

```bash
python examples/noninteracting_nambu_check.py
python examples/square_afm_dmft.py --quick
python examples/attractive_hubbard_swave_dmft.py --quick
python examples/afm_swave_particle_hole.py --quick
python examples/vertical_dimer_cdmft.py --check-only
python examples/vertical_dimer_cdmft.py --quick
python examples/plaquette_dwave_cdmft.py --quick
```

The particle-hole example is the strongest internal consistency test: at
half filling on the bipartite square lattice it compares the repulsive
antiferromagnet and attractive s-wave superconductor, which are related by an
exact transformation. The `--quick` runs are smoke tests, not converged
physics calculations.

Production parameter sweeps for the three smaller impurity problems are also
provided. Each writes HDF5 archives, individual logs, completion markers, and
a tab-separated manifest under `sweep_data/`. Set `QUICK=1` to test a sweep
with four inexpensive runs, `MAX_JOBS=N` to run independent points in
parallel, or `FORCE=1` to repeat completed points.

```bash
bash examples/sweep_attractive_hubbard.sh
bash examples/sweep_afm_swave_particle_hole.sh
bash examples/sweep_vertical_dimer.sh
```

## Tests

```bash
python -m pytest tests -q
```
