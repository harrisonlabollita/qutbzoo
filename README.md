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

## Tests

```bash
python -m pytest tests -q
```
