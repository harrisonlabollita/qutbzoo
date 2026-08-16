# QuTbZoo

A zoo of tight-binding lattice models that emit TRIQS objects.

Build a lattice model, transform it (spin, Nambu, spin spirals, supercells), and
emit what a solver needs — `H(k)`, `gf_struct`, `h_int`, measurement operators.
The aim is to go from a lattice to a TRIQS impurity problem without hand-deriving
index conventions along the way, so that exotic phases — unconventional
superconductivity, non-collinear magnetism — are set up correctly by construction.

```python
from qutbzoo import honeycomb

m = honeycomb(t=1.0)
m.bands([[0.0, 0.0, 0.0]])      # array([[-3.,  3.]])
```

## Tests

```bash
python -m pytest tests -q
```
