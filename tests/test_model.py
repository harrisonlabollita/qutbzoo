"""LatticeModel construction helpers.

``add_hopping`` and ``add_hoppings`` differ in exactly one way -- whether the
conjugate partner is generated for you -- and mixing them up doubles a mean
field without breaking Hermiticity, so nothing downstream would object.
"""

import numpy as np
import pytest

from qutbzoo import chain, square


def test_add_hoppings_takes_the_dict_as_given():
    A = np.array([[0.3 + 0.2j]])
    m = chain(t=0.0)
    got = m.add_hoppings({(1, 0, 0): A, (-1, 0, 0): A.conj().T})
    assert np.allclose(got.hoppings[(1, 0, 0)], A)
    assert np.allclose(got.hoppings[(-1, 0, 0)], A.conj().T)


def test_add_hoppings_does_not_double_a_symmetric_dict():
    """The regression: a Hartree-Fock dict already lists both +R and -R.

    Routing it through add_hopping conjugates each entry back in, doubling the
    result -- and the doubled dict is still Hermitian, so the constructor
    accepts it and the error shows up only as a mean field twice too strong.
    """
    A = np.array([[0.3 + 0.2j]])
    hf = {(1, 0, 0): A, (-1, 0, 0): A.conj().T}
    m = chain(t=0.0)

    correct = m.add_hoppings(hf)
    doubled = m
    for R, t in hf.items():
        doubled = doubled.add_hopping(R, t)

    assert np.allclose(doubled.hoppings[(1, 0, 0)], 2 * correct.hoppings[(1, 0, 0)])
    assert not np.allclose(doubled.hoppings[(1, 0, 0)], correct.hoppings[(1, 0, 0)])


def test_add_hoppings_rejects_a_non_hermitian_dict():
    """Nothing conjugates the partner in, so an inconsistent dict has to be
    caught at construction rather than silently producing a non-Hermitian
    H(k)."""
    with pytest.raises(ValueError, match="Hermitian conjugates|no counterpart"):
        chain(t=0.0).add_hoppings({(1, 0, 0): np.array([[0.3 + 0.2j]])})


def test_add_hoppings_accumulates_onto_existing_hoppings():
    m = square(t=1.0)
    before = m.hoppings[(1, 0, 0)].copy()
    got = m.add_hoppings({(1, 0, 0): np.array([[0.25]]), (-1, 0, 0): np.array([[0.25]])})
    assert np.allclose(got.hoppings[(1, 0, 0)], before + 0.25)


def test_add_hoppings_leaves_the_receiver_alone():
    m = square(t=1.0)
    before = {R: t.copy() for R, t in m.hoppings.items()}
    m.add_hoppings({(1, 0, 0): np.array([[0.25]]), (-1, 0, 0): np.array([[0.25]])})
    for R, t in before.items():
        assert np.allclose(m.hoppings[R], t)
