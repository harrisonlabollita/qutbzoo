"""Density-density interactions, split by locality.

A DMFT treatment of a model like the topological heavy-fermion Hamiltonian
does not hand the whole interaction to the solver. The *local* part becomes
the impurity ``h_int``; everything non-local is treated statically, as a
Hartree-Fock one-body term rebuilt from the current density matrix each
iteration. This module holds the interaction in one place so both halves are
generated from the same specification rather than written out twice.

Representation. Mirroring the hopping dict::

    H_int = 1/2 sum_R sum_ab V(R)_ab n_a(0) n_b(R)

with ``V(-R) = V(R)^T`` (each pair is therefore counted twice, hence the
1/2) and ``diag V(0) = 0`` (``n_a n_a = n_a`` for fermions, so a same-flavour
on-site term is a chemical potential, not an interaction).

In this language a Hubbard ``U`` is ``V(0)[a_up, a_dn] = U`` per orbital, and
the eight-flavour on-site term ``(U/2) sum_{f != f'} n_f n_f'`` is simply
``V(0)_ff' = U`` for all ``f != f'`` -- the same object, differently
populated.

Mean-field decoupling gives (see the derivation in ``hartree_fock``)

    Hartree:  t(0)[a, a] += sum_{R, b} V(R)_ab rho(0)_bb
    Fock:     t(R)[a, b] += -V(R)_ab conj(rho(R)_ab)

Not covered yet: spin-exchange interactions (a ``J S_f . S_c`` Hund coupling,
the ``H_J`` of the THF model) are not density-density and need their own
term type.
"""

from __future__ import annotations

import numpy as np

_TOL = 1e-12


class DensityDensity:
    """A set of density-density couplings over a :class:`BasisLayout`."""

    def __init__(self, layout, terms=None):
        if layout.has_nambu:
            raise NotImplementedError(
                "specify interactions before Nambu doubling: in the Nambu "
                "basis the hole block's density is 1 - n, so a density-density "
                "term written there means something different"
            )
        self.layout = layout
        self.terms: dict[tuple[int, int, int], np.ndarray] = {}
        for R, V in (terms or {}).items():
            self.terms[tuple(int(n) for n in R)] = np.asarray(V, dtype=float)

    # -- construction ---------------------------------------------------

    def _plus(self, R, V):
        R = tuple(int(n) for n in R)
        terms = {k: v.copy() for k, v in self.terms.items()}
        d = self.layout.dim
        terms[R] = terms.get(R, np.zeros((d, d))) + V
        minus = tuple(-n for n in R)
        if minus != R:
            terms[minus] = terms.get(minus, np.zeros((d, d))) + V.T
        return DensityDensity(self.layout, terms)

    def between(self, value, i, j, R=(0, 0, 0)):
        """Couple every index in ``i`` to every index in ``j`` across ``R``.

        ``i`` and ``j`` are index lists, typically from ``layout.select``,
        and should be disjoint. The term is symmetrised, so ``(i, j)`` at
        ``+R`` and ``(j, i)`` at ``-R`` describe the same physics.

        The resulting coefficient is exactly ``value``: the 1/2 in the
        Hamiltonian is cancelled by each pair appearing twice in the double
        sum, once as ``(a, b)`` and once as ``(b, a)`` (at ``R = 0``) or as
        the ``-R`` partner (otherwise).
        """
        R = tuple(int(n) for n in R)
        d = self.layout.dim
        V = np.zeros((d, d))
        for a in i:
            for b in j:
                if R == (0, 0, 0) and a == b:
                    raise ValueError(
                        f"index {a} coupled to itself at R=0: n_a n_a = n_a is "
                        "a chemical potential, not an interaction"
                    )
                V[a, b] += value
                if R == (0, 0, 0):
                    V[b, a] += value      # keep V(0) symmetric
        return self._plus(R, V)

    def hubbard(self, U, **where):
        """On-site ``U n_up n_dn`` on every orbital matching ``where``.

        ``where`` is an orbital-label selection, so
        ``hubbard(U, sublattice="f")`` puts U on the f orbitals only.
        """
        layout = self.layout
        if not layout.has_spin:
            raise ValueError("a Hubbard term needs a spinful layout")
        ups = layout.select(spin="up", **where)
        dns = layout.select(spin="dn", **where)
        # both lists run over the same site-orbitals in the same order: spin
        # is the slower axis, so index order within a spin block is identical
        assert len(ups) == len(dns)
        out = self
        for up, dn in zip(ups, dns):
            out = out.between(U, [up], [dn])
        return out

    def flavor_density(self, U, **where):
        """``(U/2) sum_{f != f'} n_f n_f'`` over all selected flavours.

        The multi-flavour on-site term of the THF model: every distinct pair
        of the selected states repels equally, spin included.
        """
        idx = self.layout.select(**where)
        out = self
        for n, a in enumerate(idx):
            for b in idx[n + 1:]:
                out = out.between(U, [a], [b])
        return out

    # -- validation -----------------------------------------------------

    def check(self):
        """Verify ``V(-R) = V(R)^T`` and that ``V(0)`` has no diagonal."""
        for R, V in self.terms.items():
            partner = self.terms.get(tuple(-n for n in R))
            if partner is None:
                if np.max(np.abs(V)) > _TOL:
                    raise ValueError(f"V({R}) has no counterpart at {tuple(-n for n in R)}")
                continue
            if not np.allclose(partner, V.T, atol=_TOL):
                raise ValueError(f"V({R}) and V({tuple(-n for n in R)}) are not transposes")
        V0 = self.terms.get((0, 0, 0))
        if V0 is not None and np.max(np.abs(np.diag(V0))) > _TOL:
            raise ValueError("V(0) has a nonzero diagonal (self-interaction)")
        return self

    # -- mean-field emitter ---------------------------------------------

    def hartree_fock(self, rho, fock=True):
        """One-body hoppings from a Hartree(-Fock) decoupling.

        Parameters
        ----------
        rho
            ``{R: matrix}`` with ``rho(R)[a, b] = <c^dag_a(0) c_b(R)>``.
            Missing displacements are taken as zero.
        fock
            Include the exchange term. Hartree alone is the usual choice for
            the long-range part of an extended Hubbard model.

        Returns a ``{R: matrix}`` dict that can be added straight onto a
        model's hoppings.
        """
        self.check()
        d = self.layout.dim
        rho = {tuple(int(n) for n in R): np.asarray(M) for R, M in rho.items()}
        occupations = np.real(np.diag(rho.get((0, 0, 0), np.zeros((d, d)))))

        out: dict[tuple[int, int, int], np.ndarray] = {}
        hartree = np.zeros((d, d), dtype=complex)
        for R, V in self.terms.items():
            # V or V.T is immaterial here: check() guarantees V(-R) = V(R)^T,
            # so the sum over all R is symmetric. Do not "fix" this to V.T.
            hartree += np.diag(V @ occupations)
            if fock:
                rho_R = rho.get(R)
                if rho_R is not None:
                    out[R] = out.get(R, np.zeros((d, d), dtype=complex)) - V * rho_R.conj()
        out[(0, 0, 0)] = out.get((0, 0, 0), np.zeros((d, d), dtype=complex)) + hartree
        return out

    # -- solver emitter -------------------------------------------------

    def local_operator(self, block_structure, tol: float = 1e-12):
        """The on-site part as a TRIQS ``Operator``, for the impurity solver.

        Only ``V(0)`` is emitted: everything at finite displacement is
        non-local and belongs in :meth:`hartree_fock` instead. Operator
        indices come from ``block_structure``, so they line up with the
        ``gf_struct`` the solver is built with.

        ``V(0)`` is symmetric with a zero diagonal, so the ``1/2 sum_ab`` of
        the Hamiltonian collapses to ``sum_{a<b}``.
        """
        from triqs.operators import Operator, n

        self.check()
        V0 = self.terms.get((0, 0, 0))
        op = Operator()
        if V0 is None:
            return op
        for a in range(self.layout.dim):
            for b in range(a + 1, self.layout.dim):
                if abs(V0[a, b]) <= tol:
                    continue
                block_a, inner_a = block_structure.index_of(a)
                block_b, inner_b = block_structure.index_of(b)
                op += float(V0[a, b]) * n(block_a, inner_a) * n(block_b, inner_b)
        return op

    def __repr__(self):
        return f"<DensityDensity dim={self.layout.dim} displacements={sorted(self.terms)}>"


def _number_operator(a, block_structure, tol=1e-12):
    """``n_a`` of the *model* basis, written in the block basis.

    Without a transform this is just ``n(block, inner)``. With one,
    ``c_a = sum_j Q[a, j] d_j``, so

        n_a = sum_jk conj(Q[a,j]) Q[a,k] d^dag_j d_k

    which is how a local interaction acquires its off-diagonal terms in a
    symmetry-adapted basis -- the same substitution usually written out as an
    explicit quadruple loop over Q.
    """
    from triqs.operators import Operator, c, c_dag, n

    Q = block_structure.transform
    if Q is None:
        block, inner = block_structure.index_of(a)
        return n(block, inner)

    op = Operator()
    for j in range(Q.shape[1]):
        if abs(Q[a, j]) <= tol:
            continue
        bj, ij = block_structure.index_of(j)
        for k in range(Q.shape[1]):
            if abs(Q[a, k]) <= tol:
                continue
            bk, ik = block_structure.index_of(k)
            op += np.conj(Q[a, j]) * Q[a, k] * c_dag(bj, ij) * c(bk, ik)
    return op


def reduced_nambu_hubbard(U, layout, block_structure, tol=1e-12, **where):
    """``U n_up n_dn`` written in the reduced ``(c_up, c_dn^dag)`` spinor.

    In that basis ``n_up = n_1`` but ``n_dn = 1 - n_2``, so

        U n_up n_dn = U n_1 - U n_1 n_2

    -- a quartic term with the *opposite* sign to the original, plus a linear
    term. Both are returned in one ``Operator``: the quadratic piece belongs
    with the interaction rather than in the lattice Hamiltonian, since it
    arises from normal-ordering the interaction itself.

    ``where`` selects which site-orbitals carry ``U``, by orbital label.
    """
    from triqs.operators import Operator

    if not layout.nambu_is_reduced:
        raise ValueError(
            "this form is specific to the reduced (c_up, c_dn^dag) spinor; "
            "for a normal basis use DensityDensity.hubbard"
        )
    n_so = layout.n_site_orbitals
    particles = layout.select(nambu="particle", **where)

    op = Operator()
    for p in particles:
        h = p + n_so                       # the hole partner of this orbital
        n_p = _number_operator(p, block_structure, tol)
        n_h = _number_operator(h, block_structure, tol)
        op += U * n_p - U * n_p * n_h

    # cthyb takes a real many-body operator. The coefficients pick up complex
    # dtype from Q even when the transform is real, so drop a negligible
    # imaginary part -- but refuse a genuinely complex one rather than
    # silently discarding it.
    if not op.imag.is_zero():
        raise ValueError(
            "the interaction came out genuinely complex in this basis, which "
            "a real-valued solver cannot take; check the transform"
        )
    return op.real
