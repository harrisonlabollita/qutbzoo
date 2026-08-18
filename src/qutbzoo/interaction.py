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
    Fock:     t(R)[a, b] += -V(-R)_ab rho(R)_ab

with ``rho(R)[a, b] = <c^dag_b(0) c_a(R)>`` -- TRIQS's index order, which is
why the Fock term pairs ``rho(R)`` with ``V(-R) = V(R)^T`` rather than with
``V(R)``.

Spin- and flavour-exchange couplings (a ``J S_f . S_c`` Hund term, the
``H_J`` of the THF model) are not density-density and live in
:class:`Exchange`, further down.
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
            Only one of each ``+/-R`` pair need be supplied: the partner is
            ``rho(R)^dagger``, which is exact rather than an approximation.
        fock
            Include the exchange term. Hartree alone is the usual choice for
            the long-range part of an extended Hubbard model.

        Returns a ``{R: matrix}`` dict listing both ``+R`` and ``-R``, ready
        for :meth:`~qutbzoo.model.LatticeModel.add_hoppings` -- not
        ``add_hopping``, which would conjugate each entry back in and double
        the result.

        A displacement carrying a coupling but no density matrix raises. It
        would otherwise degrade silently to Hartree-only, and the exchange
        term at finite ``R`` is frequently the whole physics: in MoTe2/WSe2 it
        *is* the spin loop current that opens the topological gap.
        """
        self.check()
        d = self.layout.dim
        rho = {tuple(int(n) for n in R): np.asarray(M) for R, M in rho.items()}
        for R in list(rho):
            minus = tuple(-n for n in R)
            rho.setdefault(minus, rho[R].conj().T)
        occupations = np.real(np.diag(rho.get((0, 0, 0), np.zeros((d, d)))))

        out: dict[tuple[int, int, int], np.ndarray] = {}
        hartree = np.zeros((d, d), dtype=complex)
        for R, V in self.terms.items():
            # V or V.T is immaterial here: check() guarantees V(-R) = V(R)^T,
            # so the sum over all R is symmetric. Do not "fix" this to V.T.
            hartree += np.diag(V @ occupations)
            if not fock or np.max(np.abs(V)) <= _TOL:
                continue
            if R not in rho:
                raise KeyError(
                    f"no density matrix at {R}, where the interaction has a "
                    "coupling; the Fock term there cannot be built. Pass that "
                    "displacement (or its negative) to density_matrices()"
                )
            # V(-R), not V(R). rho follows TRIQS's index order,
            # rho(R)[a,b] = <c^dag_b(0) c_a(R)>, so the coupling that belongs
            # with element [a,b] is V(R)[b,a] = V(-R)[a,b]. On a symmetric
            # V(R) the two agree, which is why an f-f term looks fine either
            # way and an f-c one does not.
            minus = tuple(-n for n in R)
            out[R] = out.get(R, np.zeros((d, d), dtype=complex)) - self.terms[minus] * rho[R]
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


class Exchange:
    """Products of two one-body operators -- exchange couplings.

    Density-density is the special case where both operators are diagonal.
    The general form kept here is::

        H_X = 1/2 sum_R sum_n g_n (tr A_n c^dag c)(0) (tr B_n c^dag c)(R)

    written out, ``1/2 sum_R sum_n g_n sum_abcd A_n[a,b] B_n[c,d]
    c^dag_a(0) c_b(0) c^dag_c(R) c_d(R)``. A term is therefore a
    ``(R, g, A, B)`` quadruple with ``A`` and ``B`` dense ``(dim, dim)``
    matrices, and *not* the rank-4 tensor it formally defines: keeping the
    factorisation makes every mean-field contraction a plain matrix product
    rather than a ``dim**4`` object (5 MB per displacement already at the
    24 flavours of a heavy-fermion model).

    ``J S_i . S_j`` is three such terms, one per Pauli component -- which is
    what :meth:`spin_exchange` builds.

    As for :class:`DensityDensity`, each ``+/-R`` pair is listed twice and
    the 1/2 cancels against that.

    **The two operators must act on disjoint sets of states at R = 0.** The
    Wick decoupling below assumes the bilinear at 0 and the one at R
    anticommute freely; when they share a state there is an extra contact
    term ``delta_bc c^dag_a c_d`` from reordering, which is a one-body
    operator, not an interaction. Disjointness is what the physical cases --
    f against c, one site against another -- satisfy anyway.
    """

    def __init__(self, layout, terms=None):
        if layout.has_nambu:
            raise NotImplementedError(
                "specify interactions before Nambu doubling: in the Nambu "
                "basis c^dag c in the hole block is 1 - n, so a term written "
                "there means something different"
            )
        self.layout = layout
        self.terms = list(terms or [])

    # -- construction ---------------------------------------------------

    def between_operators(self, g, A, B, R=(0, 0, 0)) -> "Exchange":
        """Add ``g (A-bilinear at 0) (B-bilinear at R)``, and its partner.

        The partner at ``-R`` is ``(conj(g), B^dag, A^dag)``, which is what
        makes ``H_X`` Hermitian; at ``R = 0`` it is the ``(A, B) -> (B, A)``
        symmetrisation, the analogue of keeping ``V(0)`` symmetric.
        """
        d = self.layout.dim
        A = np.asarray(A, dtype=complex).reshape(d, d)
        B = np.asarray(B, dtype=complex).reshape(d, d)
        R = tuple(int(n) for n in R)
        minus = tuple(-n for n in R)
        return Exchange(self.layout, self.terms + [
            (R, complex(g), A, B),
            (minus, np.conj(complex(g)), B.conj().T, A.conj().T),
        ])

    def spin_exchange(self, J, where_a, where_b, R=(0, 0, 0)) -> "Exchange":
        """``J S_a . S_b`` between two label-selected groups of orbitals.

        ``where_a`` and ``where_b`` are selection dicts, e.g.
        ``spin_exchange(J, {"layer": "f"}, {"layer": "c"})``. Positive ``J``
        is antiferromagnetic, the Kondo/Hund sign convention.

        ``S = sigma / 2``, while :func:`qutbzoo.measure.operator` returns
        ``sigma``, hence the 1/4.
        """
        from .measure import operator

        out = self
        for name in ("sx", "sy", "sz"):
            A = operator(self.layout, name, **where_a)
            B = operator(self.layout, name, **where_b)
            out = out.between_operators(0.25 * J, A, B, R=R)
        return out

    # -- validation -----------------------------------------------------

    @staticmethod
    def _support(M):
        rows, cols = np.nonzero(np.abs(M) > _TOL)
        return set(rows.tolist()) | set(cols.tolist())

    def check(self) -> "Exchange":
        """Verify the R = 0 disjointness the decoupling relies on."""
        for R, g, A, B in self.terms:
            if R != (0, 0, 0) or abs(g) <= _TOL:
                continue
            shared = self._support(A) & self._support(B)
            if shared:
                raise ValueError(
                    f"the two operators of an R=0 exchange term share states "
                    f"{sorted(shared)}. Reordering them then leaves a one-body "
                    "contact term, so this is not a pure interaction; couple "
                    "disjoint groups (f against c, site against site) instead"
                )
        return self

    # -- mean-field emitter ---------------------------------------------

    def hartree_fock(self, rho, fock=True):
        """One-body hoppings from a Hartree(-Fock) decoupling of ``H_X``.

        With ``rho(R)[p,q] = <c^dag_q(0) c_p(R)>`` (TRIQS's index order, as
        :func:`qutbzoo.greens.density_matrices` returns), Wick's theorem on
        one term ``g A(0) B(R)`` gives a direct and an exchange contraction,

            <c^dag_a(0) c_b(0) c^dag_c(R) c_d(R)>
                = rho(0)[b,a] rho(0)[d,c] - rho(R)[d,a] conj(rho(R)[c,b])

        and replacing one factor of each product by its expectation value
        leaves four one-body terms::

            t(0)  += 1/2 g tr(A rho(0)) B          direct, B side
            t(0)  += 1/2 g tr(B rho(0)) A          direct, A side
            t(R)  += -1/2 g B rho(R) A             exchange
            t(-R) += -1/2 g A conj(rho(R))^T B     exchange, conjugate

        Setting ``A = |a><a|``, ``B = |c><c|`` and ``g = V`` collapses this to
        :meth:`DensityDensity.hartree_fock` exactly, which is how it is
        tested -- that module is checked against a published closed form.

        Returns ``{R: matrix}`` listing both ``+R`` and ``-R``, for
        :meth:`~qutbzoo.model.LatticeModel.add_hoppings`.
        """
        self.check()
        d = self.layout.dim
        rho = {tuple(int(n) for n in R): np.asarray(M) for R, M in rho.items()}
        for R in list(rho):
            rho.setdefault(tuple(-n for n in R), rho[R].conj().T)
        zero = (0, 0, 0)
        rho0 = rho.get(zero)
        if rho0 is None:
            raise KeyError("the local density matrix rho((0,0,0)) is required")

        out: dict[tuple[int, int, int], np.ndarray] = {}

        def add(R, matrix):
            out[R] = out.get(R, np.zeros((d, d), dtype=complex)) + matrix

        for R, g, A, B in self.terms:
            if abs(g) <= _TOL:
                continue
            add(zero, 0.5 * g * np.trace(A @ rho0) * B)
            add(zero, 0.5 * g * np.trace(B @ rho0) * A)
            if not fock:
                continue
            if R not in rho:
                raise KeyError(
                    f"no density matrix at {R}, where an exchange term acts; "
                    "pass that displacement (or its negative) to "
                    "density_matrices()"
                )
            add(R, -0.5 * g * (B @ rho[R] @ A))
            add(tuple(-n for n in R), -0.5 * g * (A @ rho[R].conj().T @ B))
        return out

    def __repr__(self):
        return (f"<Exchange dim={self.layout.dim} terms={len(self.terms)} "
                f"displacements={sorted({R for R, *_ in self.terms})}>")
