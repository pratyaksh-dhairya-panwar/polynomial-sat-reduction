"""
poly_to_sat.py
==============
Reduction of polynomial equations over Z[i]/(p)  (Gaussian integers mod p)
to SAT (CNF), using a correctness-first bitvector encoding.

Mathematical foundation
-----------------------
* Variables take values in Z[i]/(p) = { a + b·i  |  a, b ∈ F_p }.
* Each variable uses TWO field-element bitvectors:
    - real_bits  (nbits wide, LSB-first) encodes the real part  a ∈ [0, p)
    - imag_bits  (nbits wide, LSB-first) encodes the imaginary part b ∈ [0, p)
  where  nbits = ceil(log2(p)).
* Complex addition:   (a+bi) + (c+di) = (a+c) + (b+d)i           (mod p)
* Complex multiplication:
      (a+bi)·(c+di) = (ac − bd) + (ad + bc)i                      (mod p)
* For a polynomial f with integer coefficients, f = 0 in Z[i]/(p) means
  BOTH the real AND imaginary parts of the evaluated sum equal zero.

Behaviour of Z[i]/(p) by prime class
--------------------------------------
  p = 2          : Z[i]/(2) ≅ F_2[x]/(x²)  – has zero-divisors
  p ≡ 1 (mod 4)  : Z[i]/(p) ≅ F_p × F_p   – splits; has zero-divisors
  p ≡ 3 (mod 4)  : Z[i]/(p) ≅ GF(p²)      – a genuine field extension

SAT Solver: Glucose3 from python-sat (PySAT).
"""

import math
import random
from itertools import product as iter_product
from typing import Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Type aliases
# ─────────────────────────────────────────────────────────────────────────────

Term        = Tuple[int, Dict[str, int]]          # (coeff, {var: exponent})
Equation    = List[Term]
System      = List[Equation]
GaussInt    = Tuple[int, int]                     # (real mod p, imag mod p)
ComplexBits = Tuple[List[int], List[int]]         # (real_bits, imag_bits) for SAT circuit


# ─────────────────────────────────────────────────────────────────────────────
# Python-level Gaussian integer arithmetic over F_p  (brute-force / verify)
# ─────────────────────────────────────────────────────────────────────────────

def _gauss_add(x: GaussInt, y: GaussInt, p: int) -> GaussInt:
    """(x + y) in Z[i]/(p)."""
    return ((x[0] + y[0]) % p, (x[1] + y[1]) % p)


def _gauss_mul(x: GaussInt, y: GaussInt, p: int) -> GaussInt:
    """(x * y) in Z[i]/(p)  using (a+bi)(c+di) = (ac-bd) + (ad+bc)i."""
    return (
        (x[0]*y[0] - x[1]*y[1]) % p,
        (x[0]*y[1] + x[1]*y[0]) % p,
    )


def _gauss_scale(c: int, x: GaussInt, p: int) -> GaussInt:
    """Multiply Gaussian integer x by integer scalar c mod p."""
    c = int(c) % p
    return (c * x[0] % p, c * x[1] % p)


def _gauss_pow(x: GaussInt, e: int, p: int) -> GaussInt:
    """x^e in Z[i]/(p) via binary exponentiation."""
    if e == 0:
        return (1, 0)
    result: GaussInt = (1, 0)
    base = x
    while e > 0:
        if e & 1:
            result = _gauss_mul(result, base, p)
        e >>= 1
        if e > 0:
            base = _gauss_mul(base, base, p)
    return result


def _fmt_gauss(g: GaussInt) -> str:
    """Pretty-print a Gaussian integer as 'a+bi' or 'a-bi'."""
    a, b = g
    if b == 0:
        return str(a)
    if a == 0:
        return f"{b}i"
    sign = "+" if b >= 0 else ""
    return f"{a}{sign}{b}i"


# ─────────────────────────────────────────────────────────────────────────────
# CNF Builder  –  Tseitin gate library
# ─────────────────────────────────────────────────────────────────────────────

class CNFBuilder:
    """
    Incrementally builds a CNF formula using Tseitin encodings.
    Variables are positive integers starting at 1.
    A negative literal -v means the negation of variable v.
    """

    def __init__(self) -> None:
        self.num_vars: int = 0
        self.clauses:  List[List[int]] = []

    # ── variable allocation ──────────────────────────────────────────────────

    def new_var(self) -> int:
        self.num_vars += 1
        return self.num_vars

    def new_vars(self, n: int) -> List[int]:
        return [self.new_var() for _ in range(n)]

    # ── clause addition ──────────────────────────────────────────────────────

    def add_clause(self, clause: List[int]) -> None:
        self.clauses.append(clause)

    # ── constant forcing ─────────────────────────────────────────────────────

    def force_false(self, v: int) -> None:
        """Unit clause  [-v]  forces v = 0."""
        self.add_clause([-v])

    def force_true(self, v: int) -> None:
        """Unit clause  [v]  forces v = 1."""
        self.add_clause([v])

    # ── basic gates ──────────────────────────────────────────────────────────

    def gate_not(self, a: int) -> int:
        """o = ¬a."""
        o = self.new_var()
        self.add_clause([-a, -o])   # a → ¬o
        self.add_clause([ a,  o])   # ¬a → o
        return o

    def gate_and(self, a: int, b: int) -> int:
        """o = a ∧ b."""
        o = self.new_var()
        self.add_clause([-a, -b,  o])  # a ∧ b → o
        self.add_clause([ a,     -o])  # ¬a → ¬o
        self.add_clause([ b,     -o])  # ¬b → ¬o
        return o

    def gate_or(self, a: int, b: int) -> int:
        """o = a ∨ b."""
        o = self.new_var()
        self.add_clause([ a,  b, -o])  # ¬a ∧ ¬b → ¬o
        self.add_clause([-a,      o])  # a → o
        self.add_clause([-b,      o])  # b → o
        return o

    def gate_xor(self, a: int, b: int) -> int:
        """o = a ⊕ b."""
        o = self.new_var()
        self.add_clause([-a, -b, -o])  # a=1,b=1 → o=0
        self.add_clause([ a,  b, -o])  # a=0,b=0 → o=0
        self.add_clause([ a, -b,  o])  # a=0,b=1 → o=1
        self.add_clause([-a,  b,  o])  # a=1,b=0 → o=1
        return o

    def gate_mux(self, sel: int, a: int, b: int) -> int:
        """
        o = b  if sel=1
        o = a  if sel=0
        """
        o = self.new_var()
        self.add_clause([ sel, -a,  o])
        self.add_clause([ sel,  a, -o])
        self.add_clause([-sel, -b,  o])
        self.add_clause([-sel,  b, -o])
        return o

    # ── multi-input gates ────────────────────────────────────────────────────

    def gate_and_many(self, lits: List[int]) -> int:
        if not lits:
            t = self.new_var(); self.force_true(t); return t
        cur = lits[0]
        for x in lits[1:]:
            cur = self.gate_and(cur, x)
        return cur

    def gate_or_many(self, lits: List[int]) -> int:
        if not lits:
            f = self.new_var(); self.force_false(f); return f
        cur = lits[0]
        for x in lits[1:]:
            cur = self.gate_or(cur, x)
        return cur


# ─────────────────────────────────────────────────────────────────────────────
# Bitvector arithmetic for F_p  (real-part building blocks)
# ─────────────────────────────────────────────────────────────────────────────

class BitVecArith:
    """
    Unsigned bitvector arithmetic with modular reduction mod p.

    Representation
    --------------
    Bitvectors are LSB-first lists of SAT variable indices (positive ints).
    The integer value of a list [b0, b1, …, bn-1] is  Σ b_i * 2^i.

    All public field-element bitvectors have exactly `nbits` bits and are
    constrained to represent values in [0, p).

    Complex / Gaussian integer support
    ------------------------------------
    ComplexBits = (real_bits, imag_bits) where each part is an nbits-wide
    field element bitvector.  Operations  complex_add, complex_mul,
    complex_const_mul, complex_assert_zero, and new_complex_element
    work on ComplexBits pairs.
    """

    def __init__(self, cnf: CNFBuilder, p: int) -> None:
        if p < 2:
            raise ValueError(f"p must be >= 2, got {p}")
        self.cnf   = cnf
        self.p     = p
        self.nbits = max(1, math.ceil(math.log2(p)))

    # ── constant bitvectors ──────────────────────────────────────────────────

    def _alloc_const(self, value: int, nbits: int) -> List[int]:
        bits = []
        for i in range(nbits):
            v = self.cnf.new_var()
            if (value >> i) & 1:
                self.cnf.force_true(v)
            else:
                self.cnf.force_false(v)
            bits.append(v)
        return bits

    def const_bits(self, value: int, nbits: Optional[int] = None) -> List[int]:
        if nbits is None:
            nbits = self.nbits
        return self._alloc_const(int(value) % self.p, nbits)

    def zero(self, nbits: Optional[int] = None) -> List[int]:
        if nbits is None:
            nbits = self.nbits
        return self._alloc_const(0, nbits)

    # ── zero-extend ──────────────────────────────────────────────────────────

    def extend(self, bits: List[int], target_len: int) -> List[int]:
        if len(bits) >= target_len:
            return bits[:target_len]
        padding = self._alloc_const(0, target_len - len(bits))
        return bits + padding

    # ── field-element variables ──────────────────────────────────────────────

    def new_element(self) -> List[int]:
        """Create a fresh free variable in F_p, constrained to [0, p)."""
        bits = self.cnf.new_vars(self.nbits)
        self._constrain_lt_p(bits)
        return bits

    # ── comparison to a constant ─────────────────────────────────────────────

    def _is_lt_const(self, bits: List[int], val: int) -> int:
        n = len(bits)
        if val <= 0:
            f = self.cnf.new_var(); self.cnf.force_false(f); return f
        if val >= (1 << n):
            t = self.cnf.new_var(); self.cnf.force_true(t);  return t

        eq_prefix = self.cnf.new_var()
        self.cnf.force_true(eq_prefix)

        lt_terms = []
        for i in range(n - 1, -1, -1):
            cbit = (val >> i) & 1
            ai   = bits[i]

            if cbit == 1:
                not_ai = self.cnf.gate_not(ai)
                term   = self.cnf.gate_and(eq_prefix, not_ai)
                lt_terms.append(term)

            ai_eq = ai if cbit == 1 else self.cnf.gate_not(ai)
            eq_prefix = self.cnf.gate_and(eq_prefix, ai_eq)

        if not lt_terms:
            f = self.cnf.new_var(); self.cnf.force_false(f); return f

        return self.cnf.gate_or_many(lt_terms)

    def _constrain_lt_p(self, bits: List[int]) -> None:
        lt = self._is_lt_const(bits, self.p)
        self.cnf.force_true(lt)

    # ── unsigned addition ────────────────────────────────────────────────────

    def add_bits(self, a: List[int], b: List[int]) -> List[int]:
        n = max(len(a), len(b))
        a = self.extend(a, n)
        b = self.extend(b, n)

        out   = []
        carry = self.cnf.new_var()
        self.cnf.force_false(carry)

        for i in range(n):
            s     = self.cnf.gate_xor(a[i], b[i])
            s     = self.cnf.gate_xor(s, carry)
            out.append(s)

            ab    = self.cnf.gate_and(a[i], b[i])
            ac    = self.cnf.gate_and(a[i], carry)
            bc    = self.cnf.gate_and(b[i], carry)
            carry = self.cnf.gate_or(ab, self.cnf.gate_or(ac, bc))

        out.append(carry)
        return out

    # ── unsigned subtraction ─────────────────────────────────────────────────

    def sub_bits(self, a: List[int], b: List[int]) -> Tuple[List[int], int]:
        n = max(len(a), len(b))
        a = self.extend(a, n)
        b = self.extend(b, n)

        out    = []
        borrow = self.cnf.new_var()
        self.cnf.force_false(borrow)

        for i in range(n):
            d      = self.cnf.gate_xor(a[i], b[i])
            d      = self.cnf.gate_xor(d, borrow)
            out.append(d)

            not_ai = self.cnf.gate_not(a[i])
            nb     = self.cnf.gate_and(not_ai, b[i])
            nc     = self.cnf.gate_and(not_ai, borrow)
            bc     = self.cnf.gate_and(b[i],   borrow)
            borrow = self.cnf.gate_or(nb, self.cnf.gate_or(nc, bc))

        return out, borrow

    # ── unsigned multiplication ──────────────────────────────────────────────

    def mul_bits(self, a: List[int], b: List[int]) -> List[int]:
        na, nb     = len(a), len(b)
        prod_bits  = na + nb
        extra      = math.ceil(math.log2(nb + 1)) + 1 if nb > 0 else 1
        w          = prod_bits + extra

        acc = self._alloc_const(0, w)

        for i in range(nb):
            partial = []
            for k in range(w):
                j = k - i
                if 0 <= j < na:
                    partial.append(self.cnf.gate_and(a[j], b[i]))
                else:
                    z = self.cnf.new_var()
                    self.cnf.force_false(z)
                    partial.append(z)

            tmp = self.add_bits(acc, partial)
            self.cnf.force_false(tmp[w])
            acc = tmp[:w]

        for k in range(prod_bits, w):
            self.cnf.force_false(acc[k])

        return acc[:prod_bits]

    # ── modular reduction ────────────────────────────────────────────────────

    def mod_reduce(self, bits: List[int]) -> List[int]:
        n = len(bits)

        if n < self.nbits:
            return self.extend(bits, self.nbits)
        if n == self.nbits and self.p == (1 << self.nbits):
            return list(bits)

        if n == self.nbits:
            bits = self.extend(bits, self.nbits + 1)
            n = self.nbits + 1

        max_val = (1 << n) - 1
        k = 0
        while self.p * (1 << (k + 1)) <= max_val:
            k += 1

        current  = list(bits)
        cur_len  = n

        while k >= 0:
            multiple = self.p * (1 << k)
            if multiple < (1 << cur_len):
                mbits        = self._alloc_const(multiple, cur_len)
                diff, borrow = self.sub_bits(current, mbits)
                subtract     = self.cnf.gate_not(borrow)
                new_current  = [
                    self.cnf.gate_mux(subtract, current[i], diff[i])
                    for i in range(cur_len)
                ]
                current = new_current
            k -= 1

        for i in range(self.nbits, cur_len):
            self.cnf.force_false(current[i])

        return current[:self.nbits]

    # ── field operations (real) ──────────────────────────────────────────────

    def field_add(self, a: List[int], b: List[int]) -> List[int]:
        """(a + b) mod p."""
        s = self.add_bits(a, b)
        return self.mod_reduce(s)

    def field_sub(self, a: List[int], b: List[int]) -> List[int]:
        """(a - b) mod p  =  (a + (p-1)·b) mod p."""
        neg_b = self.field_const_mul(self.p - 1, b)
        return self.field_add(a, neg_b)

    def field_mul(self, a: List[int], b: List[int]) -> List[int]:
        """(a * b) mod p."""
        prod = self.mul_bits(a, b)
        return self.mod_reduce(prod)

    def field_const_mul(self, c: int, a: List[int]) -> List[int]:
        """(c * a) mod p  where c is a Python integer constant."""
        c = int(c) % self.p
        if c == 0:
            return self.zero()
        if c == 1:
            return list(a[:self.nbits])
        cb = self._alloc_const(c, self.nbits)
        return self.field_mul(cb, a)

    def assert_zero(self, bits: List[int]) -> None:
        """Assert that the field element represented by *bits* equals 0."""
        for b in bits[:self.nbits]:
            self.cnf.force_false(b)

    # ── complex / Gaussian integer operations ────────────────────────────────

    def new_complex_element(self) -> ComplexBits:
        """Fresh free variable in Z[i]/(p): two independent F_p elements."""
        return (self.new_element(), self.new_element())

    def complex_zero(self) -> ComplexBits:
        """The constant (0, 0) in Z[i]/(p)."""
        return (self.zero(), self.zero())

    def complex_one(self) -> ComplexBits:
        """The constant (1, 0) in Z[i]/(p)."""
        return (self.const_bits(1), self.zero())

    def complex_add(self, a: ComplexBits, b: ComplexBits) -> ComplexBits:
        """(a + b) in Z[i]/(p)  component-wise."""
        return (self.field_add(a[0], b[0]), self.field_add(a[1], b[1]))

    def complex_mul(self, a: ComplexBits, b: ComplexBits) -> ComplexBits:
        """
        (a + bi)(c + di) = (ac - bd) + (ad + bc)i  mod p.

        Circuit:
          prod_rr = a.re * b.re
          prod_ii = a.im * b.im
          prod_ri = a.re * b.im
          prod_ir = a.im * b.re
          real_part = prod_rr - prod_ii  (mod p)
          imag_part = prod_ri + prod_ir  (mod p)
        """
        prod_rr   = self.field_mul(a[0], b[0])
        prod_ii   = self.field_mul(a[1], b[1])
        prod_ri   = self.field_mul(a[0], b[1])
        prod_ir   = self.field_mul(a[1], b[0])
        real_part = self.field_sub(prod_rr, prod_ii)
        imag_part = self.field_add(prod_ri, prod_ir)
        return (real_part, imag_part)

    def complex_const_mul(self, c: int, a: ComplexBits) -> ComplexBits:
        """(c * a) mod p  where c is an integer constant."""
        c = int(c) % self.p
        if c == 0:
            return self.complex_zero()
        if c == 1:
            return (list(a[0][:self.nbits]), list(a[1][:self.nbits]))
        return (self.field_const_mul(c, a[0]), self.field_const_mul(c, a[1]))

    def complex_assert_zero(self, a: ComplexBits) -> None:
        """Assert both real and imaginary parts equal 0 mod p."""
        self.assert_zero(a[0])
        self.assert_zero(a[1])


# ─────────────────────────────────────────────────────────────────────────────
# Polynomial-system-to-SAT encoder  (over Z[i]/(p))
# ─────────────────────────────────────────────────────────────────────────────

class PolyToSAT:
    """
    Encode a system of polynomial equations over Z[i]/(p) as a SAT (CNF) instance.

    Equation format
    ---------------
    Each equation is a list of (coeff, monomial) pairs, where:
      coeff    – Python integer (may be negative, will be reduced mod p)
      monomial – dict {variable_name: exponent}
                 An empty dict {} represents the constant 1.

    Variables take values in Z[i]/(p) = { a + b·i | a,b ∈ F_p }.
    A solution is returned as  {var_name: (real, imag)}  (both in [0, p)).

    Example:  3*x^2 - 5 = 0  is  [(3, {'x': 2}), (-5, {})]
    """

    def __init__(self, p: int) -> None:
        self.p         = p
        self.cnf       = CNFBuilder()
        self.arith     = BitVecArith(self.cnf, p)
        self.variables: Dict[str, ComplexBits] = {}
        self.equations: List[Equation]         = []
        self._built    = False

    # ── public API ───────────────────────────────────────────────────────────

    def add_variable(self, name: str) -> ComplexBits:
        if name not in self.variables:
            self.variables[name] = self.arith.new_complex_element()
        return self.variables[name]

    def add_equation(self, terms: Equation) -> None:
        if self._built:
            raise RuntimeError("Cannot add equations after building the circuit.")
        self.equations.append(terms)

    def solve_with_pysat(self) -> Optional[Dict[str, GaussInt]]:
        """
        Build the circuit (if not already done) and call Glucose3.
        Returns a dict {variable_name: (real, imag)} if SAT, else None.
        """
        try:
            from pysat.solvers import Glucose3
        except ImportError:
            raise RuntimeError("PySAT not installed.  Run: pip install python-sat")

        self._build_circuit()

        g = Glucose3()
        for clause in self.cnf.clauses:
            g.add_clause(clause)

        sat = g.solve()
        if not sat:
            g.delete()
            return None

        model      = g.get_model()
        g.delete()
        assignment = {abs(lit): (lit > 0) for lit in model}

        sol: Dict[str, GaussInt] = {}
        for name, (re_bits, im_bits) in self.variables.items():
            re = sum((1 << i) for i, b in enumerate(re_bits) if assignment.get(b, False))
            im = sum((1 << i) for i, b in enumerate(im_bits) if assignment.get(b, False))
            sol[name] = (re, im)
        return sol

    def get_cnf_stats(self) -> Dict:
        self._build_circuit()
        return {
            "num_sat_variables": self.cnf.num_vars,
            "num_clauses":       len(self.cnf.clauses),
            "num_field_vars":    len(self.variables),
            "prime":             self.p,
            "bits_per_element":  self.arith.nbits,
        }

    # ── internal circuit builder ─────────────────────────────────────────────

    def _build_circuit(self) -> None:
        if self._built:
            return
        self._built = True
        for terms in self.equations:
            acc = self.arith.complex_zero()
            for coeff, monomial in terms:
                mono_val = self._compute_monomial(monomial)
                term_val = self.arith.complex_const_mul(coeff, mono_val)
                acc      = self.arith.complex_add(acc, term_val)
            self.arith.complex_assert_zero(acc)

    def _pow_field(self, base: ComplexBits, exp: int) -> ComplexBits:
        """Fast complex exponentiation by squaring in Z[i]/(p)."""
        if exp == 0:
            return self.arith.complex_one()
        if exp == 1:
            return (list(base[0]), list(base[1]))
        result = self.arith.complex_one()
        b, e   = (list(base[0]), list(base[1])), exp
        while e > 0:
            if e & 1:
                result = self.arith.complex_mul(result, b)
            e >>= 1
            if e > 0:
                b = self.arith.complex_mul(b, b)
        return result

    def _compute_monomial(self, monomial: Dict[str, int]) -> ComplexBits:
        out = self.arith.complex_one()
        for var, exp in monomial.items():
            if var not in self.variables:
                raise ValueError(f"Unknown variable: '{var}'")
            if exp < 0:
                raise ValueError("Negative exponents are not supported.")
            if exp == 0:
                continue
            out = self.arith.complex_mul(
                out, self._pow_field(self.variables[var], exp)
            )
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers shared by tester and runner
# ─────────────────────────────────────────────────────────────────────────────

def verify_solution(
    equations: System,
    solution:  Dict[str, GaussInt],
    p:         int,
) -> bool:
    """Return True iff *solution* satisfies every equation in Z[i]/(p)."""
    for terms in equations:
        total: GaussInt = (0, 0)
        for coeff, mono in terms:
            c       = int(coeff) % p
            mono_val: GaussInt = (1, 0)
            for v, exp in mono.items():
                mono_val = _gauss_mul(mono_val, _gauss_pow(solution[v], exp, p), p)
            term_val = _gauss_scale(c, mono_val, p)
            total    = _gauss_add(total, term_val, p)
        if total != (0, 0):
            return False
    return True


def brute_force_solve(
    p:         int,
    var_names: List[str],
    equations: System,
) -> Optional[Dict[str, GaussInt]]:
    """
    Exhaustive search over Z[i]/(p)^n  (p² choices per variable).
    Only feasible for small p and n.
    """
    domain = list(iter_product(range(p), repeat=2))   # all (a, b) ∈ F_p × F_p
    for combo in iter_product(domain, repeat=len(var_names)):
        asg = dict(zip(var_names, combo))
        if verify_solution(equations, asg, p):
            return asg
    return None


def _is_prime(p: int) -> bool:
    if p < 2:
        return False
    if p % 2 == 0:
        return p == 2
    d = 3
    while d * d <= p:
        if p % d == 0:
            return False
        d += 2
    return True


def eval_system(
    equations:  System,
    assignment: Dict[str, GaussInt],
    p:          int,
) -> List[GaussInt]:
    """
    Return the list of residues (as GaussInt) for each equation
    evaluated at *assignment* in Z[i]/(p).
    """
    residues: List[GaussInt] = []
    for eq in equations:
        total: GaussInt = (0, 0)
        for coeff, mono in eq:
            c       = int(coeff) % p
            mono_val: GaussInt = (1, 0)
            for v, exp in mono.items():
                mono_val = _gauss_mul(mono_val, _gauss_pow(assignment[v], exp, p), p)
            term_val = _gauss_scale(c, mono_val, p)
            total    = _gauss_add(total, term_val, p)
        residues.append(total)
    return residues
