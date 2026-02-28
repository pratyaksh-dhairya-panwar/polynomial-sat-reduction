"""
generate_instances.py
=====================
Generate random polynomial systems with INTEGER coefficients, then sweep
across many primes p — reducing each system mod p via PolyToSAT + Glucose3 —
to see which primes give SAT / UNSAT.

Reduction mod p:  variables live in Z[i]/(p) = {a + b·i | a,b ∈ {0,..,p-1}}.
Each variable is encoded as a PAIR of integers (a, b) mod p.  The SAT solver
searches for integer pairs that satisfy all equations modulo p.

Tests the prediction from algebraic geometry (Koiran's approach):
  • SAT over ℂ  →  SAT mod p  for "most" primes  (may fail for finitely many)
  • UNSAT over ℂ  →  UNSAT mod p  for ALL primes

The key: we plant COMPLEX (irrational) roots, not integer ones. For example,
x² - x + 1 = 0 has roots (1 ± i√3)/2 — complex but not in ℤ.
Whether this equation is solvable in F_p depends on quadratic residuosity,
but over Z[i]/(p) it is almost always solvable.

Edit the CONFIG section below, then run:
    python generate_instances.py
"""

import math
import random
import sys
from typing import Dict, List, Optional, Tuple

from main import (
    Equation,
    GaussInt,
    PolyToSAT,
    System,
    _fmt_gauss,
    _gauss_add,
    _gauss_mul,
    _gauss_pow,
    _gauss_scale,
    _is_prime,
    eval_system,
    verify_solution,
)


# ═════════════════════════════════════════════════════════════════════════════
# CONFIG — edit these values directly
# ═════════════════════════════════════════════════════════════════════════════

K             = 10           # number of polynomial systems to generate
N_VARS        = 8           # number of variables per system
N_EQS         = 8           # number of equations per system
MAX_DEGREE    = 2           # maximum total degree of any monomial
MAX_COEFF     = 1000           # maximum absolute coefficient value
PRIMES        = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]  # primes to sweep
SAT_OVER_C    = False        # True = SAT over ℂ (complex roots),
                            # False = UNSAT over ℂ, None = mixed
SEED          = None        # RNG seed (None = random)


# ─────────────────────────────────────────────────────────────────────────────
# Pretty-print helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_eq_raw(eq: Equation) -> str:
    """Human-readable rendering with original integer coefficients."""
    parts = []
    for coeff, mono in eq:
        c = int(coeff)
        if c == 0:
            continue
        sign = "+" if c > 0 else "-"
        ac = abs(c)
        mono_str = ""
        if mono:
            factors = []
            for v, e in mono.items():
                factors.append(f"{v}^{e}" if e > 1 else v)
            mono_str = "·".join(factors)
        if mono_str:
            if ac == 1:
                parts.append(f" {sign} {mono_str}")
            else:
                parts.append(f" {sign} {ac}·{mono_str}")
        else:
            parts.append(f" {sign} {ac}")
    s = "".join(parts).strip()
    if s.startswith("+ "):
        s = s[2:]
    return (s if s else "0") + " = 0"


def _fmt_solution(sol: Dict[str, GaussInt]) -> str:
    """Format solution as integer pairs (a, b) mod p."""
    entries = []
    for v, (a, b) in sorted(sol.items()):
        if b == 0:
            entries.append(f"{v}={a}")       # purely real
        else:
            entries.append(f"{v}=({a},{b})")  # pair of ints
    return "(" + ", ".join(entries) + ")"


def _fmt_complex(re: float, im: float) -> str:
    """Pretty print a complex number."""
    if im == 0:
        return f"{re:g}"
    if re == 0:
        return f"{im:g}i"
    sign = "+" if im > 0 else "-"
    return f"{re:g} {sign} {abs(im):g}i"


# ─────────────────────────────────────────────────────────────────────────────
# Instance generators
# ─────────────────────────────────────────────────────────────────────────────

def generate_sat_system(
    rng: random.Random,
    var_names: List[str],
    n_eqs: int,
    max_coeff: int,
) -> Tuple[System, List[dict]]:
    """
    Generate a system with integer coefficients that is SAT over ℂ,
    but whose solvability mod p depends on the prime.

    Strategy: for each equation, generate a QUADRATIC in one variable
    with NEGATIVE discriminant (disc = B² - 4·A·C < 0).

    The roots are complex:  (-B ± i·√|disc|) / (2A)
    These are NOT Gaussian integers with integer coordinates, so reducing
    mod p does NOT trivially produce a solution.

    Over Z[i]/(p), the equation A·x² + B·x + C = 0 is solvable iff
    (-disc)/(4A²) is a quadratic residue mod p (roughly).
    This creates prime-dependent SAT/UNSAT patterns.
    """
    equations: System = []
    root_info: List[dict] = []

    for eq_idx in range(n_eqs):
        v = var_names[eq_idx % len(var_names)]

        # Generate A·x² + B·x + C = 0 with disc = B² - 4AC < 0
        A = rng.choice([1, 1, 1, 2, 3])  # keep leading coeff small
        B = rng.randint(-max_coeff, max_coeff)

        # Choose C such that B² - 4AC < 0  →  C > B²/(4A)
        min_C = (B * B) // (4 * A) + 1
        C = rng.randint(min_C, min_C + max_coeff)

        disc = B * B - 4 * A * C  # guaranteed negative

        eq: Equation = [(A, {v: 2}), (B, {v: 1}), (C, {})]
        equations.append(eq)

        # Exact complex roots: (-B ± i·√(-disc)) / (2A)
        root_re = -B / (2 * A)
        root_im = math.sqrt(-disc) / (2 * A)

        root_info.append({
            "var": v,
            "A": A, "B": B, "C": C,
            "disc": disc,
            "root_plus": _fmt_complex(root_re, root_im),
            "root_minus": _fmt_complex(root_re, -root_im),
        })

    return equations, root_info


def generate_unsat_system(
    rng: random.Random,
    var_names: List[str],
    n_eqs: int,
    max_coeff: int,
) -> System:
    """
    Generate a system with integer coefficients that is UNSAT over ℂ.

    Strategy: embed a contradiction using two quadratics on the SAME variable
    whose constant terms force x₀ to satisfy both  A₁·x₀² + B₁·x₀ + C₁ = 0
    AND  A₁·x₀² + B₁·x₀ + C₂ = 0  with C₁ ≠ C₂.  Subtracting gives
    C₁ - C₂ = 0 which is impossible since C₁ ≠ C₂.

    All equations use large random coefficients (100+ range) so the
    contradiction is not visually obvious.
    """
    x0 = var_names[0]

    # Two quadratics on x0 that differ only in the constant term
    A = rng.choice([1, 1, 2, 3])
    B = rng.randint(-max_coeff, max_coeff)
    c1 = rng.randint(100, max_coeff)
    c2 = c1 + rng.randint(1, max(50, max_coeff // 10))  # c2 ≠ c1

    eq1: Equation = [(A, {x0: 2}), (B, {x0: 1}), (c1, {})]
    eq2: Equation = [(A, {x0: 2}), (B, {x0: 1}), (c2, {})]

    equations: System = [eq1, eq2]

    # Fill remaining slots with realistic-looking quadratics
    for eq_idx in range(max(0, n_eqs - 2)):
        v = var_names[(eq_idx + 1) % len(var_names)]
        eA = rng.choice([1, 1, 2, 3])
        eB = rng.randint(-max_coeff, max_coeff)
        min_C = (eB * eB) // (4 * eA) + 1
        eC = rng.randint(min_C, min_C + max_coeff)
        eq: Equation = [(eA, {v: 2}), (eB, {v: 1}), (eC, {})]
        equations.append(eq)

    return equations


# ─────────────────────────────────────────────────────────────────────────────
# Core: solve one system on one prime
# ─────────────────────────────────────────────────────────────────────────────

def solve_on_prime(
    p: int,
    var_names: List[str],
    equations: System,
) -> Tuple[bool, Optional[Dict[str, GaussInt]], Dict]:
    """
    Encode the system mod p as SAT, solve, return (is_sat, solution, stats).

    Variables live in Z[i]/(p).  Each variable is a pair (a, b) of integers
    mod p, representing a + b·i.  The SAT solver searches for integer pairs.
    """
    solver = PolyToSAT(p)
    for v in var_names:
        solver.add_variable(v)
    for eq in equations:
        solver.add_equation(eq)

    sol = solver.solve_with_pysat()
    stats = solver.get_cnf_stats()
    return (sol is not None), sol, stats


# ─────────────────────────────────────────────────────────────────────────────
# Quadratic residuosity check (for analysis)
# ─────────────────────────────────────────────────────────────────────────────

def is_qr(n: int, p: int) -> bool:
    """Check if n is a quadratic residue mod p (Euler's criterion)."""
    n = n % p
    if n == 0:
        return True
    return pow(n, (p - 1) // 2, p) == 1


# ─────────────────────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────────────────────

def run() -> None:
    seed = SEED if SEED is not None else random.randint(1, 99999)
    rng = random.Random(seed)
    var_names = [f"x{i}" for i in range(N_VARS)]
    primes = [p for p in PRIMES if _is_prime(p)]

    print("=" * 80)
    print("  Polynomial System → Prime Sweep Tester  (Koiran's Approach)")
    print(f"  k={K} systems, {N_VARS} vars, {N_EQS} eqs, degree≤{MAX_DEGREE}")
    print(f"  Primes: {primes}")
    print(f"  Seed: {seed}")
    print("=" * 80)

    for i in range(K):
        # Decide if this system should be SAT or UNSAT over ℂ
        if SAT_OVER_C is None:
            is_complex_sat = (i % 2 == 0)
        else:
            is_complex_sat = SAT_OVER_C

        print(f"\n{'━' * 80}")
        complex_label = "SAT over ℂ" if is_complex_sat else "UNSAT over ℂ"
        print(f"  System {i + 1}/{K}   [{complex_label}]")
        print(f"{'━' * 80}")

        # Generate the system
        root_info = None
        if is_complex_sat:
            equations, root_info = generate_sat_system(
                rng, var_names, N_EQS, MAX_COEFF,
            )
        else:
            equations = generate_unsat_system(rng, var_names, N_EQS, MAX_COEFF)

        # Print equations
        print("  Equations (integer coefficients):")
        for eq_idx, eq in enumerate(equations):
            print(f"    [{eq_idx + 1}]  {_fmt_eq_raw(eq)}")

        # Print complex roots info
        if root_info:
            print("  Complex roots:")
            for info in root_info:
                print(f"    {info['var']}:  {info['A']}·{info['var']}² "
                      f"+ ({info['B']})·{info['var']} + {info['C']} = 0")
                print(f"        disc = {info['disc']} < 0")
                print(f"        roots = {info['root_plus']},  {info['root_minus']}")

        # Sweep across primes
        print(f"\n  {'Prime':>5}  {'Result':>6}  {'Solution':>45}  {'Verified':>8}")
        print(f"  {'─' * 5}  {'─' * 6}  {'─' * 45}  {'─' * 8}")

        sat_primes = []
        unsat_primes = []

        for p in primes:
            is_sat, sol, stats = solve_on_prime(p, var_names, equations)

            if is_sat:
                sat_primes.append(p)
                sol_str = _fmt_solution(sol)
                residues = eval_system(equations, sol, p)
                verified = all(r == (0, 0) for r in residues)
                ver_str = "✓" if verified else "✗ BAD"
            else:
                unsat_primes.append(p)
                sol_str = "—"
                ver_str = "—"

            result_str = "SAT" if is_sat else "UNSAT"
            print(f"  {p:>5}  {result_str:>6}  {sol_str:>45}  {ver_str:>8}")

        # Per-system summary
        print(f"\n  SAT   primes: {sat_primes}")
        print(f"  UNSAT primes: {unsat_primes}")

        if is_complex_sat:
            print(f"  Prediction: SAT over ℂ → expect SAT for most primes")
            if unsat_primes:
                print(f"  Note: UNSAT on {unsat_primes} — 'bad' primes for this system")
        else:
            print(f"  Prediction: UNSAT over ℂ → expect UNSAT for most primes")
            if sat_primes:
                print(f"  Note: SAT on {sat_primes} — primes dividing the "
                      f"Nullstellensatz certificate")

    print(f"\n{'=' * 80}")
    print("  DONE")
    print("=" * 80)


if __name__ == "__main__":
    run()
