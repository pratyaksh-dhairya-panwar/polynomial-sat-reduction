"""
plot_sat_percentage.py
======================
For n = 1..10  (n = number of variables = number of equations),
generate K random SAT-over-ℂ and K UNSAT-over-ℂ systems each,
sweep across primes, and plot the AVERAGE percentage of primes that give SAT.

Run:
    python plot_sat_percentage.py
"""

import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt

from main import (
    Equation, GaussInt, PolyToSAT, System,
    _is_prime, eval_system,
)

# ═════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════════════

K             = 10                  # iterations per n
N_RANGE       = range(1, 11)       # n = 1 to 10
MAX_DEGREE    = 2
MAX_COEFF     = 1000
PRIMES        = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
SEED          = 42


# ═════════════════════════════════════════════════════════════════════════════
# Generators (same logic as generate_instances.py)
# ═════════════════════════════════════════════════════════════════════════════

def generate_sat_system(rng, var_names, n_eqs, max_coeff):
    """Quadratics with negative discriminant → SAT over ℂ."""
    equations = []
    for eq_idx in range(n_eqs):
        v = var_names[eq_idx % len(var_names)]
        A = rng.choice([1, 1, 2, 3])
        B = rng.randint(-max_coeff, max_coeff)
        min_C = (B * B) // (4 * A) + 1
        C = rng.randint(min_C, min_C + max_coeff)
        equations.append([(A, {v: 2}), (B, {v: 1}), (C, {})])
    return equations


def generate_unsat_system(rng, var_names, n_eqs, max_coeff):
    """Two quadratics on same variable with different constants → UNSAT over ℂ."""
    x0 = var_names[0]
    A = rng.choice([1, 1, 2, 3])
    B = rng.randint(-max_coeff, max_coeff)
    c1 = rng.randint(100, max_coeff)
    c2 = c1 + rng.randint(1, max(50, max_coeff // 10))

    equations = [
        [(A, {x0: 2}), (B, {x0: 1}), (c1, {})],
        [(A, {x0: 2}), (B, {x0: 1}), (c2, {})],
    ]
    for eq_idx in range(max(0, n_eqs - 2)):
        v = var_names[(eq_idx + 1) % len(var_names)]
        eA = rng.choice([1, 1, 2, 3])
        eB = rng.randint(-max_coeff, max_coeff)
        min_C = (eB * eB) // (4 * eA) + 1
        eC = rng.randint(min_C, min_C + max_coeff)
        equations.append([(eA, {v: 2}), (eB, {v: 1}), (eC, {})])
    return equations


def solve_on_prime(p, var_names, equations):
    """Solve system over Z[i]/(p), return True if SAT."""
    solver = PolyToSAT(p)
    for v in var_names:
        solver.add_variable(v)
    for eq in equations:
        solver.add_equation(eq)
    sol = solver.solve_with_pysat()
    return sol is not None


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    rng = random.Random(SEED)
    primes = [p for p in PRIMES if _is_prime(p)]
    n_primes = len(primes)

    ns = list(N_RANGE)
    sat_pcts = []    # avg SAT% for SAT-over-ℂ systems
    unsat_pcts = []  # avg SAT% for UNSAT-over-ℂ systems

    print(f"Sweeping n = {ns[0]}..{ns[-1]}, K = {K} iterations each")
    print(f"Primes: {primes}")
    print(f"{'n':>3}  {'SAT-over-ℂ SAT%':>18}  {'UNSAT-over-ℂ SAT%':>20}  {'time':>8}")
    print(f"{'─'*3}  {'─'*18}  {'─'*20}  {'─'*8}")

    for n in ns:
        var_names = [f"x{i}" for i in range(n)]
        t0 = time.time()

        sat_pct_sum = 0.0
        unsat_pct_sum = 0.0

        for k in range(K):
            # SAT-over-ℂ system
            sat_eqs = generate_sat_system(rng, var_names, n, MAX_COEFF)
            sat_count = sum(1 for p in primes
                           if solve_on_prime(p, var_names, sat_eqs))
            sat_pct_sum += 100.0 * sat_count / n_primes

            # UNSAT-over-ℂ system
            unsat_eqs = generate_unsat_system(rng, var_names, n, MAX_COEFF)
            unsat_count = sum(1 for p in primes
                             if solve_on_prime(p, var_names, unsat_eqs))
            unsat_pct_sum += 100.0 * unsat_count / n_primes

        sat_avg = sat_pct_sum / K
        unsat_avg = unsat_pct_sum / K
        elapsed = time.time() - t0

        sat_pcts.append(sat_avg)
        unsat_pcts.append(unsat_avg)

        print(f"{n:>3}  {sat_avg:>17.1f}%  {unsat_avg:>19.1f}%  {elapsed:>7.1f}s")

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(ns, sat_pcts, 'o-', color='#2ecc71', linewidth=2, markersize=8,
            label='SAT over ℂ (should be high)')
    ax.plot(ns, unsat_pcts, 's-', color='#e74c3c', linewidth=2, markersize=8,
            label='UNSAT over ℂ (should be low)')
    ax.set_xlabel('n  (number of variables)', fontsize=13)
    ax.set_ylabel('% of primes giving SAT', fontsize=13)
    ax.set_title(f'SAT Percentage vs System Size  (K={K}, primes ≤ 31)',
                 fontsize=15)
    ax.set_xticks(ns)
    ax.set_ylim(-5, 105)
    ax.axhline(y=50, color='gray', linestyle='--', alpha=0.4, label='50% line')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = "sat_percentage_vs_n.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
