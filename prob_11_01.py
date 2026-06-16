"""
Problem 11.1 - Numerical Methods for Engineers (Chapra & Canale)
================================================================
Perform the same calculations as in:
  (a) Example 11.1 (LU Decomposition for tridiagonal system)
  (b) Example 11.3 (Thomas Algorithm)
for the tridiagonal system:

  [  0.8  -0.4   0  ] [x1]   [ 41]
  [ -0.4   0.8  -0.4] [x2] = [ 25]
  [  0    -0.4   0.8] [x3]   [105]
"""

import numpy as np
import sys

# Fix Windows encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


def thomas_algorithm(f, e, g, r):
    """
    Thomas Algorithm for tridiagonal [A]{x} = {r}.

    Parameters
    ----------
    f : array (n,)   — main diagonal
    e : array (n-1,) — lower sub-diagonal (e[i] is at row i+1, col i)
    g : array (n-1,) — upper super-diagonal (g[i] is at row i, col i+1)
    r : array (n,)   — right-hand side
    """
    n = len(r)
    f = np.array(f, dtype=float)
    e = np.array(e, dtype=float)
    g = np.array(g, dtype=float)
    r = np.array(r, dtype=float)

    # Forward sweep: eliminate lower sub-diagonal
    for k in range(1, n):
        factor = e[k-1] / f[k-1]
        f[k]   -= factor * g[k-1]
        r[k]   -= factor * r[k-1]

    # Back substitution
    x = np.zeros(n)
    x[-1] = r[-1] / f[-1]
    for k in range(n-2, -1, -1):
        x[k] = (r[k] - g[k] * x[k+1]) / f[k]

    return x


def lu_decomposition_tridiagonal(f, e, g):
    """
    LU Decomposition for tridiagonal system using Doolittle's method.
    Returns modified f (upper U diag), e (multipliers stored in L), g (upper diag).
    """
    n = len(f)
    f = np.array(f, dtype=float)
    e = np.array(e, dtype=float)
    g = np.array(g, dtype=float)

    for k in range(1, n):
        factor = e[k-1] / f[k-1]
        f[k] -= factor * g[k-1]
        e[k-1] = factor  # store multiplier as L entry

    return e, f, g


def forward_sub_tridiagonal(e, r):
    """Forward substitution: L d = r (L has unit diagonal, e as sub-diag)."""
    n = len(r)
    d = r.copy().astype(float)
    for k in range(1, n):
        d[k] -= e[k-1] * d[k-1]
    return d


def back_sub_tridiagonal(f, g, d):
    """Back substitution: U x = d."""
    n = len(d)
    x = d.copy().astype(float)
    x[-1] /= f[-1]
    for k in range(n-2, -1, -1):
        x[k] = (x[k] - g[k] * x[k+1]) / f[k]
    return x


def main():
    print("=" * 60)
    print("Problem 11.1 -- Tridiagonal System")
    print("=" * 60)

    # Define the tridiagonal system
    f = np.array([0.8,  0.8,  0.8])   # main diagonal
    e = np.array([-0.4, -0.4])        # lower sub-diagonal (length n-1)
    g = np.array([-0.4, -0.4])        # upper super-diagonal (length n-1)
    r = np.array([41.0, 25.0, 105.0]) # right-hand side

    A = np.array([
        [0.8, -0.4,  0.0],
        [-0.4, 0.8, -0.4],
        [0.0, -0.4,  0.8]
    ])

    print("\nSystem [A]{x} = {r}:")
    print("A =")
    print(A)
    print("r =", r)

    # ----------------------------------------------------------
    # Part (a): LU Decomposition (Example 11.1 style)
    # ----------------------------------------------------------
    print("\n" + "-" * 40)
    print("(a) LU Decomposition")
    print("-" * 40)

    e_lu, f_lu, g_lu = lu_decomposition_tridiagonal(f.copy(), e.copy(), g.copy())
    d = forward_sub_tridiagonal(e_lu, r)
    x_lu = back_sub_tridiagonal(f_lu, g_lu, d)

    print("Solution via LU Decomposition:")
    for i, xi in enumerate(x_lu, 1):
        print(f"  x{i} = {xi:.6f}")

    # ----------------------------------------------------------
    # Part (b): Thomas Algorithm (Example 11.3 style)
    # ----------------------------------------------------------
    print("\n" + "-" * 40)
    print("(b) Thomas Algorithm")
    print("-" * 40)

    x_thomas = thomas_algorithm(f.copy(), e.copy(), g.copy(), r.copy())
    print("Solution via Thomas Algorithm:")
    for i, xi in enumerate(x_thomas, 1):
        print(f"  x{i} = {xi:.6f}")

    # ----------------------------------------------------------
    # Verification with NumPy
    # ----------------------------------------------------------
    print("\n" + "-" * 40)
    print("Verification with numpy.linalg.solve")
    print("-" * 40)
    x_np = np.linalg.solve(A, r)
    for i, xi in enumerate(x_np, 1):
        print(f"  x{i} = {xi:.6f}")

    lu_ok = np.allclose(x_lu, x_np)
    th_ok = np.allclose(x_thomas, x_np)
    print("\nLU matches numpy:", "OK" if lu_ok else "MISMATCH")
    print("Thomas matches numpy:", "OK" if th_ok else "MISMATCH")


if __name__ == "__main__":
    main()
