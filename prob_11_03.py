"""
Problem 11.3 - Numerical Methods for Engineers (Chapra & Canale)
================================================================
The following tridiagonal system must be solved as part of a larger
algorithm (Crank-Nicolson) for solving partial differential equations:

  [ 2.01475  -0.020875   0         0         0       ] [T1]   [4.175 ]
  [-0.020875  2.01475  -0.020875   0         0       ] [T2] = [0     ]
  [ 0        -0.020875  2.01475  -0.020875   0       ] [T3]   [0     ]
  [ 0         0        -0.020875  2.01475  -0.020875 ] [T4]   [0     ]
  [ 0         0         0        -0.020875  2.01475  ] [T5]   [2.0875]

Use the Thomas algorithm to obtain a solution.
"""

import numpy as np


def thomas_algorithm(f, e, g, r):
    """
    Thomas Algorithm for tridiagonal system [A]{x} = {r}.
    
    Parameters
    ----------
    f : array-like, shape (n,)   — main diagonal
    e : array-like, shape (n-1,) — lower sub-diagonal (e[i] is row i+1, col i)
    g : array-like, shape (n-1,) — upper super-diagonal (g[i] is row i, col i+1)
    r : array-like, shape (n,)   — right-hand side
    
    Returns
    -------
    x : array, shape (n,)
    """
    n = len(f)
    f = np.array(f, dtype=float)
    e = np.array(e, dtype=float)
    g = np.array(g, dtype=float)
    r = np.array(r, dtype=float)

    # Forward sweep
    for k in range(1, n):
        factor = e[k-1] / f[k-1]
        f[k]   -= factor * g[k-1]
        r[k]   -= factor * r[k-1]

    # Back substitution
    x = np.zeros(n)
    x[-1] = r[-1] / f[-1]
    for k in range(n - 2, -1, -1):
        x[k] = (r[k] - g[k] * x[k+1]) / f[k]

    return x


def main():
    print("=" * 60)
    print("Problem 11.3 — Crank-Nicolson Tridiagonal System")
    print("          (Thomas Algorithm)")
    print("=" * 60)

    # Define tridiagonal components
    n = 5
    f = np.full(n,  2.01475)      # main diagonal
    e = np.full(n-1, -0.020875)   # lower sub-diagonal
    g = np.full(n-1, -0.020875)   # upper super-diagonal
    r = np.array([4.175, 0.0, 0.0, 0.0, 2.0875])  # RHS

    # Build full matrix for display and verification
    A = np.diag(f) + np.diag(e, -1) + np.diag(g, 1)

    print("\nSystem [A]{T} = {r}:")
    print("A =")
    print(np.round(A, 6))
    print("r =", r)

    # Solve with Thomas algorithm
    x = thomas_algorithm(f, e, g, r)

    print("\nSolution via Thomas Algorithm:")
    for i, xi in enumerate(x, 1):
        print(f"  T{i} = {xi:.6f}")

    # Verify with NumPy
    x_np = np.linalg.solve(A, r)
    print("\nVerification with numpy.linalg.solve:")
    for i, xi in enumerate(x_np, 1):
        print(f"  T{i} = {xi:.6f}")

    print("\n✓ Results match!" if np.allclose(x, x_np) else "✗ Discrepancy!")


if __name__ == "__main__":
    main()
