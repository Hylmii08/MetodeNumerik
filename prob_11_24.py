"""
Problem 11.24 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Develop a user-friendly program in either a high-level or macro
language for the Thomas algorithm (Fig. 11.2). Test your program
by duplicating the results of Example 11.1.

Example 11.1 uses the tridiagonal system from Prob. 11.1:
  0.8 x1 - 0.4 x2             = 41
 -0.4 x1 + 0.8 x2 - 0.4 x3   = 25
         -0.4 x2 + 0.8 x3     = 105
"""

import numpy as np


def thomas_algorithm(f, e, g, r):
    """
    Thomas Algorithm — General tridiagonal solver.

    Solves the tridiagonal system [A]{x} = {r} where:
      f[i]   = main diagonal elements (length n)
      e[i]   = lower sub-diagonal elements (length n-1)
      g[i]   = upper super-diagonal elements (length n-1)
      r[i]   = right-hand side vector (length n)

    The matrix has the form:
      [f0  g0  0   0  ... ]
      [e0  f1  g1  0  ... ]
      [0   e1  f2  g2 ... ]
      [...]

    Parameters
    ----------
    f : array-like (n,)   — main diagonal
    e : array-like (n-1,) — lower sub-diagonal
    g : array-like (n-1,) — upper super-diagonal
    r : array-like (n,)   — right-hand side

    Returns
    -------
    x : ndarray (n,) — solution vector
    """
    n = len(r)
    f = np.array(f, dtype=float)
    e = np.array(e, dtype=float)
    g = np.array(g, dtype=float)
    r = np.array(r, dtype=float)

    if len(f) != n:
        raise ValueError(f"f must have length n={n}, got {len(f)}")
    if len(e) != n-1:
        raise ValueError(f"e must have length n-1={n-1}, got {len(e)}")
    if len(g) != n-1:
        raise ValueError(f"g must have length n-1={n-1}, got {len(g)}")

    # ---- FORWARD SWEEP ----
    print("\n  Forward Sweep:")
    for k in range(1, n):
        if abs(f[k-1]) < 1e-14:
            raise ZeroDivisionError(f"Zero pivot at position {k-1}")
        factor = e[k-1] / f[k-1]
        f[k]   -= factor * g[k-1]
        r[k]   -= factor * r[k-1]
        print(f"    k={k}: factor={factor:.4f}, f[{k}]={f[k]:.4f}, r[{k}]={r[k]:.4f}")

    # ---- BACK SUBSTITUTION ----
    print("\n  Back Substitution:")
    x = np.zeros(n)
    x[-1] = r[-1] / f[-1]
    print(f"    x[{n-1}] = r[{n-1}]/f[{n-1}] = {r[-1]:.4f}/{f[-1]:.4f} = {x[-1]:.6f}")

    for k in range(n-2, -1, -1):
        x[k] = (r[k] - g[k] * x[k+1]) / f[k]
        print(f"    x[{k}] = (r[{k}] - g[{k}]*x[{k+1}]) / f[{k}] "
              f"= ({r[k]:.4f} - {g[k]:.4f}*{x[k+1]:.4f}) / {f[k]:.4f} = {x[k]:.6f}")

    return x


def main():
    print("=" * 65)
    print("Problem 11.24 — User-Friendly Thomas Algorithm Program")
    print("=" * 65)

    print("""
  THOMAS ALGORITHM FOR TRIDIAGONAL SYSTEMS
  ==========================================
  Solves: [A]{x} = {r}  where [A] is tridiagonal:
  [f0  g0                ]
  [e0  f1  g1            ]
  [    e1  f2  g2        ]
  [           ...        ]
  [        e_{n-2} f_{n-1}]
    """)

    # Test case: Example 11.1
    print("TEST CASE — Example 11.1:")
    print("  0.8 x1 - 0.4 x2             = 41")
    print(" -0.4 x1 + 0.8 x2 - 0.4 x3   = 25")
    print("          -0.4 x2 + 0.8 x3    = 105")
    print()

    f = [0.8,  0.8,  0.8]    # main diagonal
    e = [-0.4, -0.4]         # lower sub-diagonal
    g = [-0.4, -0.4]         # upper super-diagonal
    r = [41.0, 25.0, 105.0]  # RHS

    print(f"  f (main diag):  {f}")
    print(f"  e (lower diag): {e}")
    print(f"  g (upper diag): {g}")
    print(f"  r (RHS):        {r}")

    x = thomas_algorithm(f, e, g, r)

    print("\n  SOLUTION:")
    for i, xi in enumerate(x, 1):
        print(f"    x{i} = {xi:.6f}")

    # Verification
    A = np.array([
        [ 0.8, -0.4,  0.0],
        [-0.4,  0.8, -0.4],
        [ 0.0, -0.4,  0.8]
    ])
    b = np.array([41.0, 25.0, 105.0])
    x_exact = np.linalg.solve(A, b)

    print("\n  Verification (numpy):")
    for i, xi in enumerate(x_exact, 1):
        print(f"    x{i} = {xi:.6f}")

    print("\n  ✓ Results match!" if np.allclose(x, x_exact)
          else "  ✗ Discrepancy!")

    # Demonstrate with second test case (Prob 11.3)
    print("\n" + "="*50)
    print("SECOND TEST — Problem 11.3 (5×5 system):")
    n5 = 5
    f5 = [2.01475] * n5
    e5 = [-0.020875] * (n5-1)
    g5 = [-0.020875] * (n5-1)
    r5 = [4.175, 0.0, 0.0, 0.0, 2.0875]

    x5 = thomas_algorithm(f5, e5, g5, r5)
    print("\n  Solution:")
    for i, xi in enumerate(x5, 1):
        print(f"    T{i} = {xi:.6f}")


if __name__ == "__main__":
    main()
