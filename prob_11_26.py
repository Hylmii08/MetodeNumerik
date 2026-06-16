"""
Problem 11.26 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Develop a user-friendly program in either a high-level or macro
language for the Gauss-Seidel method based on Fig. 11.6. Test
your program by duplicating the results of Example 11.3.

Example 11.3: Gauss-Seidel applied to the system:
  0.8 x1 - 0.4 x2             = 41
 -0.4 x1 + 0.8 x2 - 0.4 x3   = 25
          -0.4 x2 + 0.8 x3    = 105
"""

import numpy as np


def gauss_seidel(A, b, x0=None, es=1.0, lam=1.0, max_iter=100, verbose=True):
    """
    Gauss-Seidel Iterative Method with Relaxation.

    Parameters
    ----------
    A        : coefficient matrix (n × n)
    b        : right-hand side vector (n,)
    x0       : initial guess (default: zeros)
    es       : stopping criterion in percent (e.g., 1.0 for 1%)
    lam      : relaxation parameter (λ):
               lam < 1  = under-relaxation
               lam = 1  = no relaxation (standard Gauss-Seidel)
               lam > 1  = over-relaxation (SOR)
    max_iter : maximum number of iterations
    verbose  : if True, print iteration details

    Returns
    -------
    x        : solution vector
    n_iter   : number of iterations performed
    ea_hist  : history of max approximate errors per iteration
    """
    n = len(b)
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    ea_hist = []

    if verbose:
        print(f"\n  {'Iter':>5} | {'x values':^45} | {'Max εa (%)':>10}")
        print("  " + "-" * 65)

    for it in range(1, max_iter + 1):
        x_old = x.copy()

        for i in range(n):
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_new_i = (b[i] - sigma) / A[i, i]
            x[i] = lam * x_new_i + (1.0 - lam) * x_old[i]

        # Approximate percent relative errors
        errors = [abs((x[i] - x_old[i]) / x[i]) * 100
                  for i in range(n) if abs(x[i]) > 1e-12]
        ea = max(errors) if errors else 0.0
        ea_hist.append(ea)

        if verbose:
            x_str = ", ".join(f"{xi:10.5f}" for xi in x)
            print(f"  {it:5d} | {x_str} | {ea:10.4f}%")

        if ea < es:
            if verbose:
                print(f"\n  ✓ Converged in {it} iterations (εa = {ea:.4f}% < εs = {es}%)")
            return x, it, ea_hist

    if verbose:
        print(f"\n  ✗ Maximum iterations ({max_iter}) reached without convergence.")
    return x, max_iter, ea_hist


def main():
    print("=" * 65)
    print("Problem 11.26 — User-Friendly Gauss-Seidel Program")
    print("=" * 65)

    print("""
  GAUSS-SEIDEL ITERATIVE METHOD
  ===============================
  Iteratively solves [A]{x} = {b} using:
    x_i^(k+1) = (b_i - Σ_{j≠i} a_ij * x_j) / a_ii
  with optional relaxation:
    x_i^(k+1) = λ * x_gs + (1-λ) * x_i^(k)

  Converges when max(|x_new - x_old| / |x_new|)*100 < εs
    """)

    # TEST CASE: Example 11.3 (same as Prob 11.1 system)
    print("TEST CASE — Example 11.3 (Prob 11.1 system):")
    print("  0.8 x1 - 0.4 x2            = 41")
    print(" -0.4 x1 + 0.8 x2 - 0.4 x3  = 25")
    print("          -0.4 x2 + 0.8 x3   = 105")

    A = np.array([
        [ 0.8, -0.4,  0.0],
        [-0.4,  0.8, -0.4],
        [ 0.0, -0.4,  0.8]
    ])
    b = np.array([41.0, 25.0, 105.0])

    x_exact = np.linalg.solve(A, b)
    print(f"\n  Exact solution: {np.round(x_exact, 4)}")

    print("\n--- Standard Gauss-Seidel (λ=1.0, εs=1%) ---")
    x1, n1, _ = gauss_seidel(A, b, es=1.0, lam=1.0)
    print(f"\n  Final solution: {np.round(x1, 4)}")

    print("\n--- Gauss-Seidel with Over-Relaxation (λ=1.2, εs=1%) ---")
    x2, n2, _ = gauss_seidel(A, b, es=1.0, lam=1.2)
    print(f"\n  Final solution: {np.round(x2, 4)}")

    print(f"\n  Standard: {n1} iterations")
    print(f"  With λ=1.2: {n2} iterations")

    # Demonstrate with a larger system (Prob 11.9)
    print("\n" + "="*50)
    print("SECOND TEST — Problem 11.9 (reactor concentrations):")
    A2 = np.array([
        [ 15, -3,  -1],
        [ -3, 18,  -6],
        [ -4, 10,  12]
    ], dtype=float)
    b2 = np.array([3800.0, 1200.0, 2350.0])

    x3, n3, _ = gauss_seidel(A2, b2, es=5.0, lam=1.0)
    print(f"\n  Solution: c1={x3[0]:.2f}, c2={x3[1]:.2f}, c3={x3[2]:.2f}")
    print(f"  Converged in {n3} iterations")

    x_ref = np.linalg.solve(A2, b2)
    print(f"  Exact:    c1={x_ref[0]:.2f}, c2={x_ref[1]:.2f}, c3={x_ref[2]:.2f}")


if __name__ == "__main__":
    main()
