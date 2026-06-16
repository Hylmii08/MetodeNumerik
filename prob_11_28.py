"""
Problem 11.28 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
A pentadiagonal system with a bandwidth of five can be expressed
generally as:

  b_i*x_{i-2} + c_i*x_{i-1} + d_i*x_i + e_i*x_{i+1} + f_i*x_{i+2} = r_i

Develop a program to solve this system without pivoting in a similar
fashion to the algorithm used for tridiagonal matrices.

Test it for the following case:

  [  8  -2  -1   0   0 ] [x1]   [ 2]
  [ -2   9  -4  -1   0 ] [x2] = [-2]
  [ -1  -3  10  -4  -1 ] [x3]   [ 5]
  [  0  -1  -4   9  -2 ] [x4]   [-2]
  [  0   0  -1  -2   8 ] [x5]   [ 2]
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')   # non-interactive backend (no popup)


def pentadiagonal_solver(b_diag, c_diag, d_diag, e_diag, f_diag, r):
    """
    Solve a pentadiagonal system [A]{x} = {r} without pivoting.

    Diagonal indexing (0-based):
      b_diag : shape (n-2,)  — lower-2 sub-diagonal; b_diag[i] at row i+2, col i
      c_diag : shape (n-1,)  — lower-1 sub-diagonal; c_diag[i] at row i+1, col i
      d_diag : shape (n,)    — main diagonal
      e_diag : shape (n-1,)  — upper-1 super-diagonal; e_diag[i] at row i, col i+1
      f_diag : shape (n-2,)  — upper-2 super-diagonal; f_diag[i] at row i, col i+2

    Forward elimination strategy (analogous to Thomas algorithm):
      For each row k:
        1. First eliminate b[k] (column k-2) using already-reduced row k-2
           -- this may modify c[k] as fill-in
        2. Then eliminate c[k] (column k-1) using already-reduced row k-1
    """
    n = len(r)

    # Pad all diagonals to length n for uniform indexing
    # b[k] = element at (k, k-2),  valid for k >= 2
    # c[k] = element at (k, k-1),  valid for k >= 1
    # d[k] = element at (k, k)
    # e[k] = element at (k, k+1),  valid for k <= n-2
    # f[k] = element at (k, k+2),  valid for k <= n-3
    b = np.zeros(n);  b[2:] = np.array(b_diag, dtype=float)
    c = np.zeros(n);  c[1:] = np.array(c_diag, dtype=float)
    d = np.array(d_diag, dtype=float)
    e = np.zeros(n);  e[:n-1] = np.array(e_diag, dtype=float)
    f = np.zeros(n);  f[:n-2] = np.array(f_diag, dtype=float)
    r = np.array(r, dtype=float)

    # ---- FORWARD ELIMINATION ----
    # k = 1: only one sub-diagonal to eliminate (c[1])
    if n > 1:
        if abs(d[0]) < 1e-14:
            raise ZeroDivisionError("Zero pivot at row 0")
        mu = c[1] / d[0]
        d[1] -= mu * e[0]
        e[1] -= mu * f[0]
        r[1] -= mu * r[0]
        c[1]  = 0.0

    # k = 2..n-1: eliminate b[k] then c[k]
    for k in range(2, n):
        # Step 1: eliminate b[k] (column k-2) using row k-2
        if abs(d[k-2]) < 1e-14:
            raise ZeroDivisionError(f"Zero pivot at row {k-2}")
        if b[k] != 0.0:
            mu2   = b[k] / d[k-2]
            c[k] -= mu2 * e[k-2]   # fill-in at column k-1
            d[k] -= mu2 * f[k-2]   # fill-in at column k
            r[k] -= mu2 * r[k-2]
            b[k]  = 0.0

        # Step 2: eliminate c[k] (column k-1) using row k-1
        if abs(d[k-1]) < 1e-14:
            raise ZeroDivisionError(f"Zero pivot at row {k-1}")
        if c[k] != 0.0:
            mu1   = c[k] / d[k-1]
            d[k] -= mu1 * e[k-1]
            e[k] -= mu1 * f[k-1]   # update super-diagonal (may be zero at edge)
            r[k] -= mu1 * r[k-1]
            c[k]  = 0.0

    # ---- BACK SUBSTITUTION ----
    x = np.zeros(n)
    x[n-1] = r[n-1] / d[n-1]
    if n > 1:
        x[n-2] = (r[n-2] - e[n-2] * x[n-1]) / d[n-2]
    for k in range(n-3, -1, -1):
        x[k] = (r[k] - e[k]*x[k+1] - f[k]*x[k+2]) / d[k]

    return x


def build_full_matrix(b_diag, c_diag, d_diag, e_diag, f_diag):
    """Build full matrix from band diagonals for verification."""
    n = len(d_diag)
    A = np.diag(d_diag)
    if len(c_diag): A += np.diag(c_diag, -1)
    if len(b_diag): A += np.diag(b_diag, -2)
    if len(e_diag): A += np.diag(e_diag,  1)
    if len(f_diag): A += np.diag(f_diag,  2)
    return A


def main():
    print("=" * 60)
    print("Problem 11.28 -- Pentadiagonal System Solver")
    print("=" * 60)

    print("""
  PENTADIAGONAL SYSTEM (bandwidth = 5)
  =====================================
  [  8  -2  -1   0   0 ] [x1]   [ 2]
  [ -2   9  -4  -1   0 ] [x2] = [-2]
  [ -1  -3  10  -4  -1 ] [x3]   [ 5]
  [  0  -1  -4   9  -2 ] [x4]   [-2]
  [  0   0  -1  -2   8 ] [x5]   [ 2]
    """)

    # Diagonals (0-indexed)
    d = [8, 9, 10, 9, 8]          # main diagonal
    c = [-2, -3, -4, -2]          # lower-1 sub-diagonal (c_diag[i] at row i+1, col i)
    b = [-1, -1, -1]              # lower-2 sub-diagonal (b_diag[i] at row i+2, col i)
    e = [-2, -4, -4, -2]          # upper-1 super-diagonal
    f = [-1, -1, -1]              # upper-2 super-diagonal
    r = [2.0, -2.0, 5.0, -2.0, 2.0]

    # Build full matrix
    A = build_full_matrix(b, c, d, e, f)
    print("Full matrix [A]:")
    print(A)
    print(f"\nRHS {{r}} = {r}")

    # Solve with pentadiagonal solver
    print("\n--- Pentadiagonal Solver (without pivoting) ---")
    x = pentadiagonal_solver(b, c, d, e, f, r)
    print("\nSolution {x}:")
    for i, xi in enumerate(x, 1):
        print(f"  x{i} = {xi:.6f}")

    # Verify with numpy
    x_np = np.linalg.solve(A, np.array(r))
    print("\nVerification (numpy.linalg.solve):")
    for i, xi in enumerate(x_np, 1):
        print(f"  x{i} = {xi:.6f}")

    match = np.allclose(x, x_np, atol=1e-8)
    print("\nResults match numpy:", "YES" if match else "NO")

    # Residual
    residual = A @ x - np.array(r)
    print(f"Max residual ||Ax-b||_inf: {np.max(np.abs(residual)):.2e}")

    # ----------------------------------------------------------------
    # Demonstrate on a larger pentadiagonal system
    # ----------------------------------------------------------------
    print("\n--- 10x10 Pentadiagonal System ---")
    n_large = 10
    d_l = np.full(n_large, 10.0)
    c_l = np.full(n_large - 1, -3.0)
    b_l = np.full(n_large - 2, -1.0)
    e_l = np.full(n_large - 1, -3.0)
    f_l = np.full(n_large - 2, -1.0)
    A_l = build_full_matrix(b_l, c_l, d_l, e_l, f_l)
    r_l = np.sum(A_l, axis=1)   # RHS so that x = [1,1,...,1]

    x_l = pentadiagonal_solver(b_l, c_l, d_l, e_l, f_l, r_l)
    x_l_np = np.linalg.solve(A_l, r_l)
    max_err = np.max(np.abs(x_l - x_l_np))
    print(f"Expected all 1's. Max error vs numpy: {max_err:.2e}")
    print(f"Results match:", "YES" if max_err < 1e-8 else "NO")

    # ----------------------------------------------------------------
    # Sparsity pattern plot
    # ----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Problem 11.28 -- Pentadiagonal System (bandwidth=5)", fontsize=13)

    axes[0].spy(A, markersize=20, color='royalblue')
    axes[0].set_title("5x5 Sparsity Pattern")
    axes[0].set_xlabel("Column")
    axes[0].set_ylabel("Row")

    axes[1].spy(A_l, markersize=10, color='tomato')
    axes[1].set_title("10x10 Sparsity Pattern")
    axes[1].set_xlabel("Column")
    axes[1].set_ylabel("Row")

    plt.tight_layout()
    plt.savefig("prob_11_28_pentadiagonal.png", dpi=120)
    print("\nPlot saved as prob_11_28_pentadiagonal.png")


if __name__ == "__main__":
    main()
