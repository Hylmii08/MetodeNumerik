"""
Problem 11.25 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Develop a user-friendly program in either a high-level or macro
language for Cholesky decomposition based on Fig. 11.3. Test your
program by duplicating the results of Example 11.2.

Example 11.2 uses the symmetric positive-definite system:
  [  6   15   55 ] [a1]   [152.6 ]
  [ 15   55  225 ] [a2] = [585.6 ]
  [ 55  225  979 ] [a3]   [2488.8]
"""

import numpy as np


def cholesky_decomp(A, verbose=True):
    """
    Cholesky Decomposition: A = L * L^T
    
    Parameters
    ----------
    A       : symmetric positive-definite matrix (n x n)
    verbose : if True, print step-by-step calculations

    Returns
    -------
    L : lower triangular Cholesky factor
    """
    n = A.shape[0]
    L = np.zeros((n, n))

    if verbose:
        print("\n  Computing L = cholesky(A) step by step:")

    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i, k] * L[j, k] for k in range(j))

            if i == j:
                val = A[i, i] - s
                if val <= 0:
                    raise ValueError(
                        f"Matrix not positive definite at [{i+1},{j+1}]: val={val:.6e}"
                    )
                L[i, j] = np.sqrt(val)
                if verbose:
                    print(f"    L[{i+1},{j+1}] = sqrt(A[{i+1},{j+1}] - Σ) "
                          f"= sqrt({A[i,j]:.4f} - {s:.4f}) = {L[i,j]:.6f}")
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]
                if verbose:
                    print(f"    L[{i+1},{j+1}] = (A[{i+1},{j+1}] - Σ) / L[{j+1},{j+1}] "
                          f"= ({A[i,j]:.4f} - {s:.4f}) / {L[j,j]:.6f} = {L[i,j]:.6f}")

    return L


def cholesky_solve(L, b, verbose=True):
    """
    Solve A*x = b using Cholesky factor L.
    Step 1: Solve L*y = b  (forward substitution)
    Step 2: Solve L^T*x = y (back substitution)
    """
    n = len(b)

    # Forward substitution: L y = b
    y = np.zeros(n)
    if verbose:
        print("\n  Forward Substitution (Ly = b):")
    for i in range(n):
        s = sum(L[i, j] * y[j] for j in range(i))
        y[i] = (b[i] - s) / L[i, i]
        if verbose:
            print(f"    y[{i+1}] = (b[{i+1}] - Σ) / L[{i+1},{i+1}] "
                  f"= ({b[i]:.4f} - {s:.4f}) / {L[i,i]:.4f} = {y[i]:.6f}")

    # Back substitution: L^T x = y
    x = np.zeros(n)
    LT = L.T
    if verbose:
        print("\n  Back Substitution (L^T x = y):")
    for i in range(n - 1, -1, -1):
        s = sum(LT[i, j] * x[j] for j in range(i + 1, n))
        x[i] = (y[i] - s) / LT[i, i]
        if verbose:
            print(f"    x[{i+1}] = (y[{i+1}] - Σ) / L^T[{i+1},{i+1}] "
                  f"= ({y[i]:.4f} - {s:.4f}) / {LT[i,i]:.4f} = {x[i]:.6f}")

    return y, x


def main():
    print("=" * 65)
    print("Problem 11.25 — User-Friendly Cholesky Decomposition Program")
    print("=" * 65)

    print("""
  CHOLESKY DECOMPOSITION FOR SYMMETRIC POSITIVE-DEFINITE MATRICES
  =================================================================
  Decomposes: [A] = [L][L]^T
  Solves:     [A]{x} = {b}  via  [L]{y} = {b}, then [L]^T{x} = {y}
    """)

    # Test case: Example 11.2
    print("TEST CASE — Example 11.2:")
    print("  [  6   15   55 ] [a1]   [152.6 ]")
    print("  [ 15   55  225 ] [a2] = [585.6 ]")
    print("  [ 55  225  979 ] [a3]   [2488.8]")

    A = np.array([
        [  6,  15,   55],
        [ 15,  55,  225],
        [ 55, 225,  979]
    ], dtype=float)

    b = np.array([152.6, 585.6, 2488.8])

    # Check symmetry and positive-definiteness
    is_sym = np.allclose(A, A.T)
    eigs = np.linalg.eigvalsh(A)
    is_pd = all(e > 0 for e in eigs)
    print(f"\n  Symmetric: {'Yes' if is_sym else 'No'}")
    print(f"  Positive-definite (all eigenvalues > 0): {'Yes' if is_pd else 'No'}")
    print(f"  Eigenvalues: {np.round(eigs, 4)}")

    # Cholesky decomposition
    L = cholesky_decomp(A, verbose=True)

    print("\n  [L] =")
    print(np.round(L, 6))

    print("\n  Verification [L][L]^T:")
    print(np.round(L @ L.T, 4))

    # Solve the system
    y, x = cholesky_solve(L, b, verbose=True)

    print("\n  SOLUTION {x}:")
    labels = ['a1', 'a2', 'a3']
    for lbl, xi in zip(labels, x):
        print(f"    {lbl} = {xi:.6f}")

    # Verification with numpy
    x_np = np.linalg.solve(A, b)
    print("\n  Verification (numpy.linalg.solve):")
    for lbl, xi in zip(labels, x_np):
        print(f"    {lbl} = {xi:.6f}")

    print("\n  ✓ Match!" if np.allclose(x, x_np) else "  ✗ Mismatch!")


if __name__ == "__main__":
    main()
