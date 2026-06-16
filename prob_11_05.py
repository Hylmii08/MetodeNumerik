"""
Problem 11.5 - Numerical Methods for Engineers (Chapra & Canale)
================================================================
Perform the same calculations as in Example 11.2, but for the
symmetric system:

  [  6   15   55 ] [a1]   [152.6 ]
  [ 15   55  225 ] [a2] = [585.6 ]
  [ 55  225  979 ] [a3]   [2488.8]

In addition to solving for the Cholesky decomposition, employ it
to solve the above system.
"""

import numpy as np
from scipy.linalg import cholesky, cho_solve, cho_factor


def cholesky_decomp(A):
    """Manual Cholesky decomposition: A = L * L^T."""
    n = A.shape[0]
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i, k] * L[j, k] for k in range(j))
            if i == j:
                L[i, j] = np.sqrt(A[i, i] - s)
            else:
                L[i, j] = (A[i, j] - s) / L[j, j]
    return L


def forward_substitution(L, b):
    """Solve Ly = b."""
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]
    return y


def back_substitution(U, y):
    """Solve Ux = y (U = L^T)."""
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]
    return x


def main():
    print("=" * 60)
    print("Problem 11.5 — Cholesky Decomposition (Symmetric System)")
    print("=" * 60)

    A = np.array([
        [  6,  15,   55],
        [ 15,  55,  225],
        [ 55, 225,  979]
    ], dtype=float)

    b = np.array([152.6, 585.6, 2488.8])

    print("\nMatrix [A]:")
    print(A)
    print("RHS {b} =", b)

    # Manual Cholesky decomposition
    L = cholesky_decomp(A)
    print("\n[L] (manual Cholesky):")
    print(np.round(L, 6))
    print("\n[L]^T:")
    print(np.round(L.T, 6))

    # Solve: Ly = b, then L^T x = y
    y = forward_substitution(L, b)
    print("\nForward substitution {y} (from Ly = b):")
    print(np.round(y, 6))

    x = back_substitution(L.T, y)
    print("\nSolution {x} (from L^T x = y):")
    for i, xi in enumerate(x, 1):
        print(f"  a{i} = {xi:.6f}")

    # SciPy verification
    c, low = cho_factor(A)
    x_scipy = cho_solve((c, low), b)
    print("\nVerification with SciPy cho_solve:")
    for i, xi in enumerate(x_scipy, 1):
        print(f"  a{i} = {xi:.6f}")

    print("\n✓ Manual matches SciPy!" if np.allclose(x, x_scipy)
          else "✗ Discrepancy!")

    # Also verify with numpy
    x_np = np.linalg.solve(A, b)
    print("\nVerification with numpy.linalg.solve:")
    for i, xi in enumerate(x_np, 1):
        print(f"  a{i} = {xi:.6f}")


if __name__ == "__main__":
    main()
