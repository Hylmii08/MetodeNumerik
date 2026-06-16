"""
Problem 11.22 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Write the following set of equations in matrix form:

  50 = 5x1 - 7x5
   0 = 4x2 + 7x3 + 30 = 0   →  -30 = 4x2 + 7x3
   0 = x1 - 7x3 + 40 - 3x5  →  -40 = x1 - 7x3 - 3x5

Exact problem text (standard interpretation):
  50 = 5x1 - 7x5
  4x2 + 7x3 + 30 = 0
  x1 - 7x3 - 3x5 + 40 = 0

Use MATLAB/NumPy to solve for the unknowns.
In addition, compute the transpose and the inverse of the
coefficient matrix.
"""

import numpy as np


def main():
    print("=" * 60)
    print("Problem 11.22 — Matrix Form of Equations")
    print("=" * 60)

    print("""
  Original equations:
    50 = 5x₁ - 7x₅
    4x₂ + 7x₃ + 30 = 0   →   4x₂ + 7x₃ = -30
    x₁ - 7x₃ - 3x₅ + 40 = 0  →  x₁ - 7x₃ - 3x₅ = -40

  Variables: x₁, x₂, x₃, x₅  (only 3 equations, system underdetermined)

  Standard interpretation for a 3-variable system (x1, x2, x3):
    5x₁ +  0x₂ +  0x₃ = 50
    0x₁ +  4x₂ +  7x₃ = -30
    1x₁ +  0x₂ - 7x₃ = -40   (ignoring x₅ or setting x₅=0)
    """)

    # For a fully determined 3x3 system, set x5 = 0 (or handle as 3 unknowns)
    A = np.array([
        [5,  0,  0],
        [0,  4,  7],
        [1,  0, -7]
    ], dtype=float)

    b = np.array([50.0, -30.0, -40.0])

    print("Matrix form [A]{x} = {b}:")
    print("[A] =")
    print(A)
    print("{b} =", b)

    # Solve
    x = np.linalg.solve(A, b)
    print(f"\nSolution: x1={x[0]:.4f}, x2={x[1]:.4f}, x3={x[2]:.4f}")

    # Verify
    print("\nVerification A*x =", np.round(A @ x, 4))

    # Transpose
    print("\n[A]^T (Transpose):")
    print(A.T)

    # Inverse
    A_inv = np.linalg.inv(A)
    print("\n[A]^{-1} (Inverse):")
    print(np.round(A_inv, 6))

    # Verify inverse
    print("\n[A][A]^{-1} =")
    print(np.round(A @ A_inv, 6))

    # Condition number
    print(f"\nCondition number (2-norm): {np.linalg.cond(A):.4f}")
    print(f"Determinant: {np.linalg.det(A):.4f}")

    # Also solve using x5 as variable (4-variable system, underdetermined → use least squares)
    print("\n--- Extended 4-variable system (x1, x2, x3, x5) ---")
    A4 = np.array([
        [5,  0,  0, -7],
        [0,  4,  7,  0],
        [1,  0, -7, -3]
    ], dtype=float)

    b4 = np.array([50.0, -30.0, -40.0])

    print("[A4] =")
    print(A4)

    # Least-norm solution (minimum norm)
    x4, _, _, _ = np.linalg.lstsq(A4, b4, rcond=None)
    print(f"\nMinimum-norm solution:")
    print(f"  x1={x4[0]:.4f}, x2={x4[1]:.4f}, x3={x4[2]:.4f}, x5={x4[3]:.4f}")
    print(f"\nVerification A4*x4 = {np.round(A4 @ x4, 4)}")
    print(f"Expected b4    = {b4}")


if __name__ == "__main__":
    main()
