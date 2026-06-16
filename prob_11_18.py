"""
Problem 11.18 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
An electronics company produces transistors, resistors, and computer chips.
Each transistor requires 4 units of copper, 1 unit of zinc, and 2 units of glass.
Each resistor requires 3, 3, and 1 units respectively.
Each computer chip requires 2, 1, and 3 units respectively.

Component    Copper  Zinc  Glass
Transistors    4      1     2
Resistors      3      3     1
Computer chips 2      1     3

One week: 960 copper, 510 zinc, 610 glass available.
Solve for production quantities (transistors, resistors, computer chips).
"""

import numpy as np


def main():
    print("=" * 60)
    print("Problem 11.18 — Electronics Production Run")
    print("=" * 60)

    # System: A * x = b
    # Variables: x1 = transistors, x2 = resistors, x3 = computer chips
    # 4x1 + 3x2 + 2x3 = 960  (copper)
    # 1x1 + 3x2 + 1x3 = 510  (zinc)
    # 2x1 + 1x2 + 3x3 = 610  (glass)

    A = np.array([
        [4, 3, 2],
        [1, 3, 1],
        [2, 1, 3]
    ], dtype=float)

    b = np.array([960.0, 510.0, 610.0])

    print("\nProduction requirements matrix [A]:")
    print("         Copper  Zinc  Glass")
    print(f"Trans.:    {A[0]}")
    print(f"Resist.:   {A[1]}")
    print(f"Chips:     {A[2]}")
    print(f"\nAvailable resources: {b}")

    print("\n--- Solution using numpy.linalg.solve ---")
    x = np.linalg.solve(A, b)
    print(f"  Transistors  (x1) = {x[0]:.2f}")
    print(f"  Resistors    (x2) = {x[1]:.2f}")
    print(f"  Computer Chips(x3)= {x[2]:.2f}")

    # Verify
    print("\nVerification (A * x):")
    result = A @ x
    resources = ['Copper', 'Zinc', 'Glass']
    for i, (res, avail) in enumerate(zip(resources, b)):
        print(f"  {res}: {result[i]:.2f} (needed) vs {avail:.2f} (available)  "
              f"{'✓' if abs(result[i]-avail)<1e-6 else '✗'}")

    # LU Decomposition (manual approach for educational purpose)
    print("\n--- LU Decomposition (educational) ---")
    from scipy.linalg import lu
    P, L, U = lu(A)
    print("L ="); print(np.round(L, 4))
    print("U ="); print(np.round(U, 4))

    # Matrix inverse
    A_inv = np.linalg.inv(A)
    print("\n[A]⁻¹ =")
    print(np.round(A_inv, 6))

    print("\nCondition number:", np.linalg.cond(A))

    # Sensitivity: what if resources change slightly?
    print("\n--- Sensitivity Analysis ---")
    print("If copper supply increases by 1 unit:")
    b_pert = b.copy()
    b_pert[0] += 1
    x_pert = np.linalg.solve(A, b_pert)
    delta_x = x_pert - x
    print(f"  Δx = {np.round(delta_x, 4)}")
    print("  (This equals column 1 of A⁻¹, as expected)")


if __name__ == "__main__":
    main()
