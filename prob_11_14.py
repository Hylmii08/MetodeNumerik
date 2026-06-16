"""
Problem 11.14 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Redraw Fig. 11.5 for the case where the slopes of the equations
are 1 and -1. What is the result of applying Gauss-Seidel to
such a system?

The system with slopes ±1 leads to a degenerate/non-convergent
case for Gauss-Seidel. Analyze and visualize.
"""

import numpy as np
import matplotlib.pyplot as plt


def gauss_seidel(A, b, x0=None, es=1e-6, max_iter=30):
    """Gauss-Seidel with divergence detection."""
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    history = [x.copy()]

    for it in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            if abs(A[i, i]) < 1e-14:
                print(f"  Zero diagonal at row {i}! Cannot proceed.")
                return x, it, history
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - sigma) / A[i, i]

        history.append(x.copy())

        # Check for divergence
        if any(abs(xi) > 1e6 for xi in x):
            print(f"  DIVERGENCE detected at iteration {it}!")
            return x, it, history

        errors = [abs((x[i] - x_old[i]) / x[i]) * 100
                  for i in range(n) if abs(x[i]) > 1e-12]
        ea = max(errors) if errors else 0.0
        if ea < es * 100:
            return x, it, history

    return x, max_iter, history


def main():
    print("=" * 60)
    print("Problem 11.14 — Gauss-Seidel with Slopes ±1")
    print("=" * 60)

    # ----------------------------------------------------------------
    # Case 1: Slopes of +1 and -1
    # Two equations with slopes 1 and -1:
    #   x1 + x2 = 2   (slope = -1)
    #   x1 - x2 = 0   (slope = +1)
    # Solution: x1=1, x2=1
    # ----------------------------------------------------------------
    print("\n--- Case 1: Standard convergent system (slopes +1 and -1) ---")
    print("  2x1 + x2 = 4   (rearranged for diagonal dominance)")
    print("  x1 + 2x2 = 5")

    A1 = np.array([[2, 1], [1, 2]], dtype=float)
    b1 = np.array([4.0, 5.0])
    x1_exact = np.linalg.solve(A1, b1)
    print(f"  Exact: {x1_exact}")

    x1, n1, hist1 = gauss_seidel(A1, b1, x0=[0, 0], es=1e-4)
    print(f"  G-S result: {np.round(x1, 4)} in {n1} iterations")

    # ----------------------------------------------------------------
    # Case 2: Problematic — slopes exactly ±1 → non-diagonally dominant
    # x1 + x2 = 3  → x1 = 3 - x2  (slope = -1)
    # x1 - x2 = 1  → x1 = 1 + x2  (slope = +1)
    # Solution: x1=2, x2=1
    # ----------------------------------------------------------------
    print("\n--- Case 2: Non-dominant system (slopes exactly ±1) ---")
    print("  x1 + x2 = 3   (diagonal coefficient = 1)")
    print("  x1 - x2 = 1   (diagonal coefficient = 1)")
    print("  Off-diagonal = diagonal → NOT strictly dominant → may not converge")

    A2 = np.array([[1, 1], [1, -1]], dtype=float)
    b2 = np.array([3.0, 1.0])
    x2_exact = np.linalg.solve(A2, b2)
    print(f"  Exact: {x2_exact}")

    # Gauss-Seidel on this system (may oscillate)
    x2, n2, hist2 = gauss_seidel(A2, b2, x0=[0, 0], es=1e-4, max_iter=20)
    print(f"  G-S result after {n2} iterations: {np.round(x2, 4)}")

    # ----------------------------------------------------------------
    # Visualization
    # ----------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Problem 11.14 — Gauss-Seidel with Slopes ±1", fontsize=14)

    xplot = np.linspace(-1, 5, 200)

    # Case 1 plot
    ax = axes[0]
    ax.plot(xplot, b1[0] - A1[0, 0] * xplot, 'b-', label=f'Eq1: {A1[0,0]}x1+{A1[0,1]}x2={b1[0]}')
    ax.plot(xplot, (b1[1] - A1[1, 0] * xplot) / A1[1, 1], 'r-', label=f'Eq2: {A1[1,0]}x1+{A1[1,1]}x2={b1[1]}')
    if len(hist1) > 1:
        xs = [h[0] for h in hist1]
        ys = [h[1] for h in hist1]
        ax.plot(xs, ys, 'go--', label='G-S path', markersize=5)
    ax.plot(x1_exact[0], x1_exact[1], 'k*', markersize=15, label='Solution')
    ax.set_xlim(-0.5, 4)
    ax.set_ylim(-0.5, 4)
    ax.set_xlabel("x1"); ax.set_ylabel("x2")
    ax.set_title("Case 1: Diagonally Dominant (converges)")
    ax.legend(fontsize=8); ax.grid(True)

    # Case 2 plot
    ax = axes[1]
    ax.plot(xplot, b2[0] - xplot, 'b-', label=f'Eq1: x1+x2={b2[0]} (slope=-1)')
    ax.plot(xplot, xplot - b2[1], 'r-', label=f'Eq2: x1-x2={b2[1]} (slope=+1)')
    if len(hist2) > 1:
        xs2 = [h[0] for h in hist2]
        ys2 = [h[1] for h in hist2]
        ax.plot(xs2, ys2, 'go--', label='G-S path', markersize=5)
    ax.plot(x2_exact[0], x2_exact[1], 'k*', markersize=15, label='True solution')
    ax.set_xlim(-1, 5)
    ax.set_ylim(-2, 4)
    ax.set_xlabel("x1"); ax.set_ylabel("x2")
    ax.set_title("Case 2: Slopes ±1 (non-dominant, may oscillate)")
    ax.legend(fontsize=8); ax.grid(True)

    plt.tight_layout()
    plt.savefig("prob_11_14_slopes.png", dpi=120)
    plt.show()
    print("\nPlot saved as prob_11_14_slopes.png")

    print("\n--- Conclusion ---")
    print("When slopes are exactly ±1, the off-diagonal magnitudes equal the diagonal.")
    print("Gauss-Seidel may oscillate or converge very slowly (non-strict dominance).")
    print("Rearranging or scaling equations can improve convergence.")


if __name__ == "__main__":
    main()
