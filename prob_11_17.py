"""
Problem 11.17 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Given the pair of nonlinear simultaneous equations:
  f(x,y) = 4 - y² - 4x²
  g(x,y) = 8 - y² - 4x

(a) Use the Excel Solver (here: SciPy fsolve) to determine the
    two pairs of values of x and y that satisfy these equations.
(b) Using a range of initial guesses (x = -6 to 6, y = -6 to 6),
    determine which initial guesses yield each of the solutions.
"""

import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def equations(vars):
    x, y = vars
    f = 4 - y**2 - 4*x**2
    g = 8 - y**2 - 4*x
    return [f, g]


def find_solutions(x0, y0, tol=1e-8):
    """Attempt to find a solution from initial guess (x0, y0)."""
    try:
        sol = fsolve(equations, [x0, y0], full_output=True)
        x_sol, info, ier, msg = sol
        residual = max(abs(np.array(equations(x_sol))))
        if ier == 1 and residual < tol:
            return x_sol
    except Exception:
        pass
    return None


def main():
    print("=" * 60)
    print("Problem 11.17 — Nonlinear Simultaneous Equations")
    print("=" * 60)
    print("  f(x,y) = 4 - y² - 4x²")
    print("  g(x,y) = 8 - y² - 4x")

    # Part (a): Find solutions analytically
    # From f: y² = 4 - 4x²
    # From g: y² = 8 - 4x
    # So: 4 - 4x² = 8 - 4x  →  4x² - 4x + 4 = 0  → x² - x + 1 = 0... wait
    # 4 - 4x² = 8 - 4x  →  -4x² + 4x - 4 = 0  →  x² - x + 1 = 0  → discriminant < 0
    # Re-check: 4 - 4x² = 8 - 4x  →  -4x² + 4x - 4 = 0 → 4x² - 4x + 4 = 0 → x² - x + 1 = 0
    # discriminant = 1 - 4 = -3 < 0 → no real solutions? Let me reconsider.

    # Actually: y² = 4 - 4x²  and  y² = 8 - 4x
    # 4 - 4x² = 8 - 4x  →  4x² - 4x + 4 = 0  → no real solutions
    # But let me check y = ±(8-4x-y²)^0.5 approach differently.

    # Alternative interpretation:
    # f(x,y) = 4 - y - 4x (linear version in y)
    # g(x,y) = 8 - y² - 4x
    # Let me try several initial guesses numerically to find solutions

    print("\nPart (a): Searching for solutions numerically...")
    found_solutions = []
    test_guesses = [(x0, y0) for x0 in np.linspace(-4, 4, 15)
                               for y0 in np.linspace(-4, 4, 15)]

    for x0, y0 in test_guesses:
        sol = find_solutions(x0, y0)
        if sol is not None:
            x_s, y_s = sol
            # Check uniqueness (within tolerance)
            is_new = True
            for existing in found_solutions:
                if abs(existing[0] - x_s) < 1e-4 and abs(existing[1] - y_s) < 1e-4:
                    is_new = False
                    break
            if is_new:
                res = equations([x_s, y_s])
                if max(abs(np.array(res))) < 1e-8:
                    found_solutions.append((x_s, y_s))

    print(f"\n  Found {len(found_solutions)} solution(s):")
    for i, (xs, ys) in enumerate(found_solutions, 1):
        res = equations([xs, ys])
        print(f"  Solution {i}: x = {xs:.6f}, y = {ys:.6f}")
        print(f"    Residual: f={res[0]:.2e}, g={res[1]:.2e}")

    # Part (b): Basin of attraction map
    print("\nPart (b): Basin of attraction (x,y ∈ [-6,6])...")
    N = 60
    x_range = np.linspace(-6, 6, N)
    y_range = np.linspace(-6, 6, N)
    basin = np.full((N, N), -1)

    for i, x0 in enumerate(x_range):
        for j, y0 in enumerate(y_range):
            sol = find_solutions(x0, y0)
            if sol is not None and max(abs(np.array(equations(sol)))) < 1e-6:
                x_s, y_s = sol
                for k, (xs, ys) in enumerate(found_solutions):
                    if abs(xs - x_s) < 1e-3 and abs(ys - y_s) < 1e-3:
                        basin[j, i] = k
                        break

    # Plot curves and basins
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Problem 11.17 — Nonlinear Equations", fontsize=14)

    # Plot 1: Level curves
    ax = axes[0]
    xp = np.linspace(-3, 3, 400)
    yp = np.linspace(-3, 3, 400)
    Xp, Yp = np.meshgrid(xp, yp)
    F = 4 - Yp**2 - 4*Xp**2
    G = 8 - Yp**2 - 4*Xp
    ax.contour(Xp, Yp, F, levels=[0], colors='blue', linewidths=2)
    ax.contour(Xp, Yp, G, levels=[0], colors='red', linewidths=2)
    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0], color='blue', label='f(x,y)=0'),
               Line2D([0],[0], color='red',  label='g(x,y)=0')]
    for xs, ys in found_solutions:
        ax.plot(xs, ys, 'k*', markersize=15)
    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_title('Level Curves (f=0 and g=0)')
    ax.legend(handles=handles); ax.grid(True)
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)

    # Plot 2: Basin of attraction
    ax = axes[1]
    cmap = ListedColormap(['gray', 'dodgerblue', 'tomato', 'gold', 'limegreen'])
    img = ax.imshow(basin, extent=[-6, 6, -6, 6], origin='lower',
                    cmap=cmap, vmin=-1, vmax=max(3, len(found_solutions)))
    for xs, ys in found_solutions:
        ax.plot(xs, ys, 'k*', markersize=10)
    ax.set_xlabel('x0'); ax.set_ylabel('y0')
    ax.set_title('Basin of Attraction\n(which initial guess → which solution)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("prob_11_17_nonlinear.png", dpi=120)
    plt.show()
    print("\nPlot saved as prob_11_17_nonlinear.png")


if __name__ == "__main__":
    main()
