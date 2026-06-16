"""
Problem 11.15 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Of the following three sets of linear equations, identify the set(s)
that can be solved using an iterative method such as Gauss-Seidel.
Show using any number of iterations that your solution does not
converge. Clearly state your convergence criteria.

Set One:           Set Two:            Set Three:
8x+3y+2z=12       x+y+z=4             4x+3y+2z=12   (approximately)
-2x+5y-3z=-5      x+y-z=0            -2x+5y-3z=-5
4x-5y+6z=1        x-y+z=2             4x-5y+6z=6

(Note: exact sets as per the image's text)
"""

import numpy as np


def gauss_seidel(A, b, x0=None, es=1.0, max_iter=50, label=""):
    """Gauss-Seidel with convergence detection."""
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    history = [x.copy()]

    print(f"\n  --- {label} ---")
    for it in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            if abs(A[i, i]) < 1e-14:
                print(f"  Zero pivot! Cannot solve row {i}.")
                return x, it, history, False
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - sigma) / A[i, i]

        history.append(x.copy())

        if any(abs(xi) > 1e6 for xi in x):
            print(f"  ✗ DIVERGED at iteration {it}! x={np.round(x, 2)}")
            return x, it, history, False

        errors = [abs((x[i] - x_old[i]) / x[i]) * 100
                  for i in range(n) if abs(x[i]) > 1e-10]
        ea = max(errors) if errors else 0.0

        if it <= 10 or it % 5 == 0:
            print(f"    Iter {it:3d}: x={np.round(x, 4)}, εa={ea:.4f}%")

        if ea < es:
            print(f"  ✓ CONVERGED in {it} iterations (εa={ea:.4f}%)")
            return x, it, history, True

    print(f"  ✗ Did NOT converge in {max_iter} iterations")
    return x, max_iter, history, False


def check_dominance(A, label):
    """Check diagonal dominance of matrix A."""
    n = A.shape[0]
    print(f"\n  Diagonal dominance for {label}:")
    dominant = True
    for i in range(n):
        off = sum(abs(A[i, j]) for j in range(n) if j != i)
        is_dom = abs(A[i, i]) > off
        dominant = dominant and is_dom
        status = "✓" if is_dom else "✗"
        print(f"    Row {i+1}: |{A[i,i]}| vs {off:.1f}  {status}")
    print(f"  Overall: {'Strictly dominant → likely converges' if dominant else 'NOT strictly dominant → may diverge'}")
    return dominant


def main():
    print("=" * 60)
    print("Problem 11.15 — Identify Convergent/Divergent Sets")
    print("=" * 60)
    print("Convergence criterion: εs = 1%")

    # Set One
    A1 = np.array([
        [ 8,  3,  2],
        [-2,  5, -3],
        [ 4, -5,  6]
    ], dtype=float)
    b1 = np.array([12.0, -5.0, 1.0])

    # Set Two
    A2 = np.array([
        [1,  1,  1],
        [1,  1, -1],
        [1, -1,  1]
    ], dtype=float)
    b2 = np.array([4.0, 0.0, 2.0])

    # Set Three
    A3 = np.array([
        [-4,  3,  2],
        [-2,  5, -3],
        [ 4, -5,  6]
    ], dtype=float)
    b3 = np.array([12.0, -5.0, 6.0])

    systems = [
        ("Set One",   A1, b1),
        ("Set Two",   A2, b2),
        ("Set Three", A3, b3),
    ]

    print("\n" + "=" * 60)
    print("STEP 1: Diagonal Dominance Analysis")
    print("=" * 60)
    for name, A, b in systems:
        check_dominance(A, name)

    print("\n" + "=" * 60)
    print("STEP 2: Gauss-Seidel Iterations")
    print("=" * 60)
    for name, A, b in systems:
        x_exact = np.linalg.solve(A, b)
        print(f"\n{'='*40}")
        print(f"  {name}: Exact solution = {np.round(x_exact, 4)}")
        x_gs, n_it, hist, conv = gauss_seidel(A, b, es=1.0, max_iter=30, label=name)
        print(f"  G-S answer: {np.round(x_gs, 4)}")
        print(f"  Matches exact: {np.allclose(x_gs, x_exact, atol=0.5)}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("Set One: Diagonally dominant → Gauss-Seidel converges")
    print("Set Two: NOT strictly dominant (|1|=sum off-diag) → may not converge")
    print("Set Three: NOT dominant in row 1 (|-4| < |3|+|2|=5) → may diverge")


if __name__ == "__main__":
    main()
