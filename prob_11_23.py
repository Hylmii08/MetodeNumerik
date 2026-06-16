"""
Problem 11.23 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
In Sec. 9.2.1, we determined the number of operations required for
Gauss elimination without partial pivoting. Make a similar determination
for the Thomas algorithm (Fig. 11.2). Develop a plot of operations
versus n (from 2 to 20) for both techniques.
"""

import numpy as np
import matplotlib.pyplot as plt


def ops_gauss_elimination(n):
    """
    Operations count for Gauss elimination without pivoting.
    Forward elimination: ~ (2/3)n³ + (3/2)n² - (7/6)n
    Back substitution:   ~ n² 
    Total ≈ (2/3)n³ + (5/2)n² - ...
    
    More precisely:
    Forward: Σ_{k=1}^{n-1} [2(n-k) + (n-k)] = ~ 2n³/3
    Back:    n + (n-1)*2 + ... ≈ n²
    """
    # Standard formula: multiplications + divisions for Gauss (no pivoting)
    # Forward elimination: (n-1)(n)(2n-1)/6 multiplications + (n-1)n/2 divisions
    # Back substitution: n(n+1)/2 multiplications + n divisions
    mult_forward = (n - 1) * n * (2 * n - 1) / 6
    div_forward  = (n - 1) * n / 2
    mult_back    = n * (n + 1) / 2
    div_back     = n
    add_forward  = (n - 1) * n * (2 * n - 1) / 6  # subtractions
    add_back     = n * (n - 1) / 2
    total = mult_forward + div_forward + mult_back + div_back + add_forward + add_back
    return int(total)


def ops_thomas_algorithm(n):
    """
    Operations count for Thomas algorithm (tridiagonal LU).
    
    Forward sweep: (n-1) iterations, each: 1 div + 1 mult + 1 sub (for f) + 1 mult + 1 sub (for r)
      = (n-1) * 5 operations
    
    Back substitution: 1 div (last), then (n-1) iterations each: 1 mult + 1 sub + 1 div
      = 1 + (n-1)*3 operations
    
    Total ≈ 8n - 6
    """
    forward = (n - 1) * 5   # factor, f[k]-=, r[k]-=
    back    = 1 + (n - 1) * 3  # x[-1]/f[-1] + (mult, sub, div) per step
    return forward + back


def main():
    print("=" * 60)
    print("Problem 11.23 — Operations Count: Gauss vs Thomas")
    print("=" * 60)

    n_values = range(2, 21)

    gauss_ops = [ops_gauss_elimination(n) for n in n_values]
    thomas_ops = [ops_thomas_algorithm(n) for n in n_values]

    print("\n{'n':>4} | {'Gauss':>10} | {'Thomas':>10} | {'Ratio':>8}")
    print("-" * 40)
    for n, g, t in zip(n_values, gauss_ops, thomas_ops):
        ratio = g / t if t > 0 else float('inf')
        print(f"  {n:2d}  |  {g:8d}  |  {t:8d}  |  {ratio:6.1f}x")

    # Asymptotic formulas
    print("\nAsymptotic formulas:")
    print("  Gauss elimination:  O(n³) → ~(2/3)n³ operations")
    print("  Thomas algorithm:   O(n)  → ~8n operations")
    print("  For n=20: Gauss/Thomas ≈", gauss_ops[-1] // thomas_ops[-1], "x faster with Thomas")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Problem 11.23 — Operations Count: Gauss Elimination vs Thomas Algorithm",
                 fontsize=13)

    n_arr = np.array(list(n_values))
    g_arr = np.array(gauss_ops)
    t_arr = np.array(thomas_ops)

    # Linear scale
    axes[0].plot(n_arr, g_arr, 'b-o', label='Gauss Elimination O(n³)', linewidth=2)
    axes[0].plot(n_arr, t_arr, 'r-s', label='Thomas Algorithm O(n)', linewidth=2)
    axes[0].set_xlabel("Matrix Size n")
    axes[0].set_ylabel("Number of Operations")
    axes[0].set_title("Operations Count (Linear Scale)")
    axes[0].legend()
    axes[0].grid(True)

    # Log scale
    axes[1].semilogy(n_arr, g_arr, 'b-o', label='Gauss Elimination', linewidth=2)
    axes[1].semilogy(n_arr, t_arr, 'r-s', label='Thomas Algorithm', linewidth=2)
    # Asymptotic lines
    axes[1].semilogy(n_arr, (2/3)*n_arr**3, 'b--', alpha=0.4, label='(2/3)n³')
    axes[1].semilogy(n_arr, 8*n_arr, 'r--', alpha=0.4, label='8n')
    axes[1].set_xlabel("Matrix Size n")
    axes[1].set_ylabel("Operations (log scale)")
    axes[1].set_title("Operations Count (Log Scale)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("prob_11_23_operations.png", dpi=120)
    plt.show()
    print("\nPlot saved as prob_11_23_operations.png")


if __name__ == "__main__":
    main()
