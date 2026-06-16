"""
Problem 11.27 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
As in Sec. PT3.1.2, linear algebraic equations can arise in the
solution of differential equations. For example, the following
differential equation results from a steady-state mass balance
for a chemical in a one-dimensional canal:

  0 = D * d²c/dx² - U * dc/dx - k * c

where c = concentration, t = time, x = distance, D = diffusion
coefficient, U = fluid velocity, k = first-order decay rate.

Convert this differential equation to an equivalent system of
simultaneous algebraic equations. Given D = 2, U = 1, k = 0.2,
c(0) = 80 and c(10) = 0, solve these equations from x = 0 to
x = 10 with Δx = 2, and develop a plot of concentration versus
distance.
"""

import numpy as np
import matplotlib.pyplot as plt


def build_bvp_system(D, U, k, c0, cL, L, dx):
    """
    Build the tridiagonal system for the BVP:
      D*d²c/dx² - U*dc/dx - k*c = 0
    
    Using finite differences:
      d²c/dx² ≈ (c_{i-1} - 2c_i + c_{i+1}) / dx²
      dc/dx   ≈ (c_{i+1} - c_{i-1}) / (2*dx)   [central difference]
    
    Substituting:
      D*(c_{i-1} - 2c_i + c_{i+1})/dx² - U*(c_{i+1}-c_{i-1})/(2*dx) - k*c_i = 0
    
    Collecting terms:
      (D/dx² + U/(2*dx)) * c_{i-1}  +  (-2D/dx² - k) * c_i  +  (D/dx² - U/(2*dx)) * c_{i+1} = 0
    """
    n_interior = int(L / dx) - 1  # number of interior points
    n = n_interior

    a = D / dx**2 + U / (2*dx)   # coefficient of c_{i-1}
    b = -2*D / dx**2 - k          # coefficient of c_i
    c = D / dx**2 - U / (2*dx)   # coefficient of c_{i+1}

    print(f"\n  Finite difference coefficients:")
    print(f"    a (lower diag) = D/Δx² + U/(2Δx) = {a:.4f}")
    print(f"    b (main diag)  = -2D/Δx² - k     = {b:.4f}")
    print(f"    c (upper diag) = D/Δx² - U/(2Δx) = {c:.4f}")

    # Build system [A]{c_interior} = {rhs}
    A = np.zeros((n, n))
    rhs = np.zeros(n)

    for i in range(n):
        A[i, i] = b
        if i > 0:
            A[i, i-1] = a
        if i < n - 1:
            A[i, i+1] = c

    # Boundary conditions
    rhs[0]  -= a * c0   # from c0 at x=0
    rhs[-1] -= c * cL   # from cL at x=L

    return A, rhs, a, b, c


def main():
    print("=" * 60)
    print("Problem 11.27 — BVP: Diffusion-Advection-Decay PDE")
    print("=" * 60)
    print("""
  PDE: 0 = D*d²c/dx² - U*dc/dx - k*c
  Parameters:
    D = 2   (diffusion coefficient)
    U = 1   (fluid velocity)
    k = 0.2 (decay rate)
    c(0) = 80   (left boundary)
    c(10) = 0   (right boundary)
    Δx = 2  (grid spacing)
    """)

    # Parameters
    D  = 2.0
    U  = 1.0
    k  = 0.2
    c0 = 80.0
    cL = 0.0
    L  = 10.0
    dx = 2.0

    # Interior nodes: x = 2, 4, 6, 8
    x_interior = np.arange(dx, L, dx)
    x_all = np.concatenate([[0], x_interior, [L]])
    n_int = len(x_interior)

    print(f"  Interior nodes: x = {x_interior}")
    print(f"  Number of interior unknowns: {n_int}")

    # Build and solve
    A, rhs, a, b_coef, c_coef = build_bvp_system(D, U, k, c0, cL, L, dx)

    print("\n  System [A]{c} = {rhs}:")
    print("  [A] =")
    print(np.round(A, 4))
    print(f"  {{rhs}} = {np.round(rhs, 4)}")

    # Solve using numpy
    c_int = np.linalg.solve(A, rhs)

    # Full solution including boundaries
    c_all = np.concatenate([[c0], c_int, [cL]])

    print("\n  Solution:")
    for xi, ci in zip(x_all, c_all):
        print(f"    c({xi:.1f}) = {ci:.4f}")

    # Solve also with Thomas algorithm (manual)
    f_diag = np.full(n_int, b_coef)
    e_diag = np.full(n_int - 1, a)
    g_diag = np.full(n_int - 1, c_coef)

    # Thomas algorithm
    f_t = f_diag.copy()
    e_t = e_diag.copy()
    r_t = rhs.copy()
    for k_idx in range(1, n_int):
        factor = e_t[k_idx-1] / f_t[k_idx-1]
        f_t[k_idx] -= factor * g_diag[k_idx-1]
        r_t[k_idx] -= factor * r_t[k_idx-1]

    c_thomas = np.zeros(n_int)
    c_thomas[-1] = r_t[-1] / f_t[-1]
    for k_idx in range(n_int-2, -1, -1):
        c_thomas[k_idx] = (r_t[k_idx] - g_diag[k_idx] * c_thomas[k_idx+1]) / f_t[k_idx]

    print("\n  Thomas algorithm solution (interior):")
    for xi, ci in zip(x_interior, c_thomas):
        print(f"    c({xi:.1f}) = {ci:.4f}")

    # Analytical solution for comparison
    # c(x) = A*exp(r1*x) + B*exp(r2*x)
    # r1,r2 = roots of D*r² - U*r - k = 0
    disc = U**2 + 4*D*k
    r1 = (U + np.sqrt(disc)) / (2*D)
    r2 = (U - np.sqrt(disc)) / (2*D)

    # Apply BCs: A*exp(0)+B*exp(0)=c0, A*exp(r1*L)+B*exp(r2*L)=cL
    M_anal = np.array([[1, 1],
                       [np.exp(r1*L), np.exp(r2*L)]])
    rhs_anal = np.array([c0, cL])
    AB = np.linalg.solve(M_anal, rhs_anal)
    A_c, B_c = AB

    x_fine = np.linspace(0, L, 200)
    c_analytical = A_c * np.exp(r1*x_fine) + B_c * np.exp(r2*x_fine)

    print(f"\n  Analytical solution: c(x) = {A_c:.4f}*exp({r1:.4f}x) + {B_c:.4f}*exp({r2:.4f}x)")

    # Plot
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(x_fine, c_analytical, 'k-', linewidth=2, label='Analytical solution')
    ax.plot(x_all, c_all, 'ro-', markersize=10, linewidth=2, label='Finite difference (Δx=2)')
    ax.scatter([0, L], [c0, cL], color='blue', s=100, zorder=5, label='Boundary conditions')
    ax.set_xlabel("Distance x (m)")
    ax.set_ylabel("Concentration c (mg/L)")
    ax.set_title("Problem 11.27 — BVP: Steady-State Diffusion-Advection-Decay\n"
                 f"D={D}, U={U}, k={k}, c(0)={c0}, c({int(L)})={int(cL)}")
    ax.legend()
    ax.grid(True, alpha=0.4)
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-2, 85)
    plt.tight_layout()
    plt.savefig("prob_11_27_bvp.png", dpi=120)
    plt.show()
    print("\nPlot saved as prob_11_27_bvp.png")


if __name__ == "__main__":
    main()
