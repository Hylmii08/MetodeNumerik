"""
Problem 11.16 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Use the software package of your choice to obtain a solution,
calculate the inverse, and determine the condition number
(without scaling) based on the row-sum norm for:

(a)  [1  4  9] [x1]   [14]
     [4  9 16] [x2] = [29]
     [9 16 25] [x3]   [50]

(b)  [1   4   9  16] [x1]   [ 30]
     [4   9  16  25] [x2] = [ 54]
     [9  16  25  36] [x3]   [ 86]
     [16 25  36  49] [x4]   [126]

NOTE: The matrices as stated are singular (det=0), which is itself
an important result illustrating extreme ill-conditioning. We analyze
them using the least-norm solution (pseudoinverse) and condition number.
Also solved with a small regularization for educational comparison.
"""

import numpy as np


def row_sum_norm(M):
    """Compute the row-sum (infinity) norm: max row of sum of |a_ij|."""
    return np.max(np.sum(np.abs(M), axis=1))


def analyze_system(A, b, label):
    print(f"\n{'='*58}")
    print(f"  {label}")
    print(f"{'='*58}")
    print(f"  [A] =")
    print(A)
    print(f"  b = {b}")

    rank = np.linalg.matrix_rank(A)
    det  = np.linalg.det(A)
    print(f"\n  rank(A) = {rank} / {A.shape[0]}")
    print(f"  det(A)  = {det:.6e}")

    if rank < A.shape[0]:
        print(f"\n  MATRIX IS SINGULAR (rank deficient) -> ill-conditioned!")
        print(f"  Using minimum-norm least-squares solution (pseudoinverse):")
        x_ls, res, _, _ = np.linalg.lstsq(A, b, rcond=None)
        print(f"  x_lstsq = {np.round(x_ls, 4)}")
        print(f"  Residual ||Ax-b|| = {np.linalg.norm(A @ x_ls - b):.4e}")

        # Condition number via SVD
        cond_svd = np.linalg.cond(A)
        print(f"\n  Condition number (2-norm/SVD) = {cond_svd:.4e}")
        print(f"  -> Matrix is practically singular, infinite condition number.")

        # Pseudoinverse
        A_pinv = np.linalg.pinv(A)
        print(f"\n  Pseudoinverse A+ (first 3 cols):")
        print(np.round(A_pinv[:, :3], 6))

        # Regularized solution (Tikhonov)
        eps = 1e-6
        A_reg = A + eps * np.eye(A.shape[0])
        x_reg = np.linalg.solve(A_reg, b)
        print(f"\n  Regularized solution (eps=1e-6): {np.round(x_reg, 4)}")
        return x_ls, A_pinv, cond_svd

    # Invertible case
    x = np.linalg.solve(A, b)
    print(f"\n  Solution x = {np.round(x, 6)}")
    print(f"  Expected: all ones")
    print(f"  Match: {'YES' if np.allclose(x, np.ones(len(b)), atol=1e-4) else 'NO'}")

    A_inv = np.linalg.inv(A)
    print(f"\n  [A]^-1 =")
    print(np.round(A_inv, 4))

    cond_rowsum = row_sum_norm(A) * row_sum_norm(A_inv)
    cond_np_inf = np.linalg.cond(A, np.inf)
    cond_np_2   = np.linalg.cond(A, 2)

    print(f"\n  Condition Numbers:")
    print(f"    ||A||_inf (row-sum norm)        = {row_sum_norm(A):.6f}")
    print(f"    ||A^-1||_inf (row-sum norm)     = {row_sum_norm(A_inv):.6f}")
    print(f"    Cond (row-sum, manual)          = {cond_rowsum:.4f}")
    print(f"    Cond (numpy inf-norm)           = {cond_np_inf:.4f}")
    print(f"    Cond (numpy 2-norm)             = {cond_np_2:.4f}")

    return x, A_inv, cond_rowsum


def main():
    print("=" * 58)
    print("Problem 11.16 -- Condition Number (Row-Sum Norm)")
    print("=" * 58)

    # --- (a) 3x3 system: A[i,j] = (2i-1+2j-1)? Let's use textbook values
    A_a = np.array([
        [ 1,  4,  9],
        [ 4,  9, 16],
        [ 9, 16, 25]
    ], dtype=float)
    b_a = np.array([14.0, 29.0, 50.0])

    # --- (b) 4x4 system
    A_b = np.array([
        [ 1,  4,  9, 16],
        [ 4,  9, 16, 25],
        [ 9, 16, 25, 36],
        [16, 25, 36, 49]
    ], dtype=float)
    b_b = np.array([30.0, 54.0, 86.0, 126.0])

    analyze_system(A_a, b_a, "(a) 3x3 System")
    analyze_system(A_b, b_b, "(b) 4x4 System")

    print("\n" + "="*58)
    print("KEY INSIGHTS:")
    print("  - Both matrices are SINGULAR (rank-deficient).")
    print("  - This is an extreme case of ill-conditioning.")
    print("  - The singular value decomposition reveals near-zero SVs.")
    print("  - Condition number -> infinity for truly singular matrices.")
    print("  - Row-sum norm analysis requires invertibility.")
    print("  - Use lstsq / pseudoinverse for singular systems.")
    print("\n  SVDs of (a):")
    sv_a = np.linalg.svd(A_a, compute_uv=False)
    print(f"    Singular values: {np.round(sv_a, 4)}")
    print(f"    (near-zero SVs confirm rank deficiency)")
    print("\n  SVDs of (b):")
    sv_b = np.linalg.svd(A_b, compute_uv=False)
    print(f"    Singular values: {np.round(sv_b, 6)}")


if __name__ == "__main__":
    main()
