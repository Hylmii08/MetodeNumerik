"""
Problem 11.21 - Numerical Methods for Engineers (Chapra & Canale)
=================================================================
Given a square matrix [A], write a MATLAB (here: NumPy) command that
will create a new matrix [Anew] that consists of the original matrix
[A] augmented by an identity matrix [I].

Show the result for:
  [A] = [10  2  -1]
        [-3  -6  2]
        [ 1   1  5]
"""

import numpy as np


def augment_with_identity(A):
    """
    Create augmented matrix [A | I] where I is the identity matrix.
    This is used in Gauss-Jordan elimination to find A^{-1}.
    """
    n = A.shape[0]
    I = np.eye(n)
    return np.hstack([A, I])


def gauss_jordan_inverse(A):
    """
    Compute A^{-1} using Gauss-Jordan elimination on [A | I].
    Returns A^{-1} and the reduction steps.
    """
    n = A.shape[0]
    aug = augment_with_identity(A.copy().astype(float))

    for col in range(n):
        # Partial pivoting
        max_row = col + np.argmax(np.abs(aug[col:, col]))
        aug[[col, max_row]] = aug[[max_row, col]]

        # Normalize pivot row
        aug[col] /= aug[col, col]

        # Eliminate column entries
        for row in range(n):
            if row != col:
                aug[row] -= aug[row, col] * aug[col]

    return aug[:, n:]


def main():
    print("=" * 60)
    print("Problem 11.21 — Augmented Matrix [A|I]")
    print("=" * 60)

    A = np.array([
        [10,  2, -1],
        [-3, -6,  2],
        [ 1,  1,  5]
    ], dtype=float)

    print("\nOriginal matrix [A]:")
    print(A)

    # Augmented matrix
    aug = augment_with_identity(A)
    print("\nAugmented matrix [A | I]:")
    print(aug)
    print(f"\nShape: {A.shape} → {aug.shape}")

    # Compute inverse via Gauss-Jordan
    print("\n--- Gauss-Jordan Elimination to find A^{-1} ---")
    A_inv = gauss_jordan_inverse(A)
    print("\nA^{-1} (via Gauss-Jordan):")
    print(np.round(A_inv, 6))

    # Verify
    print("\nVerification [A][A^{-1}]:")
    product = A @ A_inv
    print(np.round(product, 6))

    # NumPy reference
    A_inv_np = np.linalg.inv(A)
    print("\nA^{-1} (numpy reference):")
    print(np.round(A_inv_np, 6))

    print("\n✓ Match!" if np.allclose(A_inv, A_inv_np) else "✗ Mismatch!")

    print("\n--- Python/NumPy Commands Used ---")
    print("  augmented = np.hstack([A, np.eye(n)])")
    print("  A_inv = np.linalg.inv(A)")
    print("  or via Gauss-Jordan on the augmented matrix")

    # Also demonstrate transpose
    print("\nTranspose A^T:")
    print(A.T)

    # Combined: (A^T * A)^{-1} — useful in least squares
    ATA = A.T @ A
    print("\n[A]^T [A] =")
    print(ATA)
    print("\n([A]^T [A])^{-1} =")
    print(np.round(np.linalg.inv(ATA), 6))


if __name__ == "__main__":
    main()
