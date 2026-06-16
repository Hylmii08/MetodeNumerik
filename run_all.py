"""
run_all.py — Jalankan semua soal Chapter 11 secara berurutan
============================================================
Gunakan: python run_all.py
"""

import subprocess
import sys
import os
import time


def run_problem(prob_file):
    """Jalankan satu file soal dan tampilkan hasilnya."""
    print(f"\n{'='*70}")
    print(f"  Menjalankan: {prob_file}")
    print(f"{'='*70}")

    start = time.time()
    result = subprocess.run(
        [sys.executable, "-X", "utf8", prob_file],
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=60
    )
    elapsed = time.time() - start

    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print("  [STDERR]:", result.stderr[:500])

    status = "OK" if result.returncode == 0 else "ERROR"
    print(f"\n  [{status}] {prob_file} selesai dalam {elapsed:.2f}s")
    return result.returncode == 0


def main():
    print("=" * 70)
    print("  NUMERICAL METHODS FOR ENGINEERS — Chapter 11")
    print("  Soal 11.1 sampai 11.28")
    print("=" * 70)

    # Daftar semua file soal
    prob_files = sorted([
        f for f in os.listdir(".")
        if f.startswith("prob_11_") and f.endswith(".py")
    ])

    print(f"\nDitemukan {len(prob_files)} file soal:")
    for f in prob_files:
        print(f"  - {f}")

    print("\nMulai menjalankan semua soal...")
    print("Catatan: soal dengan plot (11.9, 11.10, 11.12, dll) akan membuka window.")
    print("Tutup window plot untuk melanjutkan ke soal berikutnya.\n")

    results = {}
    for prob_file in prob_files:
        ok = run_problem(prob_file)
        results[prob_file] = ok

    # Ringkasan
    print("\n" + "=" * 70)
    print("  RINGKASAN HASIL")
    print("=" * 70)
    passed = sum(1 for v in results.values() if v)
    failed = sum(1 for v in results.values() if not v)

    for f, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {f}")

    print(f"\n  Total: {passed} PASS, {failed} FAIL dari {len(prob_files)} soal")


if __name__ == "__main__":
    main()
