"""Quick batch test for non-plot problems."""
import subprocess
import sys

files = [
    'prob_11_01.py', 'prob_11_02.py', 'prob_11_03.py', 'prob_11_04.py',
    'prob_11_05.py', 'prob_11_06.py', 'prob_11_07.py', 'prob_11_11.py',
    'prob_11_15.py', 'prob_11_16.py', 'prob_11_18.py', 'prob_11_19.py',
    'prob_11_20.py', 'prob_11_21.py', 'prob_11_22.py', 'prob_11_24.py',
    'prob_11_25.py', 'prob_11_26.py',
]

results = {}
for f in files:
    r = subprocess.run(
        [sys.executable, '-X', 'utf8', f],
        capture_output=True, text=True,
        encoding='utf-8', errors='replace', timeout=30
    )
    ok = r.returncode == 0
    results[f] = ok
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {f}")
    if not ok:
        lines = r.stderr.strip().split('\n')
        print("  ERROR:", lines[-1][:200] if lines else "unknown")

passed = sum(v for v in results.values())
print(f"\n{passed}/{len(results)} tests passed")
