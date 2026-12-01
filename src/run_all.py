"""Run every step in order:  python src/run_all.py      (or from a step: python src/run_all.py 5)"""
import subprocess
import sys
import time
from pathlib import Path

steps = sorted(Path(__file__).parent.glob("step*.py"))
for step in steps[int(sys.argv[1]) - 1 if len(sys.argv) > 1 else 0:]:
    t0 = time.perf_counter()
    print("===", step.stem, flush=True)
    subprocess.run([sys.executable, str(step)], check=True)
    print(f"    {time.perf_counter() - t0:.0f} s", flush=True)
