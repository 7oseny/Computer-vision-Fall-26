"""Run the whole Milestone 2 pipeline in order. Each step resumes: finished runs are skipped.

    python run_all.py            # everything (about 3 to 4 hours on an RTX 3060 Laptop GPU)
    python run_all.py 5 6 7      # only some steps
"""
import importlib
import sys

STEPS = {0: "step0_cache", 1: "step1_classifiers", 2: "step2_search", 3: "step3_semantic",
         4: "step4_instance", 5: "step5_compare_iou", 6: "step6_tables", 7: "step7_figures"}

if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[1:]] or list(STEPS)
    for n in chosen:
        print(f"\n=== step {n}: {STEPS[n]} ===", flush=True)
        importlib.import_module(f"src.{STEPS[n]}").main()
