"""Step 2: random search on the classifier that won step 1 on VAL.

Seven hyperparameters are drawn at random for each trial (the description asks for at least 5):
  learning rate      log-uniform 1e-5 .. 1e-3   (log scale: 1e-5..1e-4 is as likely as 1e-4..1e-3)
  weight decay       log-uniform 1e-3 .. 0.3
  label smoothing    uniform 0 .. 0.2
  dropout (head)     uniform 0 .. 0.5
  augmentation       uniform 0.25 .. 1.5 (strength of crop / colour jitter)
  frozen stages      one of 0, 1, 2, 3
  batch size         one of 16, 32, 48
Everything else (epoch budget 15, early stopping 4, AdamW, warm-up + cosine schedule) stays as in step 1.
20 trials (limit: 30), all judged on VAL accuracy. The best trial is then evaluated on TEST once.

Output: results/tables/search_trials.csv, results/tables/search_final.csv
"""
import json

import numpy as np
import pandas as pd

from . import config
from .classify import evaluate, train_classifier
from .common import save_json, save_table

N_TRIALS = 20


def sample(rng):
    return dict(lr=float(10 ** rng.uniform(-5, -3)),
                weight_decay=float(10 ** rng.uniform(-3, np.log10(0.3))),
                label_smoothing=float(rng.uniform(0, 0.2)),
                dropout=float(rng.uniform(0, 0.5)),
                aug_strength=float(rng.uniform(0.25, 1.5)),
                frozen_stages=int(rng.choice([0, 1, 2, 3])),
                batch_size=int(rng.choice([16, 32, 48])))


def main():
    trials = pd.read_csv(config.TABLES_DIR / "classifier_trials.csv")
    winner = trials.loc[trials.best_val_acc.idxmax()]
    model_name = winner.model
    print("VAL winner of step 1:", winner.run, model_name, winner.best_val_acc)
    rng = np.random.default_rng(config.SEED)
    rows = []
    for t in range(1, N_TRIALS + 1):
        hp = sample(rng)                                   # drawn even when resuming, so trial t is always the same
        run = f"search_t{t:02d}"
        path = config.LOGS_DIR / f"{run}.json"
        if path.exists():
            log = json.loads(path.read_text())
        else:
            fixed = {k: v for k, v in config.CLS_PROTOCOL.items() if k not in hp}
            log = train_classifier(run, model_name, **hp, **fixed)
        rows.append(dict(trial=t, run=run, **hp, best_val_acc=log["best_val_acc"], best_epoch=log["best_epoch"],
                         train_seconds=round(log["train_seconds"], 1)))
        save_table(rows, "search_trials")
    best = max(rows, key=lambda r: r["best_val_acc"])
    test = evaluate(best["run"], "test")                    # the only TEST evaluation of the search
    np.save(config.PREDS_DIR / "search_best_test_pred.npy", test["pred"])
    save_table([dict(model=model_name, chosen_trial=best["trial"], run=best["run"], val_acc=best["best_val_acc"],
                     test_acc=test["acc"], test_macro_f1=test["macro_f1"],
                     baseline_run=winner.run, baseline_val_acc=winner.best_val_acc)], "search_final")
    save_json(dict(model=model_name, chosen=best), config.LOGS_DIR / "search_choice.json")
    print("chosen", best, "TEST acc", test["acc"], "macro-F1", test["macro_f1"])


if __name__ == "__main__":
    main()
