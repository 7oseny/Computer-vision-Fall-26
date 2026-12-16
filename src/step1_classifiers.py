"""Step 1: fine-tune three ImageNet-pretrained classifiers with one shared protocol.

Everything except the learning rate is the same for the three networks (config.CLS_PROTOCOL):
same augmentation, loss (cross-entropy with label smoothing 0.1), optimiser (AdamW, weight
decay 0.05), epoch budget (15) and early-stopping rule (stop after 4 epochs without a better
VAL accuracy; keep the best epoch). We try 4 learning rates per network (the description
allows at most 8 trials per model) and keep, for each network, the trial with the best
VAL accuracy. TEST is not used here.

Output: results/tables/classifier_trials.csv, logs and checkpoints of every trial.
"""
import pandas as pd

from . import config
from .classify import MODELS, train_classifier
from .common import save_table

LEARNING_RATES = [3e-5, 1e-4, 3e-4, 1e-3]


def main():
    rows = []
    for name in MODELS:
        for t, lr in enumerate(LEARNING_RATES, 1):
            run = f"{name}_t{t}"
            log_path = config.LOGS_DIR / f"{run}.json"
            if log_path.exists():                       # resume: a finished trial is not trained again
                import json
                log = json.loads(log_path.read_text())
            else:
                log = train_classifier(run, name, lr=lr, **config.CLS_PROTOCOL)
            rows.append(dict(model=name, trial=t, run=run, lr=lr, best_val_acc=log["best_val_acc"],
                             best_epoch=log["best_epoch"], epochs_run=len(log["history"]),
                             train_seconds=round(log["train_seconds"], 1)))
            save_table(rows, "classifier_trials")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    best = df.loc[df.groupby("model").best_val_acc.idxmax()]
    print("best trial per model:\n", best[["model", "run", "lr", "best_val_acc"]].to_string(index=False))


if __name__ == "__main__":
    main()
