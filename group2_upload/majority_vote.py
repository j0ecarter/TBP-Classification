# majority_vote.py
"""Group 2 (EMG classification): majority-vote smoothing of window predictions.

Problem: with class_weight="balanced", 25 to 50% of true-rest windows are predicted as a
movement (the hand would move on its own). Idea (agreed with Joe, 1 Dec): only act on what
MOST of the last N windows say, so one-off wrong windows get outvoted.

How it works:
  1. Refit each model on train reps 1,2,4,6 with the C/gamma that run_all.py already picked
     (read from results/within_subject.csv, so no re-tuning and no test peeking).
  2. Predict every test window (reps 3,5), in time order.
  3. Smooth: output at window i = most common prediction among windows i-N+1 .. i
     (causal: only past windows, like the real hand). Tie -> the most recent of the tied classes.
     The vote restarts wherever the test data has a time gap (a removed train rep).
  4. Score the smoothed predictions with the same metrics as evaluate.py, for N = 1 (no
     smoothing, should match run_all.py exactly), 3, 5, 7, 9.

Cost: windows arrive every 50 ms. To switch to a new gesture, it needs N//2 + 1 votes,
so the output switches N//2 windows later than raw: added delay = (N//2) * 50 ms
(N=3: 50 ms, N=5: 100 ms, N=7: 150 ms, N=9: 200 ms).

Extra metric: false_triggers_per_min = how many times per minute of true rest the output
jumps from rest into a movement (each jump = one twitch of the hand).

Outputs:
  results/majority_vote.csv          one row per subject x exercise x model x class_weight x N
  results/majority_vote_summary.md   mean over S1..S5
  figures/fig5_majority_vote.png     metrics vs N (class_weight balanced; dashed = SVM unweighted, N=1)
  figures/confusion_matrices/cm_S*_E*_svm_balanced_vote5.png

Usage:
  python majority_vote.py            # S1..S5 x E1/E2/E3, logreg + SVM, none + balanced
  python majority_vote.py --quick    # S1 E1 only (about a minute)
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from evaluate import REST, save_confusion_matrix
from load_data import load_csv
from models import make_logreg, make_svm

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "figures"
TRAIN_REPS, TEST_REPS = (1, 2, 4, 6), (3, 5)   # same split as load_data.split_by_rep
STEP_MS = 50                                   # new window every 50 ms
VOTES = [1, 3, 5, 7, 9]
MAKERS = {"logreg": make_logreg, "svm": make_svm}
CLASS_WEIGHTS = {"none": None, "balanced": "balanced"}


def majority_vote(pred, n, seg):
    """Causal majority vote over the last n predictions, restarting at each new segment.

    pred: raw predictions in time order. seg: segment id per window (changes at time gaps).
    """
    out = np.empty_like(pred)
    start = 0
    for i in range(len(pred)):
        if i > 0 and seg[i] != seg[i - 1]:
            start = i                              # time gap: forget the old votes
        window = pred[max(start, i - n + 1):i + 1]
        counts = Counter(window.tolist())
        top = max(counts.values())
        tied = {c for c, k in counts.items() if k == top}
        for c in window[::-1]:                     # most recent of the tied classes wins
            if c in tied:
                out[i] = c
                break
    return out


def false_triggers_per_min(y_true, y_pred, seg):
    """Rest -> movement jumps in the output while the person is really at rest, per minute of rest."""
    moving = y_pred != REST
    new_seg = np.r_[True, seg[1:] != seg[:-1]]
    was_rest = np.r_[True, ~moving[:-1]] | new_seg
    jumps = moving & was_rest & (y_true == REST)
    rest_minutes = np.sum(y_true == REST) * STEP_MS / 1000 / 60
    return jumps.sum() / rest_minutes


def score(y_true, y_pred, seg):
    """Same metrics as evaluate.evaluate(), but on predictions we already have."""
    is_rest = y_true == REST
    return {
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "rest_false_activation": float(np.mean(y_pred[is_rest] != REST)),
        "move_missed_as_rest": float(np.mean(y_pred[~is_rest] == REST)),
        "false_triggers_per_min": false_triggers_per_min(y_true, y_pred, seg),
    }


def tuned_params(within, s, e, model, cw_name):
    """C (and gamma) that run_all.py chose for this run, by CV on training reps only."""
    row = within[(within.subject == s) & (within.exercise == e)
                 & (within.model == model) & (within.class_weight == cw_name)]
    if row.empty:
        raise SystemExit(f"S{s} E{e} {model} {cw_name} not in within_subject.csv: run run_all.py first")
    row = row.iloc[0]
    params = {"C": float(row.best_C)}
    if model == "svm":
        g = str(row.best_gamma)
        params["gamma"] = g if g == "scale" else float(g)
    return params, row.balanced_acc


def run(subjects, exercises, models, class_weights, votes):
    within = pd.read_csv(RES / "within_subject.csv")
    rows, worst_match = [], 0.0
    for e in exercises:
        for s in subjects:
            X, y, rep = load_csv(s, e)
            train_idx = np.flatnonzero(np.isin(rep, TRAIN_REPS))
            test_idx = np.flatnonzero(np.isin(rep, TEST_REPS))   # still in time order
            seg = np.r_[0, np.cumsum(np.diff(test_idx) != 1)]    # new segment after each gap
            X_tr, y_tr, X_te, y_te = X[train_idx], y[train_idx], X[test_idx], y[test_idx]
            for m in models:
                for cw_name in class_weights:
                    params, run_all_bal = tuned_params(within, s, e, m, cw_name)
                    t0 = time.perf_counter()
                    raw = MAKERS[m](class_weight=CLASS_WEIGHTS[cw_name], **params).fit(X_tr, y_tr).predict(X_te)
                    fit_s = time.perf_counter() - t0
                    for n in votes:
                        y_s = raw if n == 1 else majority_vote(raw, n, seg)
                        r = score(y_te, y_s, seg)
                        if n == 1:
                            worst_match = max(worst_match, abs(r["balanced_acc"] - run_all_bal))
                        rows.append({"subject": s, "exercise": e, "model": m, "class_weight": cw_name,
                                     "n_votes": n, "added_delay_ms": (n // 2) * STEP_MS, **r})
                        if m == "svm" and cw_name == "balanced" and n == 5:
                            save_confusion_matrix(
                                y_te, y_s, FIG / "confusion_matrices" / f"cm_S{s}_E{e}_svm_balanced_vote5.png",
                                title=f"S{s} E{e} SVM balanced, majority vote N=5 (bal acc {r['balanced_acc']:.3f})")
                    shown = [x for x in rows[-len(votes):] if x["n_votes"] in (1, 5)]
                    print(f"S{s} E{e} {m:>6} {cw_name:>8} ({fit_s:4.0f} s)  "
                          + "  ".join(f"N={x['n_votes']}: bal {x['balanced_acc']:.3f} "
                                      f"rest-false {x['rest_false_activation']:.3f}" for x in shown))
    print(f"\ncheck: N=1 vs run_all.py balanced acc, largest difference = {worst_match:.4f} (should be ~0)")
    return pd.DataFrame(rows)


def summarise(df, out_md):
    metrics = ["balanced_acc", "macro_f1", "rest_false_activation", "move_missed_as_rest", "false_triggers_per_min"]
    t = df.groupby(["exercise", "model", "class_weight", "n_votes", "added_delay_ms"])[metrics].mean().reset_index()
    lines = ["| Ex | Model | class_weight | N | Added delay | Balanced acc | Macro F1 | Rest false-act | Move->rest | False triggers/min |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| E{r.exercise} | {r.model} | {r.class_weight} | {r.n_votes} | {r.added_delay_ms} ms "
                     f"| {r.balanced_acc:.1%} | {r.macro_f1:.1%} | {r.rest_false_activation:.1%} "
                     f"| {r.move_missed_as_rest:.1%} | {r.false_triggers_per_min:.1f} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def figure(df, out_png):
    import matplotlib.pyplot as plt
    from make_figures import COLORS, NAMES, TEXT_2, pct   # same colours and style as fig1 to fig4

    # Mean over subjects and exercises for each (model, class_weight, N)
    g = df.groupby(["model", "class_weight", "n_votes"]).mean(numeric_only=True).reset_index()
    panels = [("balanced_acc", "Balanced accuracy (higher = better)", True),
              ("rest_false_activation", "Rest windows that trigger a movement", True),
              ("move_missed_as_rest", "Movement windows missed as rest", True),
              ("false_triggers_per_min", "False triggers per minute of rest", False)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for ax, (col, title, is_pct) in zip(axes.flat, panels):
        for m in ["logreg", "svm"]:
            d = g[(g.model == m) & (g.class_weight == "balanced")]
            if d.empty:
                continue
            ax.plot(d.n_votes, d[col], color=COLORS[m], lw=2, marker="o", ms=6,
                    label=f"{NAMES[m]}, balanced")
        ref = g[(g.model == "svm") & (g.class_weight == "none") & (g.n_votes == 1)]
        if not ref.empty:
            ax.axhline(ref[col].iloc[0], color=TEXT_2, lw=1.2, ls="--", label="RBF SVM, unweighted, no voting")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xticks(sorted(g.n_votes.unique()))
        ax.set_xticklabels([f"{n}\n+{(n // 2) * STEP_MS} ms" for n in sorted(g.n_votes.unique())])
        ax.set_ylim(bottom=0)
        if is_pct:
            pct(ax)
    for ax in axes[1]:
        ax.set_xlabel("Windows in the vote (N) and added delay")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    n_runs = df.groupby(["subject", "exercise"]).ngroups
    fig.suptitle(f"Majority-vote smoothing (mean of {n_runs} subject-exercise runs)", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_png)
    plt.close(fig)
    print(f"saved {out_png}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="S1 E1 only")
    p.add_argument("--models", nargs="+", default=["logreg", "svm"], choices=list(MAKERS))
    p.add_argument("--class-weights", nargs="+", default=["none", "balanced"], choices=list(CLASS_WEIGHTS))
    p.add_argument("--votes", nargs="+", type=int, default=VOTES)
    args = p.parse_args()

    subjects, exercises = ([1], [1]) if args.quick else ([1, 2, 3, 4, 5], [1, 2, 3])
    votes = sorted(set([1] + args.votes))          # always include N=1 as the baseline
    tag = "_quick" if args.quick else ""
    t0 = time.perf_counter()
    df = run(subjects, exercises, args.models, args.class_weights, votes)
    df.to_csv(RES / f"majority_vote{tag}.csv", index=False)
    print()
    summarise(df, RES / f"majority_vote_summary{tag}.md")
    figure(df, FIG / f"fig5_majority_vote{tag}.png")
    print(f"\ndone in {(time.perf_counter() - t0) / 60:.1f} min")
