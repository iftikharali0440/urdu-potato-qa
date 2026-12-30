"""Recomputes the scores and the main tables of the paper from the released files.

Reads the released files and reproduces:
  * the per-question silver and graded scores, recomputed from results/runs_top5.csv,
    data/corpus_chunks_index.csv, data/benchmark.csv and data/graded_qrels.csv,
    and checked against results/scores_silver.csv and results/scores_graded.csv
  * Table 6  - paired permutation tests on nDCG@5 with Holm adjustment (silver and graded labels)
  * Table 7  - answer quality, the R4 vs R3 answer tests and the language-match rates
  * Table 8  - real-farmer nDCG@5 and the informal Roman Urdu R4 vs R3 test
  * Figure 2 - nDCG@5 with graded labels and 95% bootstrap CIs

Run from the repository root:  python code/reproduce_tables.py
Outputs go to results/extra/.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import bootstrap_ci, eval_run, paired_perm_test  # noqa: E402

RES = "results"
OUT = os.path.join(RES, "extra")
os.makedirs(OUT, exist_ok=True)
LANGS = ["english", "urdu", "roman_urdu"]


def holm(pvals):
    """Holm step-down adjustment of a list of p-values."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def ndcg_tests(scores, label):
    rows = []
    for lang in LANGS:
        piv = scores[scores.lang == lang].pivot(index="qid", columns="system", values="ndcg@5")
        # R3 and R4 are identical in English, so only R3 vs R2 and R2 vs R1 are tested there
        pairs = [("R3", "R2"), ("R2", "R1")] if lang == "english" else \
                [("R4", "R3"), ("R3", "R2"), ("R2", "R1"), ("R4", "R2")]
        ps = [paired_perm_test(piv[a], piv[b]) for a, b in pairs]
        for (a, b), p, q in zip(pairs, ps, holm(ps)):
            rows.append({"labels": label, "lang": lang, "comparison": f"{a} vs {b}", "n": len(piv),
                         "mean_diff": round(piv[a].mean() - piv[b].mean(), 3),
                         "p": round(p, 4), "p_holm": round(q, 4)})
    return rows


def recompute_scores():
    """Score the saved top-5 rankings with silver and graded labels and check the saved scores."""
    runs = pd.read_csv(os.path.join(RES, "runs_top5.csv"))
    idx = pd.read_csv(os.path.join("data", "corpus_chunks_index.csv"))
    bench = pd.read_csv(os.path.join("data", "benchmark.csv"))
    qrels = pd.read_csv(os.path.join("data", "graded_qrels.csv")).dropna(subset=["rel"])
    cond_of_q = dict(zip(bench.qid, bench.condition))
    chunk_conds = dict(zip(idx.chunk_id, idx.condition.astype(str).str.split(";")))
    silver_rows, graded_rows = [], []
    # A query with no row in runs_top5.csv returned nothing (e.g. BM25 on Urdu script) and scores 0
    ranked_of = {k: d.sort_values("rank").chunk_id.tolist() for k, d in runs.groupby(["qid", "lang", "system"])}
    for qid in bench.qid:
        for lang in LANGS:
            for system in ["R1", "R2", "R3", "R4"]:
                score_one(qid, lang, system, ranked_of.get((qid, lang, system), []),
                          cond_of_q, chunk_conds, qrels, silver_rows, graded_rows)
    _write_and_check(silver_rows, graded_rows)


def score_one(qid, lang, system, ranked, cond_of_q, chunk_conds, qrels, silver_rows, graded_rows):
    silver = {c: 1 for c, conds in chunk_conds.items() if cond_of_q[qid] in conds}
    silver_rows.append({"qid": qid, "lang": lang, "system": system, **eval_run(ranked, silver)})
    q = qrels[qrels.qid == qid]
    if len(q):
        graded = dict(zip(q.chunk_id, q.rel.astype(int)))
        graded_rows.append({"qid": qid, "lang": lang, "system": system, **eval_run(ranked, graded)})


def _write_and_check(silver_rows, graded_rows):
    for rows, name in [(silver_rows, "scores_silver.csv"), (graded_rows, "scores_graded.csv")]:
        new = pd.DataFrame(rows)
        new.to_csv(os.path.join(OUT, name), index=False)
        old = pd.read_csv(os.path.join(RES, name))
        m = old.merge(new, on=["qid", "lang", "system"], suffixes=("_saved", "_new"))
        diff = (m["ndcg@5_saved"] - m["ndcg@5_new"]).abs().max()
        print(f"{name}: {len(m)} rows recomputed, largest nDCG@5 difference {diff:.2e}")


recompute_scores()

# Table 6
tests = ndcg_tests(pd.read_csv(os.path.join(RES, "scores_silver.csv")), "silver") + \
        ndcg_tests(pd.read_csv(os.path.join(RES, "scores_graded.csv")), "graded")
pd.DataFrame(tests).to_csv(os.path.join(OUT, "table6_tests_holm.csv"), index=False)

# Table 7: answer quality, answer tests and language match
ans = pd.read_csv(os.path.join(RES, "answer_judgements.csv"))
summary = (ans.groupby(["lang", "system"])
              .agg(n=("qid", "size"), mean_correct=("correct_0_2", "mean"),
                   fully_correct=("correct_0_2", lambda s: (s == 2).mean()),
                   supported=("supported_0_1", "mean"))
              .round(3).reset_index())
lm = pd.read_csv(os.path.join(RES, "language_match.csv"))
lm["lang_match"] = lm["lang_match"].astype(str).str.lower().eq("true")
summary = summary.merge(lm.groupby(["lang", "system"]).lang_match.mean().round(3).reset_index(),
                        on=["lang", "system"], how="left")
summary.to_csv(os.path.join(OUT, "table7_answer_quality.csv"), index=False)

ans_tests = []
for lang in ["urdu", "roman_urdu"]:
    d = ans[ans.lang == lang]
    for col in ["correct_0_2", "supported_0_1"]:
        piv = d.pivot(index="qid", columns="system", values=col)
        ans_tests.append({"lang": lang, "score": col, "n": len(piv),
                          "mean_diff_R4_minus_R3": round(piv.R4.mean() - piv.R3.mean(), 3),
                          "p": round(paired_perm_test(piv.R4, piv.R3), 4)})
pd.DataFrame(ans_tests).to_csv(os.path.join(OUT, "answer_tests.csv"), index=False)

# Table 8: real-farmer set
rf = pd.read_csv(os.path.join(RES, "real_farmer_scores_silver.csv"))
rf.groupby(["version", "system"])["ndcg@5"].mean().unstack().round(3) \
  .to_csv(os.path.join(OUT, "table8_real_farmer.csv"))
inf = rf[rf.version == "roman_urdu_informal"].pivot(index="qid", columns="system", values="ndcg@5")
pd.DataFrame([{"version": "roman_urdu_informal", "comparison": "R4 vs R3", "n": len(inf),
               "mean_diff": round(inf.R4.mean() - inf.R3.mean(), 3),
               "p": round(paired_perm_test(inf.R4, inf.R3), 4)}]) \
  .to_csv(os.path.join(OUT, "real_farmer_test.csv"), index=False)

# Figure 2
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = pd.read_csv(os.path.join(RES, "scores_graded.csv"))
    names = {"english": "English", "urdu": "Urdu script", "roman_urdu": "Roman Urdu"}
    colours = {"R1": "#9ca6b2", "R2": "#6a7a8c", "R3": "#3b5a7a", "R4": "#d9822b"}
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    for j, s in enumerate(["R1", "R2", "R3", "R4"]):
        means, lo, hi = [], [], []
        for lang in LANGS:
            v = g[(g.lang == lang) & (g.system == s)]["ndcg@5"].values
            m, a, b = bootstrap_ci(v)
            means.append(m); lo.append(m - a); hi.append(b - m)
        x = np.arange(3) + (j - 1.5) * 0.2
        ax.bar(x, means, 0.2, color=colours[s], label=s)
        ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor="black", capsize=2, lw=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([names[l] for l in LANGS]); ax.set_ylim(0, 0.8)
    ax.set_ylabel("nDCG@5 (graded labels)"); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig2_ndcg_graded.png"))
except ImportError:
    print("matplotlib not installed: Figure 2 skipped")

print("Wrote results to", OUT)
