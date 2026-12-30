"""Extra analyses for the Results and Discussion (exploratory, not planned before the experiments).

Usage:  python extra_analysis.py REPO [qwen.tiktoken]
  REPO            folder of the urdu-potato-qa repository (uses data/ and results/ only)
  qwen.tiktoken   optional Qwen vocabulary file (in the dashscope 1.20.14 package, dashscope/resources/);
                  without it, the token counts are skipped
Prints every number that the paper takes from these analyses and writes
extra_translation_check.csv and extra_answer_check.csv to the current folder.
"""
import base64, re, sys, unicodedata
from functools import lru_cache
import numpy as np, pandas as pd

repo = sys.argv[1]; vocab = sys.argv[2] if len(sys.argv) > 2 else None
sil = pd.read_csv(f"{repo}/results/scores_silver.csv"); gra = pd.read_csv(f"{repo}/results/scores_graded.csv")
ans = pd.read_csv(f"{repo}/results/answer_judgements.csv"); far = pd.read_csv(f"{repo}/results/real_farmer_scores_silver.csv")
ben = pd.read_csv(f"{repo}/data/benchmark.csv"); tra = pd.read_csv(f"{repo}/results/translations_benchmark.csv")
TYPES = ["symptom", "cause", "spread", "management", "prevention"]; TWO = ["urdu", "roman_urdu"]

def perm(a, b, n=10000, seed=0):
    """Same paired sign-flip test as code/pipeline.py."""
    d = np.asarray(a, float) - np.asarray(b, float); rng = np.random.default_rng(seed)
    flips = rng.choice([-1, 1], (n, len(d)))
    return d.mean(), ((np.abs((flips * d).mean(1)) >= abs(d.mean())).sum() + 1) / (n + 1)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[i])); out[i] = run
    return out

P = sil.pivot_table(index="qid", columns=["lang", "system"], values="ndcg@5")
G = gra.pivot_table(index="qid", columns=["lang", "system"], values="ndcg@5")

print("== 1. Holm check of Table 7")
for name, D in (("silver", P), ("graded", G)):
    for l in ["english"] + TWO:
        pairs = [("R3", "R2"), ("R2", "R1")] if l == "english" else [("R4", "R3"), ("R3", "R2"), ("R2", "R1"), ("R4", "R2")]
        r = [perm(D[l][a], D[l][b]) for a, b in pairs]
        for (a, b), (d, p), h in zip(pairs, r, holm([x[1] for x in r])): print(f"  {name:6} {l:10} {a} vs {b}  {d:+.3f}  p={p:.4f}  Holm={h:.4f}")

print("== 2. Wins, ties and losses of R4 against R3")
for name, D in (("silver", P), ("graded", G)):
    for l in TWO:
        d = D[l]["R4"] - D[l]["R3"]; print(f"  {name:6} {l:10} better {(d > 1e-9).sum()}, same {(d.abs() <= 1e-9).sum()}, worse {(d < -1e-9).sum()}")

print("== 3. nDCG@5 by question type")
qt = ben.set_index("qid").qtype
for name, D, types in (("silver", P, TYPES), ("graded", G, ["symptom", "management"])):
    for l, s in [(l, s) for l in ["english"] + TWO for s in ("R1", "R2", "R3", "R4")]:
        x = D[l][s]; print(f"  {name:6} {l:10} {s} ", "  ".join(f"{t} {x[qt.reindex(x.index) == t].mean():.3f}" for t in types))
x = P["english"]["R3"]; print(f"  English R3, four named types together: {x[qt.reindex(x.index) != 'symptom'].mean():.3f}")
for l in TWO:
    for t in ("symptom", "management"):
        ids = [q for q in G.index if qt[q] == t]; print(f"  graded {l} {t}: R4-R3 %+.3f p=%.4f" % perm(G[l]["R4"][ids], G[l]["R3"][ids]))

print("== 4. Translation check")
CJK = re.compile(r"[\u3400-\u9fff]")
NAME = {"late_blight": r"late[- ]blight", "early_blight": r"early[- ]blight", "dry_rot": r"dry[- ]rot",
        "black_scurf": r"black scurf|stem canker|rhizoctonia", "common_scab": r"common scab", "blackleg": r"black ?leg",
        "bacterial_wilt": r"bacterial wilt|brown rot", "pvy": r"potato virus y|\bpvy\b", "plrv": r"leaf ?-?roll",
        "cyst_nematode": r"cyst nematode", "tuber_moth": r"tuber moth", "aphid_vector": r"aphid"}

def out_language(t):
    letters = [c for c in t if c.isalpha()]; c = sum(bool(CJK.match(x)) for x in letters)
    return "english" if c == 0 else ("chinese" if c / len(letters) >= 0.20 else "mixed")

T = tra[tra.lang.isin(TWO)].merge(ben[["qid", "condition", "qtype"]], on="qid")
named = T.qtype != "symptom"
has = lambda col: [bool(re.search(NAME[c], t, re.I)) if n else None for t, c, n in zip(T[col], T.condition, named)]
T["query_has_english_name"] = has("query")
for s in ("R3", "R4"): T[f"{s}_output"] = T[f"{s}_translation"].map(out_language); T[f"{s}_name_kept"] = has(f"{s}_translation")
T.to_csv("extra_translation_check.csv", index=False, encoding="utf-8-sig")
for l in TWO:
    t = T[T.lang == l]; n = t[t.qtype != "symptom"]
    print(f"  {l}: output", {s: t[f"{s}_output"].value_counts().to_dict() for s in ("R3", "R4")},
          f"| of {len(n)} named questions: English name in the question {int(n.query_has_english_name.sum())}, kept by R3 {int(n.R3_name_kept.sum())}, by R4 {int(n.R4_name_kept.sum())}")
    loc = n[n.condition.isin(["late_blight", "early_blight", "aphid_vector"])]
    print(f"     late blight, early blight and aphids: {len(loc)} questions, kept by R3 {int(loc.R3_name_kept.sum())}, by R4 {int(loc.R4_name_kept.sum())}")

def row(D, l, ids, tag):
    ids = [q for q in ids if q in D.index]; m = D.loc[ids, l]; e = D.loc[ids, "english"]["R3"].mean()
    d, p = perm(m["R4"], m["R3"]); d2, p2 = perm(m["R3"], m["R2"])
    print(f"  {tag:62} n={len(ids):2}  R1 {m['R1'].mean():.3f}  R2 {m['R2'].mean():.3f}  R3 {m['R3'].mean():.3f}  R4 {m['R4'].mean():.3f}  English {e:.3f} | R4-R3 {d:+.3f} p={p:.4f} | R3-R2 {d2:+.3f} p={p2:.4f}")

for name, D in (("silver", P), ("graded", G)):
    for l in TWO:
        t = T[T.lang == l].set_index("qid"); n = t[t.qtype != "symptom"]; k3 = n.R3_name_kept.astype(bool); k4 = n.R4_name_kept.astype(bool)
        for tag, sel in (("name lost by R3, kept by R4", ~k3 & k4), ("name kept by both", k3 & k4), ("name kept by R3, lost by R4", k3 & ~k4), ("name lost by both", ~k3 & ~k4)):
            ids = list(n.index[sel]); 
            if len([q for q in ids if q in D.index]) > 1: row(D, l, ids, f"{name} {l}: {tag}")
        row(D, l, list(t.index[t.qtype == "symptom"]), f"{name} {l}: symptom questions, no name")
        row(D, l, list(t.index[t.R3_output != "english"]), f"{name} {l}: R3 output has Chinese") if (t.R3_output.reindex(D.index) != "english").sum() > 1 else None
        row(D, l, list(t.index[t.R3_output == "english"]), f"{name} {l}: R3 output in English")
r = T[T.lang == "roman_urdu"].set_index("qid"); en = r.query_has_english_name.fillna(False).astype(bool)
row(P, "roman_urdu", list(r.index[en]), "silver roman_urdu: question has the English name"); row(P, "roman_urdu", list(r.index[~en]), "silver roman_urdu: question has no English name")

print("== 4b. By condition, against the glossary")
import ast
lex = open(f"{repo}/lexicon/roman_urdu_lexicon.py", encoding="utf8").read()
gloss = ast.literal_eval(re.search(r"GLOSSARY = (\{.*?\n\})", lex, re.S).group(1))
urdu_values = " | ".join(v for k, v in gloss.items() if re.search(r"[\u0600-\u06ff]", k)); print("  glossary terms:", len(gloss), "| in Urdu script:", sum(bool(re.search(r"[\u0600-\u06ff]", k)) for k in gloss))
cond = ben.set_index("qid").condition
for c in sorted(NAME):
    ids = list(cond.index[cond == c]); listed = bool(re.search(NAME[c], urdu_values, re.I))
    print(f"  {c:15} in the Urdu-script glossary: {str(listed):5}  Urdu script R3 {P.loc[ids, 'urdu']['R3'].mean():.2f} -> R4 {P.loc[ids, 'urdu']['R4'].mean():.2f}   Roman Urdu R3 {P.loc[ids, 'roman_urdu']['R3'].mean():.2f} -> R4 {P.loc[ids, 'roman_urdu']['R4'].mean():.2f}")

print("== 5. Answers")
def looped(t, k=6):
    w = re.findall(r"\w+", t)
    for n in range(1, 6):
        for s in range(n):
            run = 1
            for i in range(s + n, len(w) - n + 1, n):
                run = run + 1 if w[i:i + n] == w[i - n:i] else 1
                if run >= k: return True
    return False

def cut_off(t):
    t = re.sub(r"(\s*\[[^\[\]]{1,12}\][,.;\u06d4]?)+$", ".", t.rstrip())      # closing citations count as an end
    return t[-1] not in ".!?:)\u06d4\u061f\u3002"

def script(t):
    L = [c for c in t if c.isalpha()]; share = lambda rx: sum(bool(re.match(rx, c)) for c in L) / max(1, len(L))
    return "urdu script" if share(r"[\u0600-\u06ff]") > .5 else ("chinese" if share(r"[\u3400-\u9fff]") > .2 else "latin")

A = ans.copy(); A["script"] = A.answer.map(script); A["cut_off"] = A.answer.map(cut_off); A["looped"] = A.answer.map(looped)
MARK = {"hai","hain","ka","ki","ke","ko","mein","se","aur","kya","nahi","karein","kar","ye","yeh","jo","par"}      # as in code/pipeline.py
A["reads_as"] = [("urdu script" if s == "urdu script" else "chinese" if s == "chinese" else "roman urdu" if len(set(re.findall(r"\w+", t.lower())) & MARK) >= 2 else "english") for t, s in zip(A.answer, A.script)]
if vocab:
    ranks = {base64.b64decode(a): int(b) for a, b in (l.split() for l in open(vocab, "rb").read().splitlines() if l)}
    @lru_cache(maxsize=None)
    def bpe(b):
        p = [bytes([x]) for x in b]
        while len(p) > 1:
            c = [(ranks.get(p[i] + p[i + 1], 1 << 60), i) for i in range(len(p) - 1)]; k, i = min(c)
            if k == 1 << 60: break
            p[i:i + 2] = [p[i] + p[i + 1]]
        return len(p)
    def pieces(t):      # the Qwen split rule, written with Unicode categories
        cat = [unicodedata.category(c)[0] for c in t]; i, n, out = 0, len(t), []
        while i < n:
            m = re.match(r"'(?:s|t|re|ve|m|ll|d)", t[i:], re.I)
            if m: j = i + m.end()
            elif cat[i] == "L" or (i + 1 < n and cat[i] != "N" and t[i] not in "\r\n" and cat[i + 1] == "L"):
                j = i + (cat[i] != "L")
                while j < n and cat[j] == "L": j += 1
            elif cat[i] == "N": j = i + 1
            else:
                s = j = i + (t[i] == " ")
                while j < n and not t[j].isspace() and cat[j] not in "LN": j += 1
                if j > s:
                    while j < n and t[j] in "\r\n": j += 1
                else:
                    j = i
                    while j < n and t[j].isspace(): j += 1
                    nl = [k for k in range(i, j) if t[k] in "\r\n"]
                    if nl: j = nl[-1] + 1
                    elif j < n and j - i > 1: j -= 1
            out.append(t[i:max(j, i + 1)]); i = max(j, i + 1)
        return out
    ntok = lambda t: sum(bpe(p.encode("utf8")) for p in pieces(unicodedata.normalize("NFC", t)))
    A["qwen_tokens"] = A.answer.map(ntok)
    print("  mean tokens per question:", {l: round(ben[l].map(ntok).mean(), 1) for l in ["english"] + TWO})
    c = A[A.cut_off].qwen_tokens; print(f"  tokens of the cut-off answers: {c.min()} to {c.max()}; longest answer that was not cut off: {A[~A.cut_off].qwen_tokens.max()}")
U = A.script == "urdu script"
print(f"  answers in Urdu script {U.sum()}, cut off {(U & A.cut_off).sum()}, looped {(U & A.looped).sum()} | other answers {(~U).sum()}, cut off {(~U & A.cut_off).sum()}, looped {(~U & A.looped).sum()}")
print(A.groupby(["lang", "system"])[["cut_off", "looped"]].sum().to_string()); print(A.groupby(["lang", "system"]).reads_as.value_counts().unstack(fill_value=0).to_string())
A.drop(columns=["answer"]).to_csv("extra_answer_check.csv", index=False, encoding="utf-8-sig")
M = A.merge(gra[["qid", "lang", "system", "hit@5"]], on=["qid", "lang", "system"])
for (l, s), d in M.groupby(["lang", "system"]): h = d[d["hit@5"] == 1]; print(f"  {l} {s}: relevant passage for {len(h)} of {len(d)} questions; fully correct in {(h.correct_0_2 == 2).sum()} of these, {(d.correct_0_2 == 2).sum()} in all")
C = ans.pivot_table(index="qid", columns=["lang", "system"], values="correct_0_2"); Q = ans.pivot_table(index="qid", columns=["lang", "system"], values="supported_0_1")
for l in TWO: print(f"  {l} R4-R3: correctness %+.3f p=%.4f" % perm(C[l]["R4"], C[l]["R3"]), "| support %+.3f p=%.4f" % perm(Q[l]["R4"], Q[l]["R3"]))

print("  fully correct (2 points) and supported answers by question type, out of 12 each:")
z = ans.assign(qtype=ans.qid.map(qt), full=ans.correct_0_2 == 2, supported=ans.supported_0_1 == 1)
print(z.groupby(["lang", "system", "qtype"])[["full", "supported"]].sum().to_string())
print("== 5b. BGE-M3 (R2) in Roman Urdu against Urdu script")
for name, D in (("silver", P), ("graded", G)): print(f"  {name}: %+.3f p=%.4f" % perm(D["roman_urdu"]["R2"], D["urdu"]["R2"]))

print("== 6. Real-farmer set (7 scored questions)")
F = far.pivot_table(index="qid", columns=["version", "system"], values="ndcg@5"); H = far.pivot_table(index="version", columns="system", values="hit@5")
for v in ("urdu", "roman_urdu_formal", "roman_urdu_informal"): print(f"  {v}: R4-R3 %+.3f p=%.4f" % perm(F[v]["R4"], F[v]["R3"]), "| hits R3", round(7 * H.loc[v, "R3"]), "R4", round(7 * H.loc[v, "R4"]), "of 7")
