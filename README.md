# Urdu and Roman Urdu potato disease retrieval (R1–R4)

Data, code and results for the paper *Cross-Lingual Retrieval-Augmented Question Answering for Potato Disease Management in Urdu and Roman Urdu*.

The paper compares four retrieval systems for potato disease questions asked in English, Urdu script and Roman Urdu, searching an English corpus of 460 PubMed abstracts and 14 Wikipedia articles:

| System | Query | Search |
|---|---|---|
| R1 | raw question | BM25 |
| R2 | raw question | BGE-M3 dense retrieval |
| R3 | LLM translation into English (Qwen2.5-7B-Instruct) | hybrid BM25 + BGE-M3 (weighted RRF) + bge-reranker-v2-m3 |
| R4 | Roman Urdu spelling normalisation + glossary-aided translation | same as R3 |

## Contents

| Path | What it is |
|---|---|
| `data/benchmark.csv` / `.xlsx` | 60 questions (12 conditions × 5 types) in parallel English, Urdu script and Roman Urdu |
| `data/real_farmer_questions.csv` / `.xlsx` | 14 questions from one potato farmer (Contributor F1, anonymous, released with consent), in Urdu, formal and informal Roman Urdu, and English |
| `data/expert_check.csv` | Expert ratings of all 60 questions (question correct, Urdu natural, Roman Urdu natural: Yes / Partly / No) |
| `data/graded_qrels.csv` | 707 graded relevance labels (0/1/2) for 24 questions. **AI-assisted, not checked by independent human raters.** |
| `data/corpus_documents.csv` | IDs, titles and conditions of the 474 corpus documents (PubMed IDs and Wikipedia titles; text not redistributed) |
| `data/corpus_chunks_index.csv` | ID, document and condition of each of the 2,064 chunks (no text) |
| `lexicon/roman_urdu_lexicon.py` | Roman Urdu normalisation lexicon (89 standard forms, 360 variants) and potato glossary (136 terms) |
| `code/pipeline.py` | Chunking, BM25, dense retrieval, RRF, reranking, metrics, bootstrap CIs and permutation tests |
| `code/potato_urdu_rag.ipynb` | Kaggle notebook (2 × T4 GPU) that builds the corpus, runs R1–R4 and generates the answers |
| `code/reproduce_tables.py` | Recomputes all scores from the saved rankings and labels, and reproduces the significance tests with Holm adjustment, the answer tests, the language-match rates, the real-farmer results and Figure 2 |
| `code/extra_analysis.py` | Exploratory analyses in the Results and Discussion: wins and losses, scores by question type and condition, the translation check (Chinese output, English names kept), answer cut-offs, repetition and Qwen token counts |
| `results/runs_top5.csv` | Top-5 chunk IDs returned by each system for every query (a query with no row returned nothing) |
| `results/symptom_answer_check.csv` | The 60 rated answers to symptom questions: condition named first (AI reading) and whether the answer is understandable (expert, Yes/No) |
| `results/language_match.csv` | Automatic language check for all 360 generated answers |
| `results/` (other files) | Per-question scores, summary tables and tests (silver and graded labels), R3/R4 query translations, answer judgements (AI-assisted, blind) and real-farmer scores |
| `figures/` | System diagram and nDCG@5 chart |

## Reproducing the tables

From the repository root, with Python 3, numpy, pandas and matplotlib installed:

```
python code/reproduce_tables.py
python code/extra_analysis.py . [qwen.tiktoken]
```

`reproduce_tables.py` recomputes the silver and graded scores from `results/runs_top5.csv`, checks them against the saved score files, and writes the test tables and Figure 2 to `results/extra/`. `extra_analysis.py` prints the numbers of the further analyses and writes `extra_translation_check.csv` and `extra_answer_check.csv` to the current folder; the token counts need the Qwen vocabulary file (in the `dashscope` 1.20.14 package, `dashscope/resources/qwen.tiktoken`) and are skipped without it. Neither script needs a GPU or the corpus text.

## Rebuilding the corpus

The corpus is collected by the notebook from the NCBI E-utilities (query per condition: `potato[tiab] AND (condition terms) AND hasabstract AND english[lang]`, up to 40 abstracts each) and the English Wikipedia API. PubMed abstracts are not included here because their copyright belongs to the publishers; `data/corpus_documents.csv` lists the PMIDs used (`doc_id` = `PMID…`). Search results can change over time, so a rebuilt corpus may differ slightly.

## Main results (nDCG@5)

| Labels | Language | R1 | R2 | R3 | R4 |
|---|---|---|---|---|---|
| Silver, 60 questions | English | 0.685 | 0.771 | 0.807 | 0.807 |
| | Urdu script | 0.000 | 0.409 | 0.338 | 0.744 |
| | Roman Urdu | 0.533 | 0.573 | 0.612 | 0.768 |
| Graded, 24 questions | English | 0.491 | 0.434 | 0.583 | 0.583 |
| | Urdu script | 0.000 | 0.233 | 0.249 | 0.518 |
| | Roman Urdu | 0.262 | 0.269 | 0.376 | 0.514 |

## Notes and limitations

- Benchmark questions were drafted and translated with AI assistance (Claude Opus 5.5, Gemini); all 60 were checked by a domain expert (Dr. Sahar Sadaqat, a co-author), see `data/expert_check.csv`.
- Some lexicon variants and glossary terms were added after seeing the benchmark wording, and some informal spellings also found in the real-farmer messages were added before that set was evaluated.
- Graded labels and answer scores were assigned with AI assistance. A check of the 60 answers to symptom questions found that several answers rated fully correct name the wrong condition, so the answer correctness scores for Urdu script and Roman Urdu are probably too high.

## Licence

Code (`code/`, `lexicon/`): MIT licence (see `LICENSE`).
Data and results (`data/`, `results/`, `figures/`): CC BY 4.0 (see `LICENSE-DATA`). Wikipedia titles are from English Wikipedia (CC BY-SA 4.0).
