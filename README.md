# KYC & EU AI Act Compliance Auditor (PySpark + Word2Vec + Pure-NumPy Serving)

[![CI](https://github.com/elenaescribano-pixel/kyc-adverse-media-search/actions/workflows/ci.yml/badge.svg)](https://github.com/elenaescribano-pixel/kyc-adverse-media-search/actions/workflows/ci.yml)

**Live Demo:** [kyc-adverse-media-search.streamlit.app](https://kyc-adverse-media-search.streamlit.app/)

## Product Demo

[![Watch 80s Product Demo: KYC & EU AI Act Compliance Auditor](docs/demo_preview.png)](https://github.com/elenaescribano-pixel/kyc-adverse-media-search/releases/download/demo-v1/kyc_eu_ai_act_demo.mp4)

[Watch full 80s HD demo (MP4)](https://github.com/elenaescribano-pixel/kyc-adverse-media-search/releases/download/demo-v1/kyc_eu_ai_act_demo.mp4) | [Live Streamlit Demo](https://kyc-adverse-media-search.streamlit.app/)

A production-structured, auditable compliance tool for **Know Your Customer (KYC) adverse media screening** during corporate client onboarding, with **paragraph-level citations**, a **deterministic KYC + EU AI Act (Regulation (EU) 2024/1689) risk traffic light**, and an **exportable SHA-256 audit trail** with mandatory analyst sign-off.

The architecture decouples **offline distributed training** (Apache Spark MLlib Skip-gram Word2Vec, with a deterministic `gensim` fallback for local CI) from **lightweight online serving** (precomputed L2-normalized `numpy` vectors with zero Spark or Java runtime overhead).

- **Full-corpus PySpark notebook (12,830 deduplicated DOJ press releases, 2009-2018):** 86% to 100% `precision@50` and 6.4x to 41.4x lift over random selection (keyword-substring relevance protocol).
- **Runnable repository benchmark (120 deduplicated DOJ-format sample articles):** 0.975 macro `Precision@10` (DOJ topic metadata), 1.000 MRR, 0.976 `nDCG@10`, 0.050 ms p50 query latency, and $0.00/query on free-tier CPU hosting.
- **Compliance-first guardrails:** Mandatory human-review banner, explicit acquittal/negation cue detection, and separation from deterministic sanctions-list matching.
- **Auditability layer:** Every hit shows its top 1 to 2 evidence paragraphs with stable IDs (`doc_id#P01`), each paragraph is labelled as risk evidence or acquittal/negation, every search gets an explainable RED / AMBER / GREEN decision with a rule trace, and every analyst decision is logged with query and index SHA-256 fingerprints and exportable as JSON or CSV.

---

## Business Problem & Compliance Risk

When onboarding a corporate client, compliance analysts cross-check corporate registry records, beneficial ownership structures, sanctions screening hits, and **adverse media** against internal KYC/AML policies. Adverse media screening is one of the most text-heavy bottlenecks in corporate onboarding, and misses carry severe regulatory risk:

- **False negatives (regulatory exposure):** Missing a money-laundering, FCPA bribery, or OFAC sanctions press release can cause a high-risk entity to be onboarded as low risk.
- **False positives & analyst fatigue:** Naive keyword search returns hundreds of noisy hits (including acquittals, unrelated civil disputes, and duplicate press releases), driving review times up to 3 to 4 hours per corporate file.
- **Data privacy constraints:** Corporate KYC files contain sensitive PII and ownership records, requiring private/VPC deployment rather than public consumer chatbots.

---

## My Role & Key Decisions

Individual project by Elena Escribano Arranz, built on top of my original PySpark Word2Vec notebook on U.S. DOJ press releases. I designed the compliance workflow, implemented the modular `src/kyc_search` package, the evaluation harness, the Streamlit app, the test suite and the CI workflow, and deployed the public demo.

Key decisions:

1. **Separate offline training from online serving.** Training and ablation run in PySpark MLlib (with a deterministic `gensim` fallback), while serving uses only precomputed L2-normalized `numpy` vectors. The public demo therefore needs no Spark, Java or `gensim` runtime and starts from a committed index.
2. **Keep risk decisions deterministic and explainable.** The RED / AMBER / GREEN traffic light is a rule engine with a visible rule trace, not an LLM output, so a compliance reviewer can audit exactly why a search was flagged.
3. **Design for auditability, not only retrieval.** Paragraph-level citations (`doc_id#P01`), acquittal/negation labels, mandatory analyst disposition with rationale, and SHA-256 fingerprints of the query and index make every decision traceable and exportable.
4. **Measure hyperparameters instead of trusting defaults.** A controlled 7-configuration Word2Vec ablation selected `vectorSize=100, windowSize=3, minCount=3, maxIter=5` on topic-metadata `nDCG@10`.
5. **Report evaluations honestly and separately.** Full-corpus PySpark results (keyword-substring proxy) and the runnable 120-article benchmark (DOJ topic metadata) are kept in separate tables, and modeled analyst ROI is labelled as modeled, not measured.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Training & Indexing (PySpark MLlib / gensim fallback)"]
        A["DOJ Press Releases (JSONL)"] --> B["Cleaning, Title Normalization & Deduplication"]
        B --> C["RegexTokenizer + English & DOJ Stopword Removal"]
        C --> D["Skip-gram Word2Vec Training & Hyperparameter Ablation"]
        D --> E["Export L2-Normalized numpy Index (.npy + metadata.json)"]
    end

    subgraph Online["Online Serving (Streamlit UI, Zero Spark/JVM/gensim)"]
        F["Compliance Analyst Query / Typology Preset"] --> G["Tokenize & Embed Query Vector"]
        E --> H["Cosine Similarity Dot Product (p50: 0.05 ms)"]
        G --> H
        H --> I["Topic Filter + Ranked Hits"]
        I --> P["Paragraph Citations (doc_id#P02): Word2Vec + lexical overlap, acquittal/negation flag"]
        P --> T["Deterministic KYC + EU AI Act Traffic Light (RED / AMBER / GREEN + rule trace)"]
        T --> S["Mandatory Analyst Sign-off (Escalate EDD / Clear / Request Ownership Docs)"]
        S --> L["SHA-256 Audit Trail (query + index fingerprints), JSON / CSV export"]
    end

    E -. "SHA-256 index provenance" .-> L

    subgraph Controls["Parallel Deterministic Controls"]
        K["Exact Sanctions List Engine (OFAC / EU / UN)"] --> S
    end
```


---

## Auditability Layer: Citations, Traffic Light, EU AI Act Mapping, Audit Trail

### 1. Verifiable Paragraph-Level Citations (`src/kyc_search/citations.py`)
- Each indexed press release body is split into stable spans with IDs `doc_id#P01`, `doc_id#P02`, and so on. When a release is a single text block (all 120 sample articles are), the splitter falls back to groups of two consecutive sentences, keeping abbreviations such as `U.S.` intact. Character offsets are stored so each citation can be checked against the source text.
- Each paragraph is scored against the query with the prebuilt Word2Vec vectors (`0.7 x cosine similarity + 0.3 x lexical query-token overlap`), and the top 1 to 2 paragraphs are shown with matched query terms highlighted.
- Each cited paragraph is labelled **RISK EVIDENCE** or **ACQUITTAL / NEGATION CUE** (`acquitted`, `not guilty`, `dismissed`, `exonerated`, `cleared of all charges`, `charges dropped`, plus the existing document-level cues), so an analyst can see when a high cosine score describes an acquittal.

### 2. Deterministic KYC + EU AI Act Traffic Light (`src/kyc_search/compliance.py`)
No LLM is involved: the level comes from explicit rules, and the UI shows the rule trace for every search.

| Rule | Condition | Effect |
|---|---|---|
| `KYC-R0` | No hits or no in-vocabulary query tokens | GREEN (nothing retrieved; not a clearance) |
| `KYC-R1` | Top hit tagged with a critical/high typology (OFAC sanctions, AML, FCPA) and cosine >= 0.99 | RED |
| `KYC-R2` | Top hit tagged with an elevated typology (wire and securities fraud) and cosine >= 0.99 | AMBER |
| `KYC-R3` / `KYC-R4` | Typology signal without a strong top-hit match, or no KYC typology at all | AMBER |
| `KYC-R5` | Top score below the strong-evidence threshold | Downgrade RED to AMBER |
| `KYC-R6` | Several typologies among the top hits | Info: overlapping typologies |
| `KYC-N1` | Acquittal/dismissal/negation cue in displayed results or in the top 25 ranked documents | Review flag; downgrade RED to AMBER (never to GREEN) |
| `DQ-OOV` | Out-of-vocabulary query tokens | Info: ignored tokens disclosed |

Observed behaviour on the four typology presets (live demo, Top-N = 10): Sanctions Evasion is **RED**, Bribery & FCPA is **RED**, Money Laundering is **AMBER** (base RED, downgraded by `KYC-N1` because the acquitted executive `doj_sample_0117` ranks 23 with score 0.9997), and Wire & Securities Fraud is **AMBER**. These are rule outcomes verified by `tests/test_compliance.py`, not accuracy metrics.

### 3. EU AI Act Governance Mapping
The **EU AI Act Governance** tab maps the tool to Regulation (EU) 2024/1689 as a self-assessment, not a conformity assessment or legal opinion:
- **Art. 9 Risk management:** documented failure modes (negation blindness, overlapping typologies, off-topic lexical overlap, OOV tokens) and deterministic mitigations.
- **Art. 10 Data and data governance:** corpus scope and limitations (public DOJ press releases, 120-document sample index vs 12,830-document full study; not a substitute for OFAC, EU or UN sanctions lists).
- **Art. 12 Record-keeping:** SHA-256 fingerprints of the index files and of each query, plus the exportable audit trail.
- **Art. 13 Transparency:** visible retrieval and citation scores, exact paragraph citations, model configuration (`vectorSize=100, windowSize=3, minCount=3, maxIter=5`), latency and cost.
- **Art. 14 Human oversight:** mandatory analyst disposition and rationale before a decision is logged.

### 4. Exportable Audit Trail (`src/kyc_search/audit.py`)
Each logged decision stores: deterministic `audit_id` (`AUD-` + 16 hex chars derived from SHA-256), UTC and Europe/Madrid timestamps, analyst ID, query and its SHA-256, index SHA-256, topic filter, Top-N, cited paragraph IDs, KYC traffic light (and base level before downgrade), rules fired, EU AI Act controls verified, analyst disposition (`Escalate EDD`, `Clear / False Positive`, `Request Ownership Docs`), required rationale note (minimum 10 characters) and a `record_sha256` that makes later edits detectable. The session log can be downloaded as JSON or CSV from the **Audit Trail** tab. Session logs live in browser session memory until exported.

---

## Word2Vec Parameter Rationale & Measured Ablation Trials

To validate hyperparameter choices systematically rather than relying on Spark MLlib defaults (`vectorSize=100, windowSize=5, minCount=5, maxIter=1`), `src/kyc_search/train.py` runs a controlled 7-configuration ablation sweep over `vectorSize`, `windowSize`, `minCount`, and `maxIter`.

### Why Each Parameter Matters
- **`vectorSize` (embedding dimensionality):** Controls semantic capacity. `100` dimensions keep serving matrices compact and fast; `200` doubles vector memory and dot-product cost and can overfit on small corpora.
- **`windowSize` (context window):** Smaller windows (`3`) capture tight local phrases (`shell companies`, `wire transfers`, `export control`), whereas wider windows (`10`) blend broader paragraph topics.
- **`minCount` (minimum token frequency):** Lower cutoffs (`3`) retain rarer high-signal compliance acronyms (`ofac`, `fcpa`, `itar`) on smaller corpora; higher cutoffs (`5+`) prune rare tokens and work best on large corpora (28,308 vocabulary tokens on the 12,830-article DOJ dataset).
- **`maxIter` (training epochs):** Spark MLlib defaults to `maxIter=1`, which can under-train embeddings. Moderate epochs (`5`) improve ranking convergence, whereas excessive epochs (`15`) overfit on small corpora.

### Measured Hyperparameter Trial Results (Committed 120-Article Sample Corpus, K=10)

*Scope note: Executed via `PYTHONPATH=src python scripts/run_pipeline.py` on `data/sample_corpus/doj_sample.jsonl` (124 raw records -> 120 deduplicated articles, deterministic `gensim` Skip-gram backend, `seed=42`). Full machine-readable output is stored in `results/w2v_hyperparameter_trials.json` and `results/w2v_hyperparameter_trials.md`.*

| Trial | vectorSize | windowSize | minCount | maxIter | Vocab | Train (s) | P@10 (Keyword) | P@10 (DOJ Topic) | R@10 (DOJ Topic) | MRR (Topic) | nDCG@10 (Topic) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_v100_w5_mc3_ep1` | 100 | 5 | 3 | 1 | 224 | 0.016 | 1.000 | 0.975 | 0.504 | 1.000 | 0.965 |
| **`narrow_window_v100_w3_mc3_ep5` (Selected)** | **100** | **3** | **3** | **5** | **224** | **0.036** | **0.975** | **0.975** | **0.502** | **1.000** | **0.976** |
| `balanced_v100_w5_mc3_ep5` | 100 | 5 | 3 | 5 | 224 | 0.050 | 0.925 | 0.925 | 0.476 | 0.833 | 0.887 |
| `wide_window_v100_w10_mc3_ep5` | 100 | 10 | 3 | 5 | 224 | 0.073 | 0.900 | 0.900 | 0.463 | 0.833 | 0.865 |
| `high_dim_v200_w5_mc3_ep5` | 200 | 5 | 3 | 5 | 224 | 0.052 | 0.950 | 0.950 | 0.489 | 0.833 | 0.910 |
| `strict_vocab_v100_w5_mc5_ep10` | 100 | 5 | 5 | 10 | 188 | 0.082 | 0.800 | 0.800 | 0.410 | 0.812 | 0.790 |
| `more_epochs_v100_w5_mc3_ep15` | 100 | 5 | 3 | 15 | 224 | 0.132 | 0.825 | 0.825 | 0.424 | 0.812 | 0.806 |

**Key findings from the trials:**
1. Tightening `windowSize` to `3` with `maxIter=5` achieved the highest topic-metadata `nDCG@10` (**0.976**) and **1.000 MRR**, outperforming both wider windows (`windowSize=10`, 0.865) and over-trained runs (`maxIter=15`, 0.806).
2. Raising `minCount` from `3` to `5` on the 120-article sample corpus pruned vocabulary from 224 to 188 tokens and reduced `nDCG@10` to 0.790.

---

## Honest Evaluation: Full Corpus vs. Runnable Repo Benchmark

To avoid conflating datasets or hiding labeling assumptions, results from the full Kaggle PySpark notebook and the runnable repository benchmark are reported separately below.

### 1. Full-Corpus PySpark Notebook Results (12,830 Deduplicated DOJ Press Releases)
Executed in `kyc_adverse_media_search.ipynb` on the Kaggle U.S. DOJ Press Releases dataset (2009-2018; 13,087 raw -> 12,830 deduplicated articles; 28,308 vocabulary tokens; `vectorSize=100, minCount=5, windowSize=5, maxIter=1, seed=42`).

**Labeling disclosure:** Relevance in the notebook is measured via **keyword-substring matching** on article bodies (not manual human adjudication). Because keyword presence can correlate with bag-of-words embeddings, treat these figures as automated proxy retrieval metrics rather than human-adjudicated precision.

| KYC Risk Typology | Search Query | Precision@50 (Keyword Proxy) | Random Baseline | Lift vs. Random | Unique Titles |
|---|---|---:|---:|---:|---:|
| **Money Laundering** | `money laundering shell companies wire transfers` | **86%** | 7.5% | **11.5x** | 50 / 50 |
| **Sanctions Evasion** | `sanctions evasion export iran embargo` | **92%** | 2.2% | **41.4x** | 50 / 50 |
| **Bribery & Corruption** | `bribery foreign officials corruption kickbacks` | **100%** | 15.7% | **6.4x** | 50 / 50 |

Learned domain synonyms (`model.findSynonyms()` on the full 12,830-article model):
- `laundering`: `money` (0.755), `launderers` (0.706), `forfeiture` (0.561), `mules` (0.555), `bribery` (0.542)
- `bribery`: `embezzlement` (0.655), `corrupt` (0.584), `conspiracy` (0.583), `bribing` (0.579), `fcpa` (0.568)
- `sanctions`: `itsr` (0.709), `ieepa` (0.629), `embargo` (0.621), `ofac` (0.607), `aml` (0.577), `itar` (0.570)

### 2. Runnable Repository Evaluation Harness (120-Article Sample Corpus, K=10)
Executed via `src/kyc_search/eval.py` on `data/sample_index/` (comparing both keyword-substring labels and DOJ `topics` metadata labels). Full output in `results/eval_summary.md`.

| KYC Typology | P@10 (Keyword) | Lift (KW) | P@10 (DOJ Topic) | Lift (Topic) | R@10 (Topic) | MRR (Topic) | nDCG@10 (Topic) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Money Laundering** | 1.000 | 5.00x | 1.000 | 5.45x | 0.455 | 1.000 | 1.000 |
| **Sanctions Evasion** | 1.000 | 6.32x | 1.000 | 6.32x | 0.526 | 1.000 | 1.000 |
| **Bribery & FCPA** | 0.900 | 5.40x | 0.900 | 5.68x | 0.474 | 1.000 | 0.905 |
| **Wire & Securities Fraud** | 1.000 | 6.32x | 1.000 | 6.67x | 0.556 | 1.000 | 1.000 |
| **Macro Average** | **0.975** | - | **0.975** | - | **0.502** | **1.000** | **0.976** |

### Measured Latency & Observed Failure Modes
- **Query latency (measured on pure-numpy index):** `p50 = 0.050 ms`, `p95 = 0.064 ms`.
- **Failure Mode 1 (Negation blindness):** Word2Vec averages word embeddings without syntax. In the evaluation run, *"Former Shipping Executive Acquitted of All Money Laundering and Shell Company Charges"* (DOJ topic: `Criminal Division`) still scored `0.9997` at Rank 23 for Money Laundering. **Mitigation in `app.py`:** explicit negation/acquittal cue detector flags such hits with a red analyst warning banner.
- **Failure Mode 2 (Overlapping typologies):** *"Caspian Shell Network Charged with Sanctions Evasion via Offshore Money Laundering"* (DOJ topics: `National Security, Export Control`) ranked at #24 for Money Laundering, showing keyword-vs-topic boundary overlap.
- **Failure Mode 3 (Off-topic lexical overlap):** Shared legal phrasing surfaced a Civil Rights settlement at Rank 4 on Bribery & FCPA (`P@10 = 0.900`).

---

## Unit Economics & Modeled Analyst ROI

### Measured Serving Infrastructure Cost
- **Serving stack:** Pure `numpy` L2-normalized dot product in memory. Zero Spark/JVM cluster cost and zero external LLM API cost per search query.
- **Free-tier demo hosting (Streamlit Community Cloud / Hugging Face Spaces CPU):** **$0.00 / query**.
- **Dedicated CPU container estimate ($0.05/hr, 1 vCPU):** At measured `0.050 ms` p50 latency, marginal compute is approximately **$0.0007 per 1M queries**.

### Analyst Productivity Impact (Modeled, Not Measured)
*Important: The figures below are workflow estimates modeled from standard compliance productivity assumptions (`hours saved x volume x $80/hr loaded rate`), not field-measured production telemetry.*

| Metric | Modeled Estimate (Not Measured) |
|---|---|
| Manual corporate KYC review time | 3.0 to 4.0 hours / file |
| AI-assisted review time (verification + sign-off) | 1.0 to 1.5 hours / file |
| Hours saved per analyst / month (60 files) | 120 to 150 hours |
| Modeled annual productivity value per analyst (@ $80/hr) | $115,200 to $144,000 |

---

## How to Run

### Run Locally (App + Evals + Tests)
```bash
git clone https://github.com/elenaescribano-pixel/kyc-adverse-media-search.git
cd kyc-adverse-media-search

python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # includes requirements.txt (serving) plus gensim and pytest

# 1. Run unit tests (45 tests)
PYTHONPATH=src pytest -v

# 2. Re-run Word2Vec hyperparameter trials, rebuild numpy index, and refresh eval reports
PYTHONPATH=src python scripts/run_pipeline.py

# 3. Launch the Streamlit app (zero Spark/Java required)
streamlit run app.py
```

### Run on the Full 12,830-Article Kaggle Dataset
1. Download [Department of Justice 2009-2018 Press Releases (Kaggle)](https://www.kaggle.com/datasets/jbencina/department-of-justice-20092018-press-releases) and extract `combined.json` to `data/combined.json`.
2. Install optional Spark dependencies (`pip install -r requirements-spark.txt`, requires Java 17+).
3. Run `PYTHONPATH=src python scripts/run_pipeline.py --corpus data/combined.json --index-dir data/full_index --k 50 --prefer-spark` or open `kyc_adverse_media_search.ipynb`.

### 1-Click Cloud Deployment
- **Streamlit Community Cloud:** Connect `elenaescribano-pixel/kyc-adverse-media-search`, set branch to `main` and main file path to `app.py`. Because `data/sample_index/` is prebuilt and committed, the app boots immediately with zero external secrets or Spark runtime.
- **Hugging Face Spaces:** Create a Streamlit Space pointing to this repository (`app.py` + `requirements.txt`).

---

## Directory Structure

```text
kyc-adverse-media-search/
├── app.py                              # Deploy-ready Streamlit UI (pure numpy, zero Spark at inference)
├── src/kyc_search/
│   ├── preprocessing.py                # Cleaning, title normalization, deduplication, tokenization
│   ├── train.py                        # PySpark + gensim Word2Vec trainer & hyperparameter ablation runner
│   ├── build_index.py                  # Exports lightweight .npy + .json serving index
│   ├── search.py                       # Fast cosine-similarity engine, latency tracking, guardrails
│   ├── citations.py                    # Paragraph splitting, citation scoring, acquittal/negation flags
│   ├── compliance.py                   # Deterministic KYC traffic light, EU AI Act mapping, SHA-256 provenance
│   ├── audit.py                        # AuditRecord / AuditLogger with JSON and CSV export
│   └── eval.py                         # Runnable eval harness (P@K, R@K, MRR, nDCG, latency, failure modes)
├── scripts/run_pipeline.py             # End-to-end CLI runner for ablation, indexing, and evals
├── data/
│   ├── sample_corpus/doj_sample.jsonl  # Committed 124-record (120 unique) DOJ-format sample corpus
│   └── sample_index/                   # Prebuilt lightweight numpy index for instant app startup
├── results/
│   ├── w2v_hyperparameter_trials.md    # Measured 7-config Word2Vec ablation table & parameter rationale
│   └── eval_summary.md                 # Measured retrieval metrics, latency, cost, and failure modes
├── tests/                              # pytest suite (preprocessing, index/search, eval, citations, compliance, audit, serving guard)
├── docs/
│   ├── DEMO_SCRIPT.md                  # 60 to 90 second Loom demo script
│   ├── KYC_EU_AI_ACT_CASE_STUDY.md     # 1-page AI Deployment Case Study (KYC + EU AI Act)
│   └── LINKEDIN_FEATURED.md            # LinkedIn Featured copy
├── .github/workflows/ci.yml            # GitHub Actions CI running pytest + app smoke test
├── kyc_adverse_media_search.ipynb      # Original full-corpus PySpark notebook (12,830 DOJ articles)
├── requirements.txt                    # Serving only: numpy, pandas, streamlit
├── requirements-dev.txt                # Training and test dependencies (gensim, pytest)
└── requirements-spark.txt              # Optional PySpark + Jupyter dependencies
```

---

## Learnings & Tradeoffs

- **Averaged word embeddings ignore syntax.** Word2Vec scored an acquittal press release at `0.9997` for Money Laundering, which is why acquittal/negation cues are detected explicitly and can downgrade RED to AMBER (never to GREEN).
- **Automated relevance labels are proxies.** Keyword-substring matching and DOJ topic metadata make evaluation reproducible, but they are not human-adjudicated precision, so both are disclosed next to the results.
- **Small samples reward careful tuning.** On the 120-article corpus, raising `minCount` from 3 to 5 pruned the vocabulary from 224 to 188 tokens and reduced `nDCG@10` from 0.976 to 0.790, while wider windows and more epochs also hurt ranking quality.
- **Lightweight serving trades model power for deployability.** Pure `numpy` cosine search keeps latency at 0.050 ms p50 and cost at $0.00/query on free-tier CPU hosting, at the cost of the contextual understanding that transformer embeddings would add.
- **Human oversight stays mandatory.** The tool is decision support: it does not replace OFAC, EU or UN sanctions-list matching, and no decision is logged without an analyst disposition and rationale.

---

## Author

**Elena Escribano**  
MSc in Computer Science & Digital Innovation · IE University  
GitHub: [@elenaescribano-pixel](https://github.com/elenaescribano-pixel)
