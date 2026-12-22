# KYC Adverse Media Search (PySpark + Word2Vec)

A semantic search engine built with **Apache Spark (PySpark MLlib)** and **Word2Vec** to accelerate **Know Your Customer (KYC) adverse media screening** during corporate client onboarding.

Trained on **12,830 deduplicated U.S. Department of Justice (DOJ) press releases (2009–2018)**, the pipeline embeds financial-crime articles and ranks the top 50 matches for compliance risk queries via cosine similarity—achieving **86%–100% precision@50** and **6.4x–41.4x lift** over random sampling.

---

## Key Results at a Glance

Evaluated across three core corporate KYC/AML risk typologies using `precision@50` against the dataset random baseline:

| KYC Risk Typology | Search Query | Precision@50 | Random Baseline | Lift vs. Random | Unique Results |
|---|---|---:|---:|---:|---:|
| **Money Laundering** | `money laundering shell companies wire transfers` | **86%** | 7.5% | **11.5x** | 50 / 50 |
| **Sanctions Evasion** | `sanctions evasion export iran embargo` | **92%** | 2.2% | **41.4x** | 50 / 50 |
| **Bribery & Corruption** | `bribery foreign officials corruption kickbacks` | **100%** | 15.7% | **6.4x** | 50 / 50 |

> **Why sanctions evasion stands out:** Sanctions-related releases represent only **2.2%** of the corpus, yet Word2Vec cosine retrieval surfaces **46 relevant press releases out of 50 (92%)**—a **41.4x** improvement over random selection.

---

## Business Case & Estimated ROI

### The Problem: Manual Corporate KYC Onboarding
When onboarding a corporate client, compliance analysts cross-check identity documents, registry extracts, beneficial ownership structures, sanctions screening outputs, and **adverse media** against internal KYC/AML policies. Adverse media screening is one of the most text-heavy and time-consuming steps.

### Target Workflow: Human-in-the-Loop KYC Copilot
Rather than replacing compliance judgment, this project fits into a **Copilot** architecture where AI handles retrieval and synthesis while analysts retain decision authority:

| Stage | Description |
|---|---|
| **Inputs** | Onboarding form, IDs/passports, company registry extract, beneficial ownership structure, proof of address, sanctions results, adverse media, KYC/AML policy |
| **AI / ML Step** | Retrieve relevant adverse media *(this repository)*, cross-check names/dates/addresses, summarize findings with source citations, and draft a KYC file with a suggested risk rating via RAG over internal policy |
| **Human Check** | Compliance analyst reviews flags and original sources, determines risk rating (low/medium/high) and Enhanced Due Diligence (EDD) needs; compliance officer signs off |
| **Outputs** | Completed KYC file, concise risk summary with citations, and client follow-up questionnaire |

### Estimated Productivity Impact
*Note: The figures below are workflow estimates modeled using standard productivity analysis (`hours saved × volume × loaded hourly rate`, benchmarked at $80/hr).*

| Metric | Estimate |
|---|---|
| Manual corporate KYC review time | 3 – 4 hours / file |
| AI-assisted review time (mostly flag & source verification) | 1 – 1.5 hours / file |
| **Hours saved per KYC file** | **2 – 2.5 hours** |
| Files processed per analyst / month | 60 |
| Hours saved per analyst / month | 120 – 150 hours |
| Hours saved per analyst / year | 1,440 – 1,800 hours |
| Loaded cost per hour (benchmark) | $80 |
| **Estimated annual value per analyst** | **$115,200 – $144,000** |

### Risk & Governance Controls
- **Primary risk (false negatives / hallucinations):** Missing a relevant negative article or misrepresenting a case could cause a high-risk client to receive a low risk rating.
  - **Control:** Mandatory human review with direct links to original source articles, plus quantitative retrieval benchmarking (`precision@50`) before deployment.
- **Data privacy risk:** Corporate KYC files contain sensitive PII (passports, ownership records).
  - **Control:** Private / on-premise or VPC deployment—never public consumer chatbots—and keeping exact sanctions list matching inside the bank's deterministic rules-based screening engine.

---

## Architecture & NLP Pipeline

### End-to-End KYC Copilot Context
```text
Corporate Client & Owners
   ├──► Rules-Based Engine ──────────► Exact Sanctions List Screening
   ├──► PySpark + Word2Vec (This Repo) ► Top-50 Adverse Media Retrieval
   └──► RAG (Embeddings + Policy) ───► Policy Q&A & Draft KYC Summary
                                              │
                                              ▼
                                 Compliance Analyst Review & Sign-Off
```

### Implemented PySpark Pipeline (`kyc_adverse_media_search.ipynb`)
1. **Ingestion:** Load 13,087 JSON Lines press releases into a Spark DataFrame (`title`, `contents`, `date`, `topics`).
2. **Cleaning & Deduplication:**
   - Filter out empty titles/bodies (**13,087 → 13,085**).
   - Normalize titles (`title_norm`: lowercase, strip punctuation, collapse whitespace) and deduplicate on normalized title and exact body (**13,085 → 12,830**, removing **255** duplicates—including headlines repeated up to 9 times).
3. **Tokenization & Domain Stopword Removal:**
   - `RegexTokenizer(pattern=r'\w+', minTokenLength=3)` removes punctuation and short artifacts (e.g., `"u"`, `"s"`).
   - `StopWordsRemover` strips standard English stopwords plus 14 DOJ-specific boilerplate terms (`said`, `attorney`, `district`, `department`, `justice`, `office`, `court`, `united`, `states`, `assistant`, `announced`, `today`, `case`, `attorneys`).
   - Average document length drops from **471.7 → 324.7 tokens/article**.
4. **Word2Vec Training (Spark MLlib Skip-gram):**
   - Baseline configuration: `vectorSize=100`, `minCount=5`, `windowSize=5` (default), `maxIter=1` (default), `seed=42`.
   - Learned vocabulary: **28,308** domain tokens.
   - Document vectors are represented as the average of their word embeddings via `model.transform`.
5. **Semantic Retrieval:** Queries pass through the exact same tokenizer → stopword remover → Word2Vec transform pipeline and are ranked against all 12,830 articles by **cosine similarity** to return the top 50 titles.

---

## Learned Financial-Crime Vocabulary

Inspecting nearest neighbors via `model.findSynonyms()` confirms the model captures AML, anti-corruption, and sanctions terminology without supervision:

| Query Term | Top Learned Synonyms (Cosine Similarity) |
|---|---|
| `laundering` | `money` (0.755), `launderers` (0.706), `forfeiture` (0.561), `mules` (0.555), `bribery` (0.542), `embezzlement` (0.533) |
| `bribery` | `embezzlement` (0.655), `corrupt` (0.584), `conspiracy` (0.583), `bribing` (0.579), `fcpa` (0.568) |
| `sanctions` | `itsr` (0.709), `ieepa` (0.629), `embargo` (0.621), `ofac` (0.607), `aml` (0.577), `itar` (0.570), `twea` (0.565) |

---

## Dataset & Reproducibility

### 1. Download the Dataset
The dataset is publicly available on Kaggle and is **not** committed to this repository due to file size (~55 MB uncompressed):

- **Source:** [Department of Justice 2009–2018 Press Releases (Kaggle)](https://www.kaggle.com/datasets/jbencina/department-of-justice-20092018-press-releases) by `jbencina`
- Download the archive, extract `combined.json`, and place it at:
  ```text
  data/combined.json
  ```

### 2. Local Setup & Quickstart
**Prerequisites:** Python 3.10+ and Java 17+ (required by Apache Spark).

```bash
git clone https://github.com/elenaescribano-pixel/kyc-adverse-media-search.git
cd kyc-adverse-media-search

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Launch Jupyter and open kyc_adverse_media_search.ipynb
jupyter notebook kyc_adverse_media_search.ipynb
```

### Repository Structure
```text
kyc-adverse-media-search/
├── kyc_adverse_media_search.ipynb   # Full PySpark + Word2Vec pipeline, outputs & evaluation
├── README.md                        # Project overview, ROI analysis, architecture & results
├── requirements.txt                 # Minimal Python dependencies
└── .gitignore                       # Excludes local data/, archives & checkpoints
```

---

## Limitations & Future Improvements

1. **Hyperparameter Tuning:** The notebook includes an optional benchmark harness (Section 7) to sweep `vectorSize`, `windowSize`, `minCount`, and `maxIter` against `precision@50` and vocabulary size.
2. **Contextual Embeddings & Negation:** Word2Vec averages word vectors, losing word order and negation (*"was not charged"* ≈ *"was charged"*). Upgrading to dense transformer embeddings (e.g., `all-mpnet-base-v2`) would improve ranking fidelity.
3. **Entity Recognition & Disambiguation:** Production KYC requires filtering articles for a specific client and its beneficial owners while resolving ambiguous names (e.g., *Pandora* the jeweler vs. the streaming service) via NER + entity linking.
4. **Case-Level Deduplication & Grouping:** Separate press releases for the same case (indictment, guilty plea, sentencing) currently appear as distinct hits; clustering by case/defendant would further streamline analyst review.
5. **RAG Summarization:** Connecting the top-50 retriever to an LLM + RAG pipeline over internal KYC/AML policy documents with mandatory source citations and analyst sign-off.

---

## Author

**Elena Escribano**  
MSc in Computer Science & Digital Innovation · IE University  
GitHub: [@elenaescribano-pixel](https://github.com/elenaescribano-pixel)
