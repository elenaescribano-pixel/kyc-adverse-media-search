# LinkedIn Featured Copy

## Option A: Featured Link Title & Description (Concise)

**Title:**  
KYC Adverse Media Semantic Search Copilot (PySpark + Word2Vec + Pure-NumPy Serving)

**Description:**  
Production-structured semantic retrieval engine for corporate KYC/AML adverse media screening. Separates offline PySpark/gensim Skip-gram Word2Vec training from pure-numpy serving (0.05 ms p50 latency, $0/query on CPU). Includes a 7-config hyperparameter ablation (0.976 nDCG@10 on the 120-article benchmark corpus; 86% to 100% keyword-proxy P@50 on the 12,830-article DOJ notebook), explicit failure-mode diagnostics (negation/acquittal detection), Streamlit UI, and CI tests.

---

## Option B: Short LinkedIn Post Accompanying the Demo Video

Corporate KYC onboarding still relies heavily on manual adverse media screening, where false negatives create regulatory risk and naive keyword search causes analyst fatigue.

I upgraded my **KYC Adverse Media Search** repository from a PySpark notebook into a modular, deploy-ready compliance copilot:

- **Decoupled architecture:** Train Skip-gram Word2Vec offline (PySpark MLlib with a deterministic gensim fallback) and serve precomputed L2-normalized numpy vectors in Streamlit with zero Spark/JVM overhead (0.05 ms p50 query latency, $0 infra cost per query on free-tier CPU).
- **Controlled Word2Vec hyperparameter ablation:** Tested 7 combinations of `vectorSize`, `windowSize`, `minCount`, and `maxIter`. Tightening `windowSize=3` with 5 epochs reached **0.976 nDCG@10** and **0.975 Precision@10** (DOJ topic metadata) on the committed 120-article benchmark corpus, alongside **86% to 100% keyword-proxy Precision@50** (6.4x to 41.4x lift) on the full 12,830-article Kaggle DOJ notebook.
- **Honest failure-mode guardrails:** Because bag-of-words averages cannot model negation, acquitted cases can still score high. The app detects acquittal/negation cues automatically and enforces a human-in-the-loop compliance review gate.

Repository, evals, and tests: https://github.com/elenaescribano-pixel/kyc-adverse-media-search
