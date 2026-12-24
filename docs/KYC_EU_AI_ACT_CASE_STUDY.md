# AI Deployment Case Study: KYC & EU AI Act Compliance Auditor

**María Elena Escribano Arranz** | MSc Computer Science & Digital Innovation, IE University | ADE + Law | [GitHub repo](https://github.com/elenaescribano-pixel/kyc-adverse-media-search) | [Live demo](https://kyc-adverse-media-search.streamlit.app/)

## 1. Economic and Regulatory Bottleneck
Adverse media screening is one of the most text-heavy steps in corporate KYC onboarding: analysts cross-check press releases for money laundering, bribery and sanctions exposure, and a missed hit creates regulatory exposure while noisy hits create review fatigue. The harder deployment problem is auditability. A screening alert is only usable if the analyst, the compliance officer and an auditor can see the exact passage that triggered it, tell a charge from an acquittal, and trace who decided what. Under the EU AI Act (Regulation (EU) 2024/1689), record-keeping, transparency and human oversight turn that traceability into a governance requirement.

## 2. Data, Retrieval and Auditability Architecture
- **Data:** public U.S. DOJ press releases. Full study: 12,830 deduplicated articles (2009-2018) in PySpark. Live demo: committed 120-document DOJ-format sample index. Not a substitute for OFAC, EU or UN sanctions lists.
- **Retrieval:** offline Skip-gram Word2Vec (PySpark MLlib, gensim fallback), served as precomputed L2-normalized numpy vectors with zero Spark, JVM or gensim at inference.
- **Paragraph citations:** stable spans (`doc_id#P01`) scored with Word2Vec cosine similarity plus lexical overlap; each cited paragraph is labelled risk evidence or acquittal/negation.
- **Traffic light:** deterministic RED / AMBER / GREEN rules from typology severity, similarity and negation cues, with a visible rule trace and no LLM.
- **Audit trail:** SHA-256 fingerprints of the index and query, cited paragraphs, traffic light, mandatory analyst disposition and rationale, JSON/CSV export.

## 3. Measured Evals, Failure Modes and Human Oversight
| Metric | Full PySpark notebook (12,830 articles, K=50) | Runnable repo benchmark (120 articles, K=10) |
|---|---|---|
| Precision | 86% to 100% (keyword-substring proxy) | **0.975** macro P@10 (DOJ topic metadata) |
| Lift over random | 6.4x to 41.4x | 5.45x to 6.67x (topic) |
| MRR / nDCG@10 | n/a | **1.000** / **0.976** |
| Latency p50 / p95 | n/a | **0.050 ms** / **0.064 ms** |

- **Negation blindness:** "Former Shipping Executive Acquitted of All Money Laundering and Shell Company Charges" scores 0.9997 at rank 23. Mitigation: paragraph acquittal flag and rule KYC-N1, which downgrades the Money Laundering preset from RED to AMBER.
- **Overlapping typologies and off-topic lexical overlap** are documented in the failure-mode table.
- **EU AI Act mapping (self-assessment):** Art. 9 risk management, Art. 10 data governance, Art. 12 record-keeping, Art. 13 transparency, Art. 14 human oversight with mandatory analyst sign-off.

## 4. Unit Economics and 30-60-90 Day Rollout
- **Cost:** **$0.00 per query** on free-tier CPU hosting; about $0.0007 per 1M queries on a $0.05/hr CPU container. No LLM API calls at retrieval time.
- **Days 0-30:** shadow mode next to the current screening workflow; log alerts, citations and analyst decisions without operational effect.
- **Days 31-60:** connect client-specific adverse media sources and deterministic sanctions lists; calibrate typology rules and negation cues with compliance officers; agree acceptance thresholds.
- **Days 61-90:** analyst pilot with mandatory sign-off, exported audit packs and a weekly eval and failure-mode review.
- **Business impact:** analyst hours saved are Modeled, not measured, and must be validated in shadow mode with the client's own case volumes.
