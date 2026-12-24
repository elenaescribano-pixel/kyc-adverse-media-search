# LinkedIn Featured Copy

## Option A: Featured Link Title & Description (Concise)

**Title:**  
KYC & EU AI Act Compliance Auditor (Paragraph Citations, Deterministic Risk Traffic Light, SHA-256 Audit Trail)

**Description:**  
Auditable adverse media screening for corporate KYC onboarding. Evolves a PySpark + Word2Vec semantic search engine (86% to 100% keyword-proxy Precision@50 on the 12,830-article DOJ notebook; 0.975 Precision@10, 1.000 MRR and 0.976 nDCG@10 on the runnable 120-article benchmark, 0.05 ms p50, $0.00/query on CPU) into a compliance auditor with paragraph-level citations, acquittal/negation flags, a deterministic RED / AMBER / GREEN KYC traffic light, an EU AI Act (Art. 9, 10, 12, 13, 14) governance matrix, and an exportable JSON/CSV audit trail with mandatory analyst sign-off. Live demo: https://kyc-adverse-media-search.streamlit.app/

---

## Option B: Short LinkedIn Post Accompanying the Demo Video

In corporate KYC onboarding, adverse media screening is not only a retrieval problem. It is an auditability problem: an analyst, a regulator or an internal auditor must be able to see which paragraph triggered an alert, whether it describes a charge or an acquittal, and who made the final decision.

I evolved my **KYC Adverse Media Search** repository into a **KYC & EU AI Act Compliance Auditor**:

- **Verifiable paragraph citations:** each hit shows its top evidence paragraphs with stable IDs (doc_id#P01), matched query terms and a citation score, labelled as risk evidence or acquittal/negation.
- **Deterministic KYC traffic light:** explainable RED / AMBER / GREEN rules based on typology severity, similarity and negation cues, with a visible rule trace and no LLM in the decision. On the Money Laundering preset, a nearby acquittal (score 0.9997) downgrades RED to AMBER for review.
- **EU AI Act governance mapping:** Art. 9 risk management, Art. 10 data governance, Art. 12 record-keeping, Art. 13 transparency and Art. 14 human oversight, with live SHA-256 index provenance.
- **Exportable audit trail:** each analyst decision (Escalate EDD, Clear / False Positive, Request Ownership Docs) is logged with UTC and Madrid timestamps, query and index hashes, cited paragraphs and a rationale, exportable as JSON or CSV.
- **Same measured retrieval quality:** 0.975 Precision@10, 1.000 MRR and 0.976 nDCG@10 on the 120-article benchmark; 86% to 100% keyword-proxy Precision@50 (6.4x to 41.4x lift) on the full 12,830-article DOJ notebook; 45 tests in CI.

Live demo: https://kyc-adverse-media-search.streamlit.app/  
Repository, evals and tests: https://github.com/elenaescribano-pixel/kyc-adverse-media-search
