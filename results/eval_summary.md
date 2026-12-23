# Retrieval Evaluation Summary

- **Corpus evaluated:** Committed DOJ-format sample corpus (data/sample_corpus/doj_sample.jsonl) (120 deduplicated documents)
- **Cutoff:** `K = 10`
- **Labeling transparency:** Reports BOTH keyword-substring relevance (matching the original notebook protocol) and DOJ `topics` metadata relevance side by side so metric inflation from keyword overlap is explicit.
- **Measured query latency:** p50 = `0.05 ms`, p95 = `0.0641 ms`
- **Infra cost per query:** `$0.00` on free-tier CPU hosting (Streamlit Community Cloud / HF Spaces); estimated `$0.0007` per 1M queries on a `$0.05/hr` dedicated CPU container (zero external LLM API calls at retrieval time).

## Per-Typology Retrieval Metrics

| KYC Typology | P@10 (Keyword) | Lift (KW) | P@10 (DOJ Topic) | Lift (Topic) | R@10 (Topic) | MRR (Topic) | nDCG@10 (Topic) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Money Laundering** | 1.000 | 5.00x | 1.000 | 5.45x | 0.455 | 1.000 | 1.000 |
| **Sanctions Evasion** | 1.000 | 6.32x | 1.000 | 6.32x | 0.526 | 1.000 | 1.000 |
| **Bribery & FCPA** | 0.900 | 5.40x | 0.900 | 5.68x | 0.474 | 1.000 | 0.905 |
| **Wire & Securities Fraud** | 1.000 | 6.32x | 1.000 | 6.67x | 0.556 | 1.000 | 1.000 |
| **Macro Average** | **0.975** | - | **0.975** | - | **0.502** | **1.000** | **0.976** |

## Observed Failure Modes (Real Examples from Eval Run)

| Failure Mode | Query Typology | Rank | Score | Document Title | DOJ Topics | Diagnosis |
|---|---|---:|---:|---|---|---|
| Negation blindness (bag-of-words average) | Money Laundering | 23 | 0.9997 | Former Shipping Executive Acquitted of All Money Laundering and Shell Company Charges | Criminal Division | Article contains acquittal/negation language yet ranks high because Word2Vec averages token embeddings without syntax. |
| Overlapping typology / keyword-topic mismatch | Money Laundering | 24 | 0.9995 | Caspian Shell Network Charged with Sanctions Evasion via Offshore Money Laundering | National Security, Export Control | Article matches risk keywords in body text, but its primary DOJ topic belongs to a different category. |
| Off-topic false positive | Money Laundering | 25 | 0.9990 | SIM Swapping Crew Charged with Hijacking Mobile Accounts | Cybercrime | Retrieved via shared legal/corporate vocabulary without matching either risk keywords or target DOJ topics. |
| Off-topic false positive | Sanctions Evasion | 20 | 0.9994 | City Police Department Enters Consent Decree on Constitutional Policing | Civil Rights | Retrieved via shared legal/corporate vocabulary without matching either risk keywords or target DOJ topics. |
| Off-topic false positive | Sanctions Evasion | 21 | 0.9993 | Apex Medical Labs Settles Medicare Upcoding Billing Allegations | Health Care Fraud | Retrieved via shared legal/corporate vocabulary without matching either risk keywords or target DOJ topics. |
| Off-topic false positive | Sanctions Evasion | 22 | 0.9993 | MedTech Diagnostics International Agrees to Pay Penalty for Foreign Corrupt Practices Act (FCPA) Bribery Scheme in Mexico | Foreign Corruption, Public Corruption | Retrieved via shared legal/corporate vocabulary without matching either risk keywords or target DOJ topics. |
| Off-topic false positive | Sanctions Evasion | 23 | 0.9993 | Magnum Oil Services Agrees to Pay Penalty for Foreign Corrupt Practices Act (FCPA) Bribery Scheme in Iraq | Foreign Corruption, Public Corruption | Retrieved via shared legal/corporate vocabulary without matching either risk keywords or target DOJ topics. |
| Off-topic false positive | Sanctions Evasion | 24 | 0.9993 | Nordic Offshore Drilling Agrees to Pay Penalty for Foreign Corrupt Practices Act (FCPA) Bribery Scheme in Angola | Foreign Corruption, Public Corruption | Retrieved via shared legal/corporate vocabulary without matching either risk keywords or target DOJ topics. |
