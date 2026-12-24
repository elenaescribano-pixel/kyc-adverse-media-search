# 60 to 90 Second Demo Video Script (Loom / LinkedIn Featured)

**Target length:** about 85 seconds (around 200 words at a clear executive pace)  
**Live demo:** https://kyc-adverse-media-search.streamlit.app/  
**Goal:** Show an auditable compliance AI workflow (search, paragraph citation, acquittal flag, KYC + EU AI Act traffic light, analyst sign-off, audit export) for Deployment Strategist, AI Transformation, Technology Risk, Product and Forward Deployed Engineering roles.

---

## Shot-by-Shot Script

### 0:00 to 0:12 | The Business Bottleneck (Screen: README architecture diagram)
"Corporate KYC onboarding depends on adverse media screening for money laundering, bribery and sanctions risk. Keyword search floods analysts with noise, including acquittals, and every decision has to be explainable to regulators and auditors."

### 0:12 to 0:28 | Search and Paragraph Citations (Screen: Streamlit app, Semantic Search & Citations tab, Money Laundering preset)
"I extended my KYC adverse media search engine into a compliance auditor. It serves a Word2Vec index with pure numpy, at 0.05 milliseconds p50 latency and zero API cost per query on the 120-article benchmark. Each hit now cites the exact evidence paragraphs, with stable IDs like doc_id#P01, matched terms highlighted, and a citation score."

### 0:28 to 0:45 | Acquittal Flag and Traffic Light (Screen: AMBER badge and red acquittal warning)
"Word2Vec cannot model negation, so an article where an executive was acquitted of money laundering still scores 0.9997. The auditor flags that paragraph as an acquittal cue and the deterministic traffic light downgrades the Money Laundering preset from red to amber, with the full rule trace visible. No black-box LLM decides the risk level."

### 0:45 to 0:58 | EU AI Act Governance (Screen: EU AI Act Governance tab)
"The governance tab maps the tool to the EU AI Act: Article 9 risk management, Article 10 data governance, Article 12 record-keeping, Article 13 transparency and Article 14 human oversight, with the live SHA-256 fingerprint of the index."

### 0:58 to 1:15 | Analyst Sign-off and Audit Export (Screen: decision form, then Audit Trail tab, Download JSON / CSV)
"Under Article 14, a human analyst must sign off: Escalate EDD, Clear as false positive, or Request ownership docs, with a required rationale. Each decision is logged with UTC and Madrid timestamps, query and index hashes, cited paragraphs and the traffic light, and exported as JSON or CSV."

### 1:15 to 1:25 | Honest Evaluation (Screen: Evaluation & Failure Modes and Word2Vec Hyperparameter Trials tabs)
"Evaluation stays honest: 0.975 Precision@10 and 0.976 nDCG@10 on the 120-article benchmark, seven hyperparameter trials, documented failure modes, and 45 automated tests in CI. Code and demo are linked below."
