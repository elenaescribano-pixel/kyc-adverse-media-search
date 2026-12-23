# 75-Second Demo Video Script (Loom / LinkedIn Featured)

**Target length:** 75 seconds (~170 words at a clear executive pace)  
**Goal:** Show a working compliance AI tool, honest evaluation engineering, and production architecture for Deployment Strategist, AI Product, and Forward Deployed Engineering roles.

---

## Shot-by-Shot Script

### 0:00 to 0:15 | The Business Bottleneck (Screen: GitHub README Architecture Diagram)
"During corporate KYC onboarding, compliance analysts spend hours manually screening adverse media for money laundering, bribery, and sanctions risks. Pure keyword search floods them with false positives, while missing a single relevant case creates major regulatory exposure."

### 0:15 to 0:35 | Live App Walkthrough (Screen: Streamlit App, `Semantic Search` tab)
"I built this semantic adverse media search copilot to solve that bottleneck. Offline, we clean, deduplicate, and train Skip-gram Word2Vec embeddings in PySpark or gensim, then export a lightweight numpy index so the live app runs with zero Spark or Java overhead. Selecting the Sanctions Evasion preset ranks relevant DOJ press releases in 0.05 milliseconds at zero API cost per query."

### 0:35 to 0:55 | Hyperparameter Trials & Honest Evals (Screen: `Word2Vec Hyperparameter Trials` & `Evaluation & Failure Modes` tabs)
"Instead of trusting default parameters, I ran a 7-configuration ablation across vector size, context window, minCount, and epochs. On our 120-article benchmark corpus, tightening the context window to 3 with 5 epochs reached 0.976 nDCG@10 and 0.975 Precision@10 against DOJ topic labels, complementing the 86% to 100% keyword-proxy Precision@50 from the full 12,830-article PySpark notebook."

### 0:55 to 1:15 | Failure Modes & Compliance Guardrails (Screen: Red Negation Warning Banner in App)
"Crucially, our eval harness exposes real failure modes: Word2Vec averages token vectors, so an article where an executive was acquitted of money laundering still scores high. That is why the UI flags negation cues automatically and keeps a mandatory human compliance review gate before any KYC risk rating. Code, tests, and evals are live on GitHub."
