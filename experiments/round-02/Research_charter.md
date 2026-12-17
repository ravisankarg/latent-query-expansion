# Latent query expansion research charter

The objective is a repeatable improvement over DIFF using one frozen 384-dimensional query vector and the user's existing document vectors. A full vector scan is allowed. Use the same cutoff of 15 for every method.

## Success criteria

- Improve dataset-macro Recall@15 over DIFF by **more than 5.00 absolute percentage points**. With the reference score of 53.868865%, the target is above 58.868865%. Report relative lift separately.
- Maintain or increase dataset-macro Precision@15 over DIFF. Its reference score is 8.976610%.
- Fewer than 1% of queries may lose a judged hit versus DIFF. On 2,029 queries at most 20 may regress. Always report the same comparison against the original encoder, plus the per-corpus rates. Flag local failures even when the pooled mean passes.
- Count a query as worse when it contains fewer judged positives in the top 15. Report query wins, ties, losses, result-set changes and uncertainty. This is a measurable proxy for drift.
- Confirm any positive result on new users or independent data before claiming generalization.

## Permitted inputs

- One query vector and the document vector matrix for one corpus. Frozen cosine search, corpus statistics and unsupervised vector operations are allowed.
- Require a single expanded query to reproduce its top-15 result set through an exact dense scan in the existing index. Report any relaxation separately.
- Use query and document IDs only to exclude equal IDs for BEIR, join judgments after predictions, and audit reproducibility. Never use ID semantics, order as a relevance signal, or other query embeddings.

## Exclusions

No raw text, token identities, BM25, lexical scores, alternative encoders, re-encoding, metadata signals, LLMs, interactions, training pairs or relevance labels in fitting, calibration, inference or method selection. Ground-truth judgments are for evaluation only. No relevance oracle may provide target documents to the ranker.

## Evaluation discipline

Use the previous MiniLM-L12-v2 embeddings of NFCorpus, SciFact and ArguAna. Average the three dataset means equally. Fix algorithms and constants before scoring. Keep prediction separate from evaluation. Report the original encoder, Rocchio and DIFF, along with failed and unguarded variants. These public sets have been examined in previous work and are exploratory. Never transfer a hybrid or supervised gain to an embeddings-only claim. A geometric guarantee is not a semantic guarantee.
