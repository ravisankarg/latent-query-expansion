# Round 5 · Independent evidence from words

This study uses the revised permission to consult query and document text. Only the
first four methods use vectors alone. No tuning, new encoder, historical queries,
metadata fields, corpus identifiers or labels enter the ranker. Each experimental
query returns one unit vector in the original dense index. Exact set membership is
mandatory. The old 15° limit was specific to earlier experiments. Here we report
angular displacement and fallback counts, with no angle limit.

The primary policy **Focused** uses summed inverse document frequencies as an
estimate of how many clues distinguish a document. The intuition is that one
repeated word provides one clue, while several distinct words may narrow the
search dramatically. Their frequencies are correlated, so this is a heuristic.
Protect DIFF's first five and require two matches, sufficient information
relative to log corpus size and at least a quarter of the request's information.
Give incumbents a further 0.05 advantage on the combined score.

Controls and alternatives, fixed in the source before scoring

* MiniLM, DIFF, Rocchio and a regularized residual direction use only vectors.
* BM25, reciprocal rank fusion and the unrestricted combination measure the
  benefit and cost of using text everywhere.
* Two clues removes the request-specificity check and treats the best matches
  as a list to merge. Witness retains the check and merges up to five outsiders.
* Split budget tests assigning up to seven slots to lexical retrieval when the
  amount of evidence is adequate for a focused request and small enough to fit
  a single topic. Other requests retain DIFF.

Report every policy, including failures. A policy must gain over 5 absolute
macro recall points, preserve macro precision and lose hits on under 1% of
main queries. Score using the reconstructed snapshot and original weighting.
A second table covers the 3,716 stress queries. Keep SCIDOCS separate as a
new transfer check after all main policies are fixed. Report 20,000-draw paired
bootstrap intervals, per-domain changes and losses versus both references.
Do not pick or retune constants with relevance judgments. Any follow-on
hypothesis must have its own source lock and be reported as exploratory.
