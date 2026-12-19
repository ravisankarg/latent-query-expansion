# How many plausible documents compete for the same words?

This second family is specified before opening the experimental score tables.
The previous rule uses the product of individual term probabilities. Two words
that always occur together appear much rarer than they are under this model.
Here we count how many documents actually share each combination. Repeated
terms do not count twice. Exclude the omitted document when counting matches.

For each candidate sharing at least two terms, find the number of documents
containing all its matching content stems. Add the log inverse of this count to
the ranker's evidence. Require that the combination fits inside 15 slots and
accounts for a meaningful share of query information. Keep DIFF's first five
and rank the remaining slots with a mixture of lexical and dense evidence.

* **Joint support** is the primary. Its guard uses measured support, the
  fraction of the query recovered and an incumbent advantage.
* **Joint list** directly reserves up to five slots for rare combinations,
  without a score gap requirement.
* **Scarcity** considers how many rows recover at least half the best document's
  information. Let the two retrieval channels share slots on concentrated
  questions. Require sufficient query coverage to avoid mixing unrelated topics.
* **Coverage floor** protects the top five and prioritizes recovering a specific
  query term absent from the original results, using at most three exchanges.
* **Two sources** diversifies between the first five matches to each of the
  dense and lexical signals, with remaining slots by their combined score.
  It applies only when the query has a single plausible focus and at least
  three content stems, as specified in the implementation.
* **Joint bounded** follows the primary, reverting to DIFF above 15 degrees.
  This explicitly tests the cost of imposing the older angular cap.

All use the same source manifest, single-vector audit, scoring and comparison
criteria as the first family. The transfer split stays reserved.
