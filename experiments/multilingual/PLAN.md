# Additional test · Short questions to passages

The original plan specified eight MTEB splits. The first scoring attempt
stopped at the input validity check before any method scores were produced.
The [excluded Norwegian conversion](excluded.json) had references to absent
documents. The other seven splits passed the ID checks. Use their equal
mean as the primary MTEB result. For the eighth test, convert the complete
original LTG NorQuAD test split by exact context deduplication, retaining all
472 questions. Report it separately and also show the eight-split mean.
Keep every ranking rule unchanged and verify the seven existing predictions
against a fresh rerun. This is an input correction after seeing judgment IDs.
The definitions below apply to the corrected [sources](sources.json). Each question retrieves
longer passages in the **same language**. These are separate monolingual
indexes across several languages. No translations or cross-language lookup.

* Use all questions and every test passage. Encode the text fields alone,
  omitting titles, with the same frozen MiniLM checkpoint and 128-token
  pooling recipe as Round 5. Use full text for the lexical index.
* Use an explicit Snowball algorithm for Arabic, French, German, Hindi,
  Norwegian, Spanish and Tamil. The two Hindi tasks share one algorithm.
  Retain combining marks inside words. Apply the same analyzer to queries
  and documents. Fail if the requested stemmer is missing.
* Compare original MiniLM, DIFF, Focused with the language's stemmer and
  a separate no-stemming control. The control changes only stemming. Keep
  every decision threshold, fusion weight and projection setting fixed.
  No corpus-derived decisions beyond the method's usual gallery statistics.
* Record input and source digests. Verify each result set and order by a
  separate full scan before the evaluation step can access relevance files.
  Measure above-zero grades at 15, just as in the original comparison.
* Report each split and the equal mean of eight splits. Hindi therefore
  has two entries. Pool query wins and losses and use the original
  20,000 paired bootstrap draws within each split. Test the same thresholds
  as a diagnostic, separately from the English study. The MLQA splits
  overlap in underlying questions, so intervals assume more independence
  than a cross-language, question-clustered analysis would.
