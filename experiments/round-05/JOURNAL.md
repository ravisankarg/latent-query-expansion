# Research notebook · Recovering omitted evidence

## Which problem are we solving?

A useful retrieval system needs two things. It needs a reason to bring in
a document that the current search missed. It also needs a way to return
the chosen documents through the existing vector index. I separated those
questions so we can see exactly where the gains come from.

The revised rules allow the text of the current query and the indexed documents.
The word-based results apply when that text is available. The original
vectors-only question remains a separate track. All rankings use the same
frozen encoder, document matrix and cutoff of 15. No weights are trained.

## 1. What would five points require?

For query i let h be the number of judged hits in the first 15 and m the
number of known positives. Its contributions are h/m for recall and h/15 for
precision. A single extra hit on a query with one answer contributes 100 times
as much recall as a hit on one with 100 answers. Both contribute 1/15 to
that query's precision. Equal weighting across corpora adds another factor
of 1/(3 × number of queries in the corpus).

This explains why a precision check and a count of harmed queries are both
useful. Even an impressive average can conceal many regressions. With 2,029
queries, 21 losses would already violate the charter. A net gain of exactly
45 single-answer hits in a 300-query corpus, with everything else unchanged,
would reach exactly five macro points. It would still miss the strict goal.

## 2. Why go beyond another rotation?

DIFF asks the first five neighbors for a better search direction. When an
unusual name or a specific combination of words is poorly represented,
all five neighbors can share the same blind spot. The vector-only control
downweights directions that vary a lot across the gallery. The other arm
observes the actual words, including material beyond the encoder's 128-token
window. That gives the method a second way to notice the missing detail.

## 3. A score and a decision have different jobs

The word score rewards recurring stems with diminishing returns. The next
score also checks distinct clues, partial spellings and neighboring words.
For a word appearing in fraction p of documents, its information is roughly
−log(p). A clue shared by half the corpus buys little. Two independent
one-in-a-hundred clues would occur together about once per ten thousand
documents. This motivates summing their information.

The independence assumption can fail badly. Think of “New” and “York”.
The second family counts how many documents actually contain the entire
combination. We test both ideas with controls, including an unrestricted
merge, a reserved number of slots, and a policy that looks for missing clues.
A protected prefix means those documents stay in the set. Their internal
order can change.

## 4. How a shortlist becomes one vector

Call DIFF's direction z. Give selected documents a sign +1 and others −1.
Look for a vector v and threshold t such that

    signᵢ × (xᵢ · v − t) ≥ 0.0002

while minimizing

    ½ ‖v − z‖² + ½ ((t − t₀)/0.25)²

where t₀ is the old fifteenth score. Every inequality is a half-space.
Start with the selected documents and the strongest competitors. Solve
the small constrained problem, scan the full index for blockers and add
them. Normalizing v divides every score by the same positive number, so
the order is preserved. The solver can stop when it has a verified ranking
witness. Exact optimality of the rotation is unnecessary.

Some sets cannot be separated. Two identical vectors on opposite sides
of the cutoff make the strict inequalities contradictory. A failed numerical
attempt also triggers a return to DIFF. We count such fallbacks. A fresh
process recomputes each ordered list before scoring. This proves the
returned vector works for that list. Relevance is measured separately.

## 5. Reconstructing a fair comparison

The repository contains aggregate results and hashes, with no original
embedding files. I encoded the original BEIR archives using the specified
frozen multilingual MiniLM checkpoint, title followed by body, masked mean
pooling and unit normalization. The downloaded extra splits contain 3,723
queries. Removing seven repetitions of main-test text after case and whitespace
normalization restores the published counts. This is an inferred split rule.
The main test keeps all 2,029 queries, including repeated text under different
identifiers. Only equal-ID gallery rows are excluded from search.

## 6. What changed in the first comparison?

* **Residual** gained 0.327 recall points. Its interval includes zero and 41
  queries lost hits. Changing the way we measure a single embedding is a
  weak control here.
* **BM25** found a large source of information left out by the embeddings.
  It added 5.262 points overall, yet 306 queries lost hits. On ArguAna alone it
  lost 6.330 recall points. Words and semantics clearly make different mistakes.
* **Rank fusion** pooled the two rankings and gained 9.562 points. **Evidence
  open** used the strength of each match and gained 10.600. Both cost over
  100 query losses. Useful clues still need a rule for when to act on them.
* **Two clues** asked for several pieces of evidence, improving recall by
  6.893 points with 33 losses. **Witness** required a more specific request
  and lost 23. **Split budget** spent slots on a second list for sufficiently
  informative queries. It kept losses at 17 but fell short at +4.769.
* **Focused**, the primary policy, made the new evidence compete against the
  document it might displace. A new result could enter only if it passed
  both the clue test and a score comparison with a head start for incumbents.
  It gained **5.581** points with **13 losses**. These comparisons change
  several parts of the decision at once. They do not isolate the effect
  of any single threshold.

## 7. Did it find something new?

Yes. Of 111 judged hits added, eight were present in the original MiniLM list
and disappeared under DIFF. **103 were absent from both lists.** Focused also
removed 24 judged hits. The net increase was 87 hits. There were 88 winning
queries and 13 losing queries. The units differ because one query can gain
or lose multiple hits, and one hit can replace another.

Focused changed 639 lists, so 1,390 retained DIFF's set. Of the 639 changes,
538 tied on judged hit count. The guard restricts risk but does not identify
relevance with certainty.

## 8. Did counting competing documents fix the problem?

The second comparison was already specified when the first scores were opened.
**Joint support** counted how many documents actually contain the combination
of matched words. It gained 6.096 points but lost 22 queries. **Joint list**
gained 6.043 with 31 losses. Rare combinations are useful, but popularity
alone cannot tell us which incumbent is safe to remove.

**Scarcity** reserved slots only when strong candidates were few. Its 12
losses came with a 3.828-point gain. **Coverage floor** looked for an absent
clue, gained 4.164 and lost eight. **Two sources** protected the leaders of
both lists and gained 6.337 with 31 losses. **Joint bounded** rejected
rotations over 15°, keeping eight losses but gaining only 2.483 points.
All six missed at least one requirement.

## 9. Could a smaller rotation do the same work?

The measured Focused vectors crossed 15° on 178 main queries. In a separate
post-scoring sensitivity check, replacing just those vectors with DIFF cut
the gain from 5.581 to 3.149 points. This shows the cost of that veto on
this method. A different solver or target set might do better inside 15°.
The original charter requires an exact single-vector scan. Several individual
earlier experiments added angular limits.

The benefit depends on how many results the user sees. At ranks 1, 5, 10
and 15, main macro precision rose by 0.119, 0.173, 0.340 and 0.560 points.
Recall rose by 0.162, 0.685, 2.456 and 5.581. The top-15 result should not
be used to predict a similar gain for a one-answer product.

## 10. How far does the evidence travel?

Each original corpus improved in both means. SciFact accounts for **91.25%**
of the main recall gain. Equally averaging just the other two changes gives
+0.733 points. That arithmetic matters when considering a different mix of
searches. NFCorpus alone lost hits on 6/323 queries, more than 1% locally.
The safety criterion in the charter pools queries across corpora.

On the 3,716 additional queries, the same Focused policy gained 8.733 recall
points and 0.896 precision points. It lost hits on 38 queries, one above the
largest acceptable count of 37. The macro means transferred within those
collections. The strict loss limit did not.

### Why the experiment cannot promise zero loss for every future query

Suppose a method changes a top-15 set A into another set B of the same size.
There must be a document in A that is absent from B. If that document alone
is relevant, the new precision is lower by 1/15. Without knowing the relevance
judgments, no nontrivial replacement rule can rule out that case for every
possible query. The meaningful empirical question is how much the means
improve and how often people see fewer hits.

## 11. Did duplicate queries or row positions create the apparent gain?

The 2,029 main queries contain 1,921 distinct texts after case and whitespace
normalization within each corpus. Treating copies of the same text as a
single sampling group gives a recall-change interval of +4.206 to +7.035
and a precision-change interval of +0.401 to +0.737 points. The main
conclusion survives this change in how we measure uncertainty. See
[clustered intervals](../../data/round-05/clustered.csv).

To check the risk of relying on document positions, I also permuted every
gallery with a fixed random seed, moved the corresponding text and self
exclusions, and reran both DIFF and Focused. Changing row order can break
ties differently. In the main test, 466 lists changed internal order, and
14 had different document identities in the first 15. In every one of those
14 cases the multiset of 15 document vectors was identical. The shuffled
comparison gained 5.605 recall points and 0.562 precision points, with 12
queries losing hits. The stress comparison still had 38 losses. A single
shuffle is a sensitivity check, and the original ordering remains the
reference. See [shuffle results](../../data/round-05/shuffle.csv) and
[counts by split](../../data/round-05/permutation.json).

## 12. A new collection is a harder test

I kept SCIDOCS out of policy design and the original averages. The same
Focused implementation raised Recall@15 from 17.668% to 20.962% and
Precision@15 from 5.813% to 6.900%. It won on 186 queries and lost on 45.
Here 209 of the 223 incoming judged hits were absent from both baseline
lists. All 1,000 returned vectors matched the standalone replay.

The method found new hits on a different collection without changing a
constant. The improvement was smaller and the loss rate was higher. This
distinction matters for deployment. An English word match can help across
collections while the same threshold exposes different numbers of users
to worse results. The current evidence supports the main benchmark claim.
It does not justify a five-point or one-percent guarantee on another index.

## 13. More words can help when a passage is long

The [multilingual follow-up](../multilingual/README.md) asks a short question
against longer passages in the same language. Each question and passage has
one embedding from the same frozen MiniLM. Its 128-token input limit can
hide a useful part of a long passage. The word index can see the rest.
This is one possible reason for the gains. Isolating truncation would need
a separate control that also limits lexical matching to the encoder window.

The Norwegian MTEB conversion failed a basic check. Some judgments pointed
to documents missing from the supplied gallery. Scoring stopped before any
method comparison. All seven other splits reproduced their earlier rankings
after the input correction. Together they gained 16.303 recall points and
1.087 precision points over DIFF. We kept a separate Norwegian result based
on the original public test questions and their full contexts.

Across those eight tests 3,481 incoming judged hits were absent from both
MiniLM and DIFF. The method recovered real misses even when the index was
in another language. The galleries range from 199 to 4,761 passages. The
largest gain, 29.340 points on Tamil, starts from just 15.530% recall.
The final 44.870% still misses over half of the judged relevance on average.

## 14. A stemmer changes two decisions

Grouping word forms can turn a missed word into a match. It can also make
that word more common in the gallery. In the rule above, a common word
has a smaller weight. A query can therefore gain a match while losing
enough total information to keep DIFF. Merging distinct meanings can also
bring in competitors. The experiment measures the combined effect of
these changes without identifying which one caused an individual loss.

With the same Unicode tokenizer on both sides, language-specific stemming
raised Tamil recall by 3.439 points and Arabic by 2.953. It reduced recall
on the two Hindi tests by 4.372 and 1.261 points and on Spanish by 1.904.
Across all eight, the stemmed policy gained 0.129 points over the unstemmed
one, with a paired interval from −0.268 to +0.522. The main signal survived
when stemming was turned off. The stemmed version lost hits against DIFF on
107 questions, compared with 144 for the unstemmed version. We publish both
policies and make no test-dependent choice between them.

## 15. Why the precision check is easier on QA

A query with one positive can score a recall of zero or one and a precision
of zero or 1/15. Then the precision change is exactly the recall change
divided by 15. In the independent raw-file check, 24,219 of 24,232 questions
had one positive, 12 had two and one had three. A positive change in both
means is useful here, but it provides little evidence about how a system
handles many relevant documents. Keeping the English multi-positive tests
and the per-question loss counts in view is essential.
