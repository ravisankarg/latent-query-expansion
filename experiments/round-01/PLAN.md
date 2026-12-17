# Run 01 • Fixed comparison

This is an internal evaluation plan, not an external preregistration. The text-retrieval test sets were seen in prior experiments. No method in this run may be modified or chosen using relevance judgments. The complete methods and their exact constants are in the source files hashed in locked.json.

## Primary experiment

Spectral gate. Estimate the document mean and regularized covariance. Under a Gaussian common-factor model use a local linear approximation of a log likelihood ratio. Require support from directions anchored on both cosine and DIFF, with assumed correlation 0.5, a six-degree maximum rotation and a 0.005 endpoint improvement in both directions. Accept at most one exchange outside the first ten DIFF members. Compare to DIFF on the common 2,029 test queries. No second round of hyperparameter search.

## Secondary hypotheses and controls

- Spectral open uses the average of the two normalized spectral estimates without the guard. This measures the direction's effect when substantial changes are allowed.
- Local filter uses alternating ranks 41–200 as two reference sets. Require their agreement, limit the change to three degrees and retain at least the first ten DIFF members.
- Fisher contrast compares alternating high-ranking groups with ranks 61–156 in the tangent plane. It limits rotations to nine degrees and accepts only a corroborated first exchange.
- Reference methods are the unchanged MiniLM query, Rocchio with 5 feedback items and weight 0.5, and the previous DIFF implementation with 5 feedback items.
- One mechanical diagnostic counts whether the union of the resulting 15-document sets contains enough true positives to reach the target even under ideal selection. This is a post-scoring upper bound. Never supply it to any method.

## Stress check

Use the 2,586 NFCorpus training-split queries, 323 NFCorpus development queries and 807 SciFact training-split queries solely as additional evaluation examples. Use the same frozen methods for each query. These samples are neither a new independent benchmark nor new users. Never import these queries or their labels as data for the main ranking methods.

Check result membership by exact vector search. Compute two-sided paired bootstrap intervals with 20,000 draws, resampling inside each dataset. Counts pool queries, point estimates average the dataset scores. For supplemental data pool the NFCorpus partitions before giving each of the two corpora equal weight. Report a separate operating check against both DIFF and cosine.
