### What comes next

The proposed fifth round learns from several related documents per synthetic query. Test it against single-source and shuffled-group controls on fresh real queries before recommending it. [Read the study design and limitations →](FINDINGS.md)

### Explore the evidence

- [All configurations](docs/LQE_benchmark.csv) include main-test confidence intervals, wins, ties, losses, per-corpus scores and the stress check.
- [Aggregate experiment outputs](data/) include measured ranking summaries and separately labeled diagnostic bounds. [Rerun instructions](experiments/README.md) specify the local inputs required. This repository omits the source embeddings, individual query data and judgments.
- [Scoring rules](CHARTER.md) explain equal corpus weighting and why a higher macro recall can coexist with more query losses than wins.

### Rebuild the site

Run `python3 tools/build.py` at the root after changing the aggregate CSV, method descriptions or page templates. The Python standard library is sufficient. Commit the generated README and docs files. The site is a standalone HTML file and works offline. GitHub Pages serves the `docs` folder on `main`.

Run `python3 tools/validate.py` to compare all measured rows to the archived tables. Run `node tools/check_site.js` for the offline checks covering filtering, sorting, method details and CSV integrity.
