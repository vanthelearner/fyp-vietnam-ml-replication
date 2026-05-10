# Code Scope

This repository is scoped to the final dissertation pipeline for Vietnam equity return prediction.

The published code supports:

- Preparing the Vietnam stock-characteristic panel with the Vietnam one-year risk-free-rate specification.
- Adding the macro-factor specification used in the final comparison.
- Running the 24 final model variants reported in the paper.
- Constructing model evaluation, portfolio summaries, Diebold-Mariano comparisons, and aggregate evidence files.
- Building the VN30-style benchmark outputs used for the dissertation comparison.

The `src/` package intentionally excludes old exploratory code that is not needed to reproduce the final reported results. In particular, an old local four-factor construction helper and an unused prepared-panel restriction helper were removed because they are not called by the cleaned final notebooks and are not part of the reported empirical pipeline.

The remaining `src/models/` modules are retained because every estimator family appears in the final results: OLS-3, OLS-3 Huber, OLS full, Huber full, elastic net, PCR, PLS, GBRT, random forest, and one-, two-, and three-layer neural networks.
