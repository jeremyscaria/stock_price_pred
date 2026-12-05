# Historical notebook experiments

These notebooks retain earlier project work and saved outputs. They are not used by the supported CLI or app; some depend on external data access, old libraries, or paths that are specific to the original author’s machine.

| Notebook | Contents and limitations |
| --- | --- |
| [`feature_engineering_walkthrough.ipynb`](feature_engineering_walkthrough.ipynb) | Step-by-step technical-indicator construction for NFLX and related indexes. Uses Alpha Vantage and historical feature-generation choices that are not independently audited here. |
| [`alpha_vantage_feature_pipeline.ipynb`](alpha_vantage_feature_pipeline.ipynb) | Class-based historical data retrieval and feature generation. Requires API access and retains the key placeholder. |
| [`legacy_model_comparison.ipynb`](legacy_model_comparison.ipynb) | Earlier object-oriented model pipeline. Its reported evaluation is not the chronological comparison used by the supported project code and does not include a persistence benchmark. |
| [`lstm_lagged_prices.ipynb`](lstm_lagged_prices.ipynb) | Small IBM sequence experiment. Its saved scores lack a persistence comparison and are not evidence of reliable performance on this short sample. |
| [`portfolio_allocation.ipynb`](portfolio_allocation.ipynb) | Distinct portfolio-weight experiment using MCD, KO, JNJ, and GS data; some required ticker files are not included. |

The two notebooks in the root [`notebooks/`](../../notebooks/README.md) folder inspect the supplied feature tables and call the shared evaluation code. For the reproducible command-line workflow, see the main [README](../../README.md).
