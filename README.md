# Beyond Team Money: Transfer-Aware Armament Feasibility in Counter-Strike 2

**Zhixuan Zhou** · Princeton International School of Mathematics and Science · [ORCID](https://orcid.org/0009-0001-7584-4692)


Accepted for publication in the *Journal of Games, Technology & Interaction* (JGTI).

This is the replication package for the accepted manuscript. It contains the four revision analyses (E1–E4), their derived inputs and reference outputs, and the plotting code and source values for all eight figures. It starts from measured states and requests, not raw replay files. The [version for the paper](https://github.com/jzjzzzzzzz/cs2-armament-feasibility-jgti/tree/jgti-accepted) is tagged `jgti-accepted`.

## What does a team budget tell us?

Can five players pay for a target loadout if one player must cover the full price of each item? The false-feasible proportion (FFP) is the fraction of accepted test queries for which no joint allocation exists. Rates are balanced over match series; they are **not** player error rates.

| Development library | Pooled cash | Per-type capacity | Cumulative capacity |
|---|---:|---:|---:|
| Primary weapons | 14.06% | 1.05% | 0.31% |
| Full bundle | 5.29% | 0.42% | 0.27% |

The funding benchmark asks a separate question: given requested weapons and holders, who pays? Under full-bundle budgets, a spare-donor rule achieved 96.13% payer accuracy and the feasible-trained MLP achieved 95.24%. The round-outcome test found no improvement from wallet features over a pooled rifle count.

## Quick check

From the repository root, run `python verify.py` with Python 3.12. It uses only the standard library to check file hashes, query counts and selected published estimates. To run the analyses or redraw figures, use a fresh environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python figures_scripts/make_workflow.py
python figures_scripts/make_estimates.py
python figures_scripts/make_collision.py
python figures_scripts/make_revision_figures.py
```

The vector PDFs are written to `figures_out/`. The scripts use the saved estimates, independent of any new fits. The original asset numbers differ from the order in the paper.

| Figure | PDF stem | Plotted data |
|---|---|---|
| 1. Workflow | `fig0_workflow` | Study design |
| 2. Acceptance sets | `fig2_hierarchy` | [Primary counts](data/figures/manuscript_values.json) and [capacity checks](data/figures/capacity_validation.json) |
| 3. Series and maps | `fig3_series_maps` | [Series rates](data/figures/series_rates.json) and [external series](data/figures/new_configuration_series.json) |
| 4. Equal summaries, different frontiers | `fig4_collision` | [Wallet examples](data/figures/collision.json) |
| 5. Bundle feasibility | `fig7_bundle` | [E1](research/jgti_revision_20261208/e1_v1/) |
| 6. Specification sensitivity | `fig6_sensitivity` | [Factorial rates](data/figures/factorial_rates.json) |
| 7. Conditional funding | `fig5_funding` | [Funding summaries](data/figures/); the plot also writes the values it used to `funding_plot_values.json` |
| 8. Training diagnostics | `fig8_training` | [E2/E3 summary](research/jgti_revision_20261208/e2e3_v1/summary.json) |

## Reproduce the analyses

Run the following in the activated environment. E1 and the refits use a pool of 14 workers. For a smaller machine, lower the pool size in `run_bundle.py` and `funding_revision.py`. Use a new output folder for each run. Each command below writes under `out/`, not to the archived results.

```bash
cd research/jgti_revision_20261208

# E1: Table III, Figure 5 and Section VI-B
python run_bundle.py out/e1
python e1_realized.py out/e1
python e1_extras.py out/e1

# E2 and E3: Tables V–VI, Figure 8 and Sections VI-D–E
python funding_revision.py out/e2e3 e2
python funding_revision.py out/e2e3 e3
python summarize_funding.py out/e2e3
python contrasts_extra.py out/e2e3

# E4: Section VI-F and the role analysis in Section VI-D
python winprob.py out/e4
python roles.py out/e4
```

To recompute the E2/E3 summaries **without retraining**, copy the two `*_rows.parquet` and two `*_fits.json` files from `e2e3_v1/` into a new `out/e2e3/` directory, then run just the two summary commands.

- **E1** · [Reference results](research/jgti_revision_20261208/e1_v1/). Six development-library settings × 57,940 queries and two leave-map-out settings × 260,378 give **868,396** evaluations. The original primary-only benchmark groups equivalent targets differently (24,613 queries in Figure 2).
- **E2/E3** · [Reference results](research/jgti_revision_20261208/e2e3_v1/). Compare the archived rows, training curves and contrasts. F0 and F1 denote primary-only and full-bundle budgets; R adds role features. Held-out curves are diagnostic. The early-stopping condition uses inner validation.
- **E4** · [Reference results](research/jgti_revision_20261208/e4_v1/). Paired comparisons use 645 rounds (1,290 team rows) across 30 series.
- **Earlier analyses** · [Table IV](data/decision.json) and [figure data](data/figures/) are frozen summaries, not a full rerun of the original acquisition and measurement pipelines. The supported entry points are the scripts above, not the upstream project CLI in the shared Python modules.

Bootstrap seeds are fixed. Ignore elapsed time when comparing results. Floating-point reductions and model refits can differ across platforms.

## Data and citation

See [data sources and transformations](DATA.md), [citation metadata](CITATION.cff) and [terms](LICENSE). When citing this version, give the paper title, author, journal and tag `jgti-accepted`. No publication date or DOI is assumed.
