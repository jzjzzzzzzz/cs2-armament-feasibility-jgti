# Data sources and transformations

This package starts at the analysis stage. It contains no raw demos, original game files, reviewer correspondence or player identity lookup table.

## Provenance

- **Match replays and metadata:** blanchon, [HLTV CS2 Demos Dataset](https://huggingface.co/datasets/blanchon/opencs2_dataset_demo), revision `912a363098feec3f220e41d68634d2f71676c28b`. The dataset card lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This study extracted team states, matched transactions, constructed request and target sets, and reduced round metadata to round number and winning side. Changes are the study author's, not the upstream publisher's.
- **Validation fixtures:** pnxenopoulos, [awpy-fixtures](https://github.com/pnxenopoulos/awpy-fixtures). Used for parser checks in the study; recordings are not redistributed here.
- **Item costs:** Valve, Counter-Strike 2 patch 1.41.4.1, via [GameTracking-CS2](https://github.com/SteamDatabase/GameTracking-CS2/tree/b34ebe76f49d4f3480313c5745cf356c9e3875c7). [catalog.json](data/catalog.json) records only the price lookup and the item-definition mappings needed for the invoice categories. It substitutes for parsing full game files at run time.
- The analysis uses NumPy, SciPy, Polars and scikit-learn. Figures use Matplotlib. See [requirements.txt](requirements.txt) for the tested environment.

## What is included

| Path | Unit or purpose |
|---|---|
| `full_study/data/frozen_targets.json` | Development endpoints, price families and target libraries |
| `full_study/data/analysis_states/` | Source states at the start and end of the buy phase |
| `full_study/data/metadata/` | Round numbers and outcomes for the 30 source series |
| `research/external_validation_20261026/results/` | External start and end states |
| `research/payer_gate_20261026/results_v1/` | Observed payer tasks |
| `research/obligation_sensitivity_20261026/` | Other-purchase measurements and donor-rule replay |
| `research/jgti_revision_20261208/` | E1–E4 analysis scripts and reference outputs |
| `data/figures/` | Earlier estimates used in the accepted figures |

The state files omit player names. The field `steamid` contains study-local codes, not account numbers. A consistent order-preserving mapping maintains within-player joins, tie-breaking and roster order. These records describe public competitive matches and should not be treated as irreversibly anonymous.

To check the release transformations, we compared the features, labels and feasible plans in all four funding specifications (1,212 tasks each) to the archived study inputs. They matched exactly. We also reran E1 and E4, regenerated the E2/E3 summaries from the archived fits, and rendered all eight figures. Run times are machine-specific. The public role script now honors the requested output directory rather than overwriting an archived result.

## Assistance

OpenAI Codex and Anthropic Claude assisted with data collection, debugging, code and manuscript revision. Codex also assisted with packaging and reproducibility checks. The study author is responsible for the work.
