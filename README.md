# MetaRNABind

MetaRNABind predicts binding affinities between RNAs and small molecules from a small set of labeled examples. This repository includes the code, input data, 12 prediction files and 22 model checkpoints.

## Find an experiment

Use the same dataset identifier across scripts, inputs, weights and predictions. A number after `cold_rna` or `cold_mole` identifies the held-out fold. For example, fold 3 uses `train_cold_rna3.py`, `cold_rna3.pt` and `cold_rna3_predictions.csv`.

| Dataset | Training module | Weights | Archived predictions |
| --- | --- | --- | --- |
| R-SIM | [train_rsim](experiments/train_rsim.py) | [rsim.pt](weights/rsim.pt) | [rsim_predictions.csv](predictions/rsim_predictions.csv) |
| RNA-blind, folds 1–5 | [train_cold_rna1](experiments/rna_blind/train_cold_rna1.py) through [train_cold_rna5](experiments/rna_blind/train_cold_rna5.py) | `cold_rna1.pt` through `cold_rna5.pt` | `cold_rnaN_predictions.csv`, with JSON for fold 4 |
| Molecule-blind, folds 1–5 | [train_cold_mole1](experiments/molecule_blind/train_cold_mole1.py) through [train_cold_mole5](experiments/molecule_blind/train_cold_mole5.py) | `cold_mole1.pt` through `cold_mole5.pt` | `cold_moleN_predictions.json` |
| Independent HIV-1 TAR | [train_independent](experiments/train_independent.py) | [independent.pt](weights/independent.pt) | [independent_predictions.csv](predictions/independent_predictions.csv) |

The [experiment index](CHECKPOINTS.csv) lists the specific files and settings for each experiment. The [data guide](data/README.md) explains how the folds map to task archives. The [prediction guide](docs/predictions.md) describes file formats and output locations. The [figure guide](docs/figures.md) lists the analysis commands, ablations and RNA-type experiments.

## Read the archived results

The [predictions](predictions/) folder contains one file per evaluation. Run the following command from the repository root to combine the query rows in `runs/archived_queries.csv`. It uses only the Python standard library and requires Python 3.10 or newer.

```bash
python -m analysis.export_query_predictions
```

## Environment

For the model and figure scripts, create a Python 3.13 environment and install the [reference dependencies](requirements.txt). For example, on Linux or macOS use

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows with PowerShell use

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

PyTorch selects CUDA when available. A CPU is sufficient for inspecting the records and running small evaluations. A compatible GPU is recommended for training. The graph layers fall back to native PyTorch scatter addition if `torch_scatter` is absent. Set `PYTHONUTF8=1` if the local console uses a legacy encoding. All study inputs used by the entry points are local. No external dataset download is needed.

## Predict with saved weights

Run the commands from the repository root. Each evaluation writes new results under `runs/`.

```bash
python -m experiments.predict_rsim
python -m experiments.predict_blind cold_rna3
python -m experiments.predict_blind cold_mole2
python -m experiments.predict_independent --seed 2 --update_step_test 10
```

For either blind evaluation, replace the last digit with a fold number from 1 to 5. The separate `python -m experiments.rna_blind.predict_cold_rna4` command provides the fold 4 evaluation in its original format.

## Train models

Training uses the packaged task archives. The [preprocessing commands](data/README.md#optional-preprocessing) are optional. Training scripts can resume, skip or overwrite files under `runs/training/`. Start in a clean working copy for a new experiment.

```bash
python -m experiments.train_rsim
python -m experiments.rna_blind.train_cold_rna1
python -m experiments.molecule_blind.train_cold_mole1
python -m experiments.train_independent
```

Change the last digit of the blind training command to select a fold. To run a molecule-blind sweep, first train the same fold. For example, run `python -m experiments.molecule_blind.sweep_cold_mole1` after `python -m experiments.molecule_blind.train_cold_mole1`.

### Ablations and RNA types

```bash
python -m experiments.train_rsim_supervised
python -m experiments.train_rsim_vanilla
python -m experiments.train_rsim_molecule_only
python -m experiments.train_rsim_rna_only
python -m experiments.train_rna_types
```

The [ablation weights](weights/ablation/) use the same identifiers as the training modules. The [RNA-type weights](weights/rna_type/) are named for the held-out category.

## Archive integrity

[SOURCES.csv](SOURCES.csv) lists the original project code files underlying the packaged modules, with hashes of the originals. [CHECKSUMS.sha256](CHECKSUMS.sha256) covers the distributed files except the checksum list itself. On a system with GNU coreutils, use `sha256sum -c CHECKSUMS.sha256` from this directory. Keep the included data and weights together with the code.
