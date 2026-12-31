# Data guide

The [task index](task_index.csv) lists 14 tensor archives, their task and sample counts, and the SHA-256 hashes of the source pickle files. Paths in the index start at the repository root.

## Source data

| File or folder | Contents |
| --- | --- |
| [raw/rsim.csv](raw/rsim.csv) | Tab-separated R-SIM source table, originally named `All_sf_dataset_v1.csv`, with 1,439 interactions |
| [raw/blind_test/](raw/blind_test/) | Five `cold_rna` and five `cold_mole` tables. Each set of five covers the source table once. Fold membership follows the ordered Entry_ID lists from the corresponding baseline exports. |
| [raw/by_type/](raw/by_type/) | Source tables for the six RNA categories |
| [raw/independent.csv](raw/independent.csv) | Independent HIV-1 TAR measurements. Preprocessing converts lnKD to pKd using −lnKD / 2.302585. |
| [processed/molecule_graphs.json.gz](processed/molecule_graphs.json.gz) | Molecular graphs indexed by SMILES, with node counts, features and edges |

## Task archives and folds

In each NPZ archive, `tasks` stores task identifiers and `sizes` gives the number of support and query examples in each task. The [task loader](../utils/load_tasks.py) reads the tensors in their original order.

```python
from utils.load_tasks import load_tasks

tasks = load_tasks("data/processed/rsim/rsim_test_tasks.npz")
support, query = tasks["Target_150"]
```

### R-SIM

The [R-SIM folder](processed/rsim/) contains `rsim_cleaned.csv` with 912 records, `rsim_benchmark.csv` with 872 interactions across 49 RNA targets, and `rsim_task_info.json`. The training and ablation scripts read `rsim_tasks.npz` and the train, validation and test ID lists. The analysis scripts use `rsim_test_tasks.npz`. See the [preprocessing audit](../reference/rsim/rsim_preprocessing_audit.md) for the cleaning steps.

### RNA-blind

The number after `cold_rna` identifies the test fold. The [RNA task folder](processed/cold_rna/) contains a shared archive for folds 1, 2 and 5 and separate archives for folds 3 and 4. Training reads the ID lists for the requested fold.

| Evaluation | Task archive | Preprocessing script |
| --- | --- | --- |
| `cold_rna1` | `cold_rna1_2_5_tasks.npz` | [create_data_cold_rna1_2_5.py](../preprocessing/create_data_cold_rna1_2_5.py) |
| `cold_rna2` | `cold_rna1_2_5_tasks.npz` | [create_data_cold_rna1_2_5.py](../preprocessing/create_data_cold_rna1_2_5.py) |
| `cold_rna3` | `cold_rna3_tasks.npz` | [create_data_cold_rna3.py](../preprocessing/create_data_cold_rna3.py) |
| `cold_rna4` | `cold_rna4_tasks.npz` | [create_data_cold_rna4.py](../preprocessing/create_data_cold_rna4.py) |
| `cold_rna5` | `cold_rna1_2_5_tasks.npz` | [create_data_cold_rna1_2_5.py](../preprocessing/create_data_cold_rna1_2_5.py) |

The shared preprocessing script builds the task pool using folds 2–4 for training, fold 1 for validation and fold 5 for testing. For the other evaluations of that pool, use the packaged fold-specific lists, such as `cold_rna2_train_tasks.txt` and `cold_rna2_test_tasks.txt`. The shared script does not regenerate those lists.

### Molecule-blind

All five training modules read [cold_mole_tasks.npz](processed/cold_mole/cold_mole_tasks.npz). The five `cold_moleN_tasks.csv` tables supply split labels for preprocessing. The `cluster_cold_moleN` modules build the fold-specific test tasks. For example, `cold_mole2_test_tasks.npz` contains the reclustered test set for fold 2. Across folds 1–5 the evaluation archives contain 24, 31, 35, 33 and 35 tasks with 115, 113, 63, 71 and 89 query samples.

### Independent HIV-1 TAR

The [independent folder](processed/independent/) separates `independent_training_pool.npz` and `independent_val_tasks.txt` from the two test archives. The trainer excludes Target_19 and monitors `independent_test_5shot.npz`. Final evaluation reads `independent_test_10shot.npz` and `independent_test_10shot.csv`. The split seed is 168 and the training seed is 2.

### RNA types

Each [RNA category](processed/rna_type/) has four CSVs for training and test support and query samples. For example, `viral_rna_train_support.csv` contains the training support records for viral RNA. The leave-one-type-out trainer pools the examples by type and repartitions them.

## Optional preprocessing

Run the commands below from the repository root. They write intermediate files, including local PyG pickles, to `runs/preprocessing/`. Training and evaluation use the supplied NPZ archives in `data/processed/`.

```bash
python -m preprocessing.create_data_rsim
python -m preprocessing.create_data_cold_rna1_2_5
python -m preprocessing.create_data_cold_rna3
python -m preprocessing.create_data_cold_rna4
python -m preprocessing.create_data_cold_mole
python -m preprocessing.cluster_cold_mole1
python -m preprocessing.create_data_independent
```

Use `cluster_cold_mole2` through `cluster_cold_mole5` for the other test folds. The independent preprocessing command creates the 10-support evaluation split.

The historical preprocessing code includes fallback behavior for missing molecular graphs. Depending on the route, it can skip a record or substitute randomly initialized node features. The R-SIM preprocessing route also yields a different overall sample count from the archived training tensors. Rebuilding from raw files can therefore change task contents. The frozen inputs and separate historical summaries preserve those distinctions.


