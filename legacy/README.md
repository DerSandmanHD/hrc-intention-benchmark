# Original thesis models

This folder contains the model code and training dependencies for the two main thesis variants. I copied these Python files from revision `aa0baa8c2e5811c3485b6e65471f79ac91b1d1af` of the thesis repository. Both variants predict future wrist poses. Use these files with the thesis checkpoints and the original feature schema. The newer joint pilot uses [the HRC model](../hrc/model.py).

| Recipe | Task |
| --- | --- |
| [Fixed horizon](configs/fixed-1s.json) | Predict the receiving wrist pose one second ahead. |
| [Terminal pose](configs/terminal.json) | Predict the final stable receiving pose, with a second head for the one-second target. |

## Check a checkpoint

Run `python -m hrc.verify_weights` from the repository root. The [weights inventory](../weights/README.md) lists the available trained runs. The terminal checkpoint for seed 44 matches the final thesis table.

## Prepare a training run from scratch

Use the verified original causal masters, their `dataset_manifest.csv`, and the frozen thesis dataset descriptor. The descriptor contains the participant split. It supplies the split to the config locally. In the archived run environment, use Python 3.10, PyTorch 2.4.1 with CUDA 12.4, NumPy 2.2.6 and pandas 2.3.3. The checkpoint loading check is also compatible with the new repository's base requirements.

Set `THESIS_DATA` to the authorized source tree that contains the `Data_collection` and `Training/datasets` directories. Choose `--model fixed-1s` or `--model terminal` and seed 42, 43 or 44. Run the configure command from this repository.

```bash
THESIS_RUN="$(mktemp -d)"
TAG=dataset_v3_causal_20260815_n214_5d136a34
python legacy/configure.py --model terminal --seed 44 \
  --descriptor "$THESIS_DATA/Training/datasets/$TAG.json" \
  --master-dir "$THESIS_DATA/Data_collection/master_datasets" \
  --output "$THESIS_RUN/config.json"
```

Use the following command when ready to launch a full run. Test-set evaluation stays disabled during fitting.

```bash
python legacy/Training/train_residual.py --config "$THESIS_RUN/config.json" \
  --run-dir "$THESIS_RUN/run" --device cuda --skip-test-evaluation
```

The recipes use the original hyperparameters. The configure step inserts the verified split and the local paths. The original loader checks the selected recordings and alignment. The adaptation and older demo checkpoints have their own training provenance and can be loaded with the same model implementation.
