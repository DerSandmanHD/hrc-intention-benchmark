# Original thesis models

This folder contains the model code and training dependencies for the two main thesis variants. I copied these Python files from revision `aa0baa8c2e5811c3485b6e65471f79ac91b1d1af` of the thesis repository. Both variants predict future wrist poses. Use these files with the thesis checkpoints and the original feature schema. The newer joint pilot uses [the HRC model](../hrc/model.py).

| Recipe | Task |
| --- | --- |
| [Fixed horizon](configs/fixed-1s.json) | Predict the receiving wrist pose one second ahead. |
| [Terminal pose](configs/terminal.json) | Predict the final stable receiving pose, with a second head for the one-second target. |

## Check a checkpoint

Run `python -m hrc.verify_weights` from the repository root. The [weights inventory](../weights/README.md) lists the available trained runs. The repo includes all six selected primary checkpoints for seeds 42, 43 and 44.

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

## Replay a selected thesis checkpoint

The training loader in this folder imports pandas. Install `pandas==2.3.3` in the base environment for CPU checks, or use the historical training environment above. The current configurator checks the original manifest digest. The trainer also checks the combined fingerprint of the manifest and all 214 master CSVs. An older local review inventory with `valid_with_warnings` rows cannot replace the frozen training manifest.

For the supplied final seed 44 terminal model use the following command after defining the variables above. It rebuilds the same dataset, checks the checkpoint digest and feature schema, fits normalization and loss scales on train and evaluates a fixed model. It never updates network weights.

```bash
python legacy/evaluate.py --model terminal --seed 44 --split validation \
  --descriptor "$THESIS_DATA/Training/datasets/$TAG.json" \
  --master-dir "$THESIS_DATA/Data_collection/master_datasets" \
  --checkpoint weights/thesis-terminal/seed44.pt --output "$THESIS_RUN/replay.json"
```

Use `--split test` only for the frozen historical comparison. The legacy loader constructs all splits together even when only validation is scored. This evaluator accepts the six selected historical primary hashes. For the fixed +1 s model, use `--model fixed-1s` and the matching file under `weights/thesis-fixed-1s/`. New retraining runs have their own digests and metrics. I checked the six original recipes on TCML. All training and model settings matched the saved runs. The data settings differ only in the resolved manifest path and the additional source hash check.

### Reproduction limits

On the historical validation split the CPU replay reproduced the receiving-side metrics for all six models and the intention metrics for five. For fixed +1 s seed 43 one of 1,978 intention decisions differed. Running the same checkpoint with `--device cuda` in the original Singularity image reproduced every stored validation metric for this seed. Small continuous pose differences occurred on CPU. For exact comparisons, record the device, runtime and input hashes. This was checkpoint replay. Bitwise reproduction after retraining remains unverified.
