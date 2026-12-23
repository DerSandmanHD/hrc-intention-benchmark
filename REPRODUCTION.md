# Reproduction and deployment

Run commands from the repository root in the environment created in the [quick start](README.md). Python 3.10, PyTorch 2.8 and NumPy 2.2.6 were checked on Apple Silicon. Use a fresh environment to avoid conflicting OpenMP libraries. Keep the Git revision, input manifest digest, resolved run configuration and environment with each private result. The programs refuse to replace existing output directories or files.

## Choose a data path

**Prepared inputs.** Obtain the restricted December joint pilot `inputs/` directory, including the original `manifest.json` and every referenced NPZ, through the study custodian. Define `INPUTS` as its path and `WORK` as a new, private working directory. Skip extraction if using that package. Python needs only the base requirements for fitting, evaluation and archive replay.

To check a supplied pilot folder including archive hashes, target visibility, label perturbations and candidate order, run the following command. One test audits counts including test labels. Predictions for the invariance check use development data only. This check is specific to the original pilot manifest.

```bash
HRC_STUDY_INPUTS="$INPUTS" python -m unittest discover -s tests -p test_study.py -v
```

**Extraction from the frozen sources.** Set `ROOT` to an approved read-only copy of the complete thesis study tree and `WORK` to an empty writable directory outside it. The inputs are the selected original VRS, causal masters and reports, calibrated marker CSVs, frozen 5 Hz CLIP caches, reviewed annotations, dataset descriptor, sampling audit and artifact lock. This historical path begins at those upstream products. It does not rerun MPS, speech annotation or historical CLIP cache generation. A code-only checkout or a folder of videos is insufficient.

```bash
python3.10 -m venv "$WORK/frozen"
FROZEN="$WORK/frozen/bin/python"
"$FROZEN" -m pip install -r requirements-frozen.txt
"$FROZEN" -m hrc.preprocess.reviews --root "$ROOT"
"$FROZEN" -m hrc.preprocess.verify --root "$ROOT" --lock-dir "${LOCK_DIR:-$ROOT/reproducibility}" \
  --output "$WORK/verification.json"
INPUTS="$WORK/inputs"
"$FROZEN" -m hrc.preprocess.prepare --root "$ROOT" --output "$INPUTS" --require-pilot
```

The pilot extraction requires **projectaria-tools 2.1.2**. On TCML this reproduced all 214 NPZ files and the manifest byte for byte from the frozen sources. The first reconstruction with version 2.3.0 changed gaze coordinates in all 214 recordings. Keep this environment separate from the current vision stack. `--require-pilot` checks the final manifest against the pilot hash. See `extraction.json` for the package versions and match status. Use the base environment for training and evaluation.

On TCML the lock is stored separately from the original study tree. Set `LOCK_DIR` to the controlled folder with `processed_artifacts.lock.json` and `processed_artifacts.lock.sha256`. Set `ROOT` to the study tree with `Training` and `Data_collection`. For parallel extraction use `--workers 6` with six allocated cores and set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. Each worker reads one recording. The manifest retains sorted order.

Check the review counts against the [plan](RESEARCH_PLAN.md). Missing reviews or disagreements with available reports cause a nonzero exit. The verifier checks the lock and descriptor digests, the cohort audit and 214 sets of masters, reports, visual caches and marker sources. The extractor also checks VRS hashes, exposure times and cache frame indices. Inspect `coverage.json` before training. For a one-recording check replace `--require-pilot` with `--limit 1` and use a separate output directory. The loader rejects partial frozen cohorts.

If the extension is available, audit it separately with the following command.

```bash
python -m hrc.preprocess.marker_free --root "$ROOT/Data_collection/object_marker_free_v1" \
  --output "$WORK/marker_free.json"
```

### Directly from the glasses recordings

I added this path so we can build a new benchmark without the historical master CSVs or CLIP caches. It uses the two frozen cohort files and a review CSV under `ROOT`:

- `Training/datasets/dataset_v3_causal_20260815_n214_5d136a34.json`
- `Training/reports/dataset_v3_causal_20260815_n214_5d136a34/sampling_window_audit_v1/sampling_by_sequence.csv`
- `Data_collection/manual_timestamp_review.csv`

The input folders contain `<sequence_id>.vrs` files with camera-rgb, mic, eyegaze, handtracking, high-frequency VIO and calibration. Only the mic clock is used. Set `ROOT` and the [CLIP path](#weights-and-demonstration) first. Use a new private directory with enough free space for the output and add repeated `--vrs-dir` arguments for separate recording folders. Each key must resolve to one file. No video or data files belong in Git.

```bash
umask 077
WORK="$(mktemp -d)"
python -m pip install -r requirements-aria.txt
python -m hrc.preprocess.native --root "$ROOT" --vrs-dir "$ROOT/Data_collection/Data_vrs" \
  --clip "$CLIP" --smoke --output "$WORK/native-check"
python -m hrc.benchmark train --config configs/smoke.json --data "$WORK/native-check" \
  --output "$WORK/check-runs"
python -m hrc.benchmark evaluate --config configs/smoke.json --data "$WORK/native-check" \
  --runs "$WORK/check-runs" --split validation --output "$WORK/check-report"
```

The check requires at least one train and one validation recording. It takes the first available sorted key per split. It never uses a test recording. It permits one epoch on at most 32 training windows with one seed. Omit `--smoke` and use a new output directory to extract all 214 recordings. Set `INPUTS` to that directory. Check `coverage.json` before using it. Missing tracking values are zero with explicit validity channels. Confirm side and target counts, phase support and missing streams. Repeat the check in another empty directory and compare outputs with `diff -qr`.

The native path computes ticks from the first RGB exposure. It encodes the most recent image at roughly 5 Hz, retains the actual capture time and reuses embeddings for at most 250 ms. It detects 4×4 ArUco markers 6–14 in the original RGB image. Intersecting the marker diagonals gives a normalized position proxy. Duplicate IDs in a frame are suppressed. Calibration uses AprilTag 0. Phase labels use audio-device start plus the reviewed seconds, with nonempty manual times taking precedence over automatic times. Features are computed independently before the review is applied. Every selected VRS digest is recorded for repeat runs. Check original recording identities against the study archive before publication.

These are new inputs. The old pilot uses a different tick origin and calibrated marker projection. Keep the two manifests separate and use the original inputs to replay the old pilot scores.

### Choose a validation split

Without an override, training uses the historical split (170/21/23). For the first full run on 23 December we used the two-sided split (165/26/23). Generate that assignment from the frozen reviews and descriptor. It keeps whole wearers together and preserves the test split.

```bash
"${FROZEN:-python}" -m hrc.preprocess.split --root "$ROOT" --output "$WORK/sensitivity.json"
```

Use `--validation-people "$WORK/sensitivity.json"` on **training** with a full dataset. Evaluation restores the same assignment from the checkpoint. The file contains sorted development participant indices, verified by digest. Keep it private. See the [split counts](RESEARCH_PLAN.md#additional-dataset-checks-and-ablations).

### Data contract

- Each archive uses the [ordered schema](hrc/protocol.py). A history covers 20 ticks at 10 Hz. Its first and last samples are 1.9 s apart. The endpoint determines eligibility. No window crosses recordings.
- RGB is a frozen 512-D ViT-B/32 embedding and validity flag. Only the latest device-time exposure at or before the tick is used, at most 250 ms old. Tracking uses the latest RGB exposure within 50 ms, then the latest sensor packets at or before that exposure within 50 ms. Native image coordinates are normalized by width and height, with u right and v down.
- The 36 channels contain gaze uv, validity and table fallback, device pose and validity, then each wrist's confidence, uv and validity, xyz, quaternion and robot-frame validity. Positions are metres. Quaternion order is xyzw. The first eight observations of the 10 cm AprilTag 0 anchor the VIO session starting at the eighth exposure. Verify the table-plane assumption for depth fallback.
- Nine padded slots represent ArUco IDs 6–14. The frozen path uses projected marker origins. Each token contains only uv and validity. The target slot comes from the reviewed ID in the master report or review CSV. Its coordinates are read from the selected observation. A missing target contributes no selection gradient. Empty candidate sets yield no selection.
- Continue covers START up to SECOND, Fetch covers SECOND through DONE and Handover starts at THIRD. The unlabelled gap can supply context. Only certain annotations supervise learning. Hand side is scored on true Handover. The default object scope is true Fetch. Use `fetch-handover` in a separate config only if identity during Handover has been confirmed.
- The model receives only `rgb`, `rgb_valid`, `sensor` and `candidates`. The loader checks a digest of all recording–person–split assignments, rejects duplicate archives and overlapping participants, and checks hashes for the opened split. No global PCA or standardization is fitted. The model predicts only at the last tick, so attention may span the observed history.

## Fit and evaluate

The first full run uses the benchmark recipe only. The pose and instance ablations are separate experiments. All three recipes include the additive CLIP Transformer with zero pose loss as a reference. Write results to different directories. CPU is the default. For supported CUDA environments use `--device cuda` and set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python.

```bash
python -m hrc.train --data "$INPUTS" --config configs/benchmark.json --output "$WORK/benchmark"
python -m hrc.train --data "$INPUTS" --config configs/pose_ablation.json --output "$WORK/pose"
MODEL="$WORK/benchmark/clip_transformer_seed42_pose0/best.pt"
python -m hrc.evaluate --data "$INPUTS" --checkpoint "$MODEL" \
  --split validation --output "$WORK/validation.json"
```

Each run directory contains `metrics.json` and `best.pt`. The matrix summary reports per-seed validation scores, means and sample SD, plus paired auxiliary-minus-zero differences when applicable. Training opens train and validation data only. Standalone evaluation uses the exact input manifest recorded in the checkpoint. Rebuilding an archive can change its hash. Keep the original package for replay or train a new checkpoint on the new manifest. Freeze models before running `--split test` with a fresh output filename for each selected run.

Confusion rows are true classes, columns are predictions. The order is Continue, Fetch, Handover and left, right. An unsupported class contributes zero to fixed-class macro-F1. Undefined conditional rates are null. The object score divides correct selections by all eligible annotated windows. Candidate recall gives the ceiling. The visible-only subset, multiple-candidate subset, normalized image L2 error, uniform choice and nearest valid gaze provide context. Missing gaze counts as a baseline miss. Joint scores also require the correct phase. Per-person summaries use equal participant weights across defined scores and disclose denominators.

### Run a whole matrix or one model

The commands above use the original training and single-checkpoint entry points. The combined entry point below also evaluates every run from a recipe. For a single model, save a copy of the JSON recipe with only one item in `variants` and the desired seeds. Use that same file for both commands. For the auxiliary wrist study use `configs/pose_ablation.json`. To compare [three ways of selecting an object](RESEARCH_PLAN.md#object-selection-comparison) use `configs/instance_ablation.json`. Choose a fresh run and evaluation folder for each recipe. For the two-sided run, pass the validation assignment to the training command as described above.

```bash
RECIPE=configs/benchmark.json
RUNS="$WORK/matrix"
python -m hrc.benchmark train --config "$RECIPE" --data "$INPUTS" --output "$RUNS"
python -m hrc.benchmark evaluate --config "$RECIPE" --data "$INPUTS" \
  --runs "$RUNS" --split validation --output "$WORK/validation-report"
```

The evaluator requires one matching checkpoint and training record per variant, seed and weight, with the same manifest, validation assignment, training environment and recipe. It checks the saved hashes. Use a new output folder and an explicit `--split test` only after freezing decisions. The batch command expects runs created by the current trainer. Use `hrc.evaluate` for the older joint pilot.

- `report.json` contains raw confusion counts and supports, per-participant results in manifest order, seed summaries and timing. `summary.csv` gives all metrics. `scores.tex` gives pooled intention and hand macro-F1, all-target object top-1 and joint accuracy as mean and sample SD where defined. Include it in a full-width table. `joint.svg` shows participant means with intervals.
- Intention accuracy, precision, recall and confusion use all labelled endpoints. Conditional hand accuracy scores known Handover sides. Hand balanced accuracy is the mean recall of both sides and is undefined when either is absent. Undefined precision or recall is null.
- `joint_accuracy` requires the right phase and every applicable argument. Continue requires phase alone. Fetch requires the intended marker and Handover the receiving side. In the extended scope Handover requires both. Exclude missing annotations. Count known invisible targets as failures. `phase_and_object_accuracy` is end-to-end accuracy on annotated object windows. Visible centre error measures normalized distance to the annotated marker proxy, independent box-centre truth remains unavailable.
- The matrix reports pooled means and sample SD over seeds. For intervals it averages seeds within wearer and bootstraps wearers 10,000 times. Paired differences use matching wearers and seeds against the no-pose additive CLIP reference, or the first configured condition if absent. Two-sided sign flips are exact for up to 12 participants and simulated beyond that. Intervals and tests need at least two eligible wearers. Treat raw p-values as exploratory and apply the planned family correction before inference.
- `efficiency.csv` lists trainable model size, fit time including validation, peak allocated CUDA bytes and forward-only timing. Timing uses 10 warmups and 100 repetitions of the first batch-size-one input on the evaluation device. It excludes camera decoding, CLIP and YOLO. A CPU run leaves GPU memory empty.

### Check a completed validation run

Run this check on the validation report and original run directory. It reads no recording archives and performs no training.

```bash
python -m hrc.benchmark audit --runs "$RUNS" --report "$WORK/validation-report/report.json"
```

The check requires every configured seed, the full epoch history, the first maximum of validation intention macro-F1, matching checkpoint hashes and exact agreement between saved and replayed validation metrics. It also checks the summed participant counts. If replay differs, inspect the reported fields and the software and GPU versions before interpreting the results. Test reports are ineligible.

The output includes pooled object top-1, nearest gaze and the candidate recall ceiling. For `participant_delta_vs_gaze`, subtract gaze accuracy from learned accuracy within each wearer, average across seeds and weight each eligible wearer equally. Positive values favour the model. The two-sided sign-flip p-value and participant bootstrap interval are exploratory. Only three people contribute to the current validation split.

### TCML after approval

The [Slurm recipe](configs/tcml.sbatch) follows the archived day partition layout. We tested the launcher on the test partition with the archived Singularity image, PyTorch 2.4.1+cu124 and a GTX 1080 Ti. Set `ARIA_CONTAINER` to the approved image path to use that environment. Alternatively unset it and activate the CUDA environment before submission. Keep one environment for the entire matrix. Use the image’s original Aria 2.1.2 for the historical extraction. The direct VRS workflow uses the separate Aria 2.3.0 environment. Keep a record of the code revision if deploying a source archive without Git metadata.

This small check requests a single array task, uses one optimizer step per variant and needs a fresh private output directory. Set `INPUTS` to the controlled path and `WORK` to a persistent private shared directory. Create logs there. A short job can spend most of its time on evaluation.

```bash
export INPUTS ARIA_CONTAINER
export RUNS="$WORK/slurm-smoke" RECIPE=configs/smoke.json
sbatch --test-only configs/tcml.sbatch
sbatch --partition=test --time=00:08:00 --array=0 --output="$WORK/hrc-smoke-%A.log" configs/tcml.sbatch
```

For the approved full experiment use the following commands. Use absolute restricted input and output paths on shared storage. From a clean checkout, submit the array **instead of** the local training command. Each task trains one seed. When all three finish, point the batch evaluator at their common parent `RUNS`.

```bash
bash -n configs/tcml.sbatch
export INPUTS RUNS="$WORK/full-matrix" RECIPE=configs/benchmark.json
sbatch --output="$WORK/hrc-%A-%a.log" configs/tcml.sbatch
```

Use a persistent private shared directory for `WORK` on TCML. For the first full run we used the same training script on three NVIDIA L40S GPUs, one per seed, with the archived container and the two-sided assignment. Use the following submission in place of the historical one above. Generate the split file first and export the environment variables above. Evaluate once all three tasks succeed.

```bash
export INPUTS ARIA_CONTAINER RUNS="$WORK/full-matrix" RECIPE=configs/benchmark.json
sbatch --partition=L40Sday --output="$WORK/hrc-%A-%a.log" configs/tcml.sbatch \
  --validation-people "$WORK/sensitivity.json"
# After training, in the same container environment on an allocated GPU
singularity exec --nv --cleanenv "$ARIA_CONTAINER" python3 -B -m hrc.benchmark evaluate \
  --data "$INPUTS" --runs "$RUNS" --config "$RECIPE" --split validation \
  --device cuda --output "$WORK/validation-report"
```

Check the queue before requesting a full allocation. The tested script has no automatic submission step.

## Weights and demonstration

**Research weights.** Use `MODEL=weights/joint-pilot/best.pt` for the archived learned-gate pilot. Its matching input manifest has SHA-256 `8cdd9ad7677915d92e29e3e8269906c019201e28d20f293ae720a41888d077da`. New benchmark checkpoints are created by training. The quick start builds synthetic checkpoints and uses the same evaluation entry point. [Saved weights and checksums](weights/README.md)

For archive replay, set `MODEL` to a matching checkpoint and `KEY` to a training recording key from the private manifest. Output starts after 20 ticks. Use a new JSONL path for machine-readable events, or omit `--jsonl` for the GUI.

```bash
python -m hrc.deployment.replay --data "$INPUTS" --recording "$KEY" \
  --checkpoint "$MODEL" --frames 45 --jsonl "$WORK/events.jsonl"
```

**Vision weights.** For native RGB install `requirements-aria.txt` and set `CLIP` and `YOLO` to local weight files. The loader checks both digests. Use the [OpenAI ViT-B/32 download](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt) from the [OpenAI registry](https://github.com/openai/CLIP/blob/main/clip/clip.py). Obtain [YOLO11n detection weights](https://docs.ultralytics.com/models/yolo11/) in an empty external weights directory with `python -c 'from ultralytics import YOLO; YOLO("yolo11n.pt")'`. The reference copy is `Data_collection/demo_models/yolo11n.pt`. If an upstream file changes, use the authorized matching copy. Check redistribution terms separately.

| File | Expected SHA-256 |
| --- | --- |
| ViT-B-32.pt | `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af` |
| yolo11n.pt | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |

**Recorded glasses.** Set `VRS` to one authorized recording. This is a detector replay with a fresh clock and tag estimate. It is separate from the marker-based evaluation. The server buffers the requested frames in memory before printing its loopback URL.

```bash
python -m hrc.deployment.replay --vrs "$VRS" --checkpoint "$MODEL" \
  --clip "$CLIP" --yolo "$YOLO" --frames 45
```

**Live receiver.** On a provisioned Gen2 workstation, supply its Aria receiver interface as `RECEIVER_ADDRESS`. The SDK needs working streaming certificates and an externally started stream with RGB, gaze, both hands, calibration and high-frequency VIO. The receiver uses port 6768 by default. The dashboard stays on loopback. Check the SDK and the device profile in the lab before an experiment.

```bash
python -m pip install projectaria_client_sdk==2.5.1
python -m hrc.deployment.live --address "$RECEIVER_ADDRESS" --checkpoint "$MODEL" \
  --clip "$CLIP" --yolo "$YOLO"
```

The live worker drops queued packets older than 500 ms and resets history on a timing gap. The UI clears after one second without fresh input. If throughput cannot sustain 20 consecutive 100 ms ticks, it may remain in warm-up. Measure that rate on the target hardware. Restart the receiver for each recording or calibration change.

YOLO supplies up to nine current boxes for apple, banana, bottle, cup and cell phone. The model scores each centre independently of its class name. A candidate index is local to one exposure. Recording-trained marker proxies and YOLO centres differ. The GUI shows conditional choices, raw class probabilities, observed wrists and available finger joints. Missing calibration leaves the 3D panel empty.

For integration, consume the return value of `Predictor.step` at each synchronized tick. Before warm-up it returns `None`. Version 1 events contain device time in ns, source, phase distribution, conditional instance and uv, conditional hand, measured poses and validity through missing fields. Only local observations are emitted. The robot application must independently establish persistent instance identity, calibrated 3D localization, frame transforms, freshness and authorization for motion. No motion interface is connected here.


The quality field is an observation advisory. It always sets `motion_allowed` to false. The GUI shows the forward-pass duration separately from callback age. The default 0.60 probability threshold is illustrative and uncalibrated. A missing frame, missing required sensor, low score, absent requested candidate or missing receiving wrist produces a hold reason. Live observations older than 500 ms are marked stale and disappear after one second. Treat silence and timeouts as a stop condition in any downstream consumer. Replay results are never a live command source.
