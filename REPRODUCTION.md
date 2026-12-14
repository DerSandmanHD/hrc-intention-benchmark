# Reproduction and deployment

Run commands from the repository root in the environment created in the [quick start](README.md). Python 3.10, PyTorch 2.8 and NumPy 2.2.6 were checked on Apple Silicon. Use a fresh environment to avoid conflicting OpenMP libraries. Keep the Git revision, input manifest digest, resolved run configuration and environment with each private result. The programs refuse to replace existing output directories or files.

## Choose a data path

**Prepared inputs.** Obtain the restricted December joint pilot `inputs/` directory, including the original `manifest.json` and every referenced NPZ, through the study custodian. Define `INPUTS` as its path and `WORK` as a new, private working directory. Skip extraction if using that package. Python needs only the base requirements for fitting, evaluation and archive replay.

**Extraction from the frozen sources.** Set `ROOT` to an approved read-only copy of the complete thesis study tree and `WORK` to an empty writable directory outside it. The inputs are the selected original VRS, causal masters and reports, calibrated marker CSVs, frozen 5 Hz CLIP caches, reviewed annotations, dataset descriptor, sampling audit and artifact lock. This release begins at those upstream products. It does not rerun MPS, speech annotation or historical CLIP cache generation. A code-only checkout or a folder of videos is insufficient.

```bash
python -m pip install -r requirements-aria.txt
python -m hrc.preprocess.reviews --root "$ROOT"
python -m hrc.preprocess.verify --root "$ROOT" --lock-dir "$ROOT/reproducibility" \
  --output "$WORK/verification.json"
INPUTS="$WORK/inputs"
python -m hrc.preprocess.prepare --root "$ROOT" --output "$INPUTS"
```

Check the review counts against the [plan](RESEARCH_PLAN.md). Missing reviews or disagreements with available reports cause a nonzero exit. The verifier checks the lock and descriptor digests, the cohort audit and 214 sets of masters, reports, visual caches and marker sources. The extractor also checks VRS hashes, exposure times and cache frame indices. Inspect `coverage.json` before training. An optional `--limit 1` extraction into a separate directory exercises the path on one recording. The loader rejects partial real cohorts.

If the extension is available, audit it separately with the following command.

```bash
python -m hrc.preprocess.marker_free --root "$ROOT/Data_collection/object_marker_free_v1" \
  --output "$WORK/marker_free.json"
```

### Data contract

- Each archive uses the [ordered schema](hrc/protocol.py). A history covers 20 ticks at 10 Hz. Its first and last samples are 1.9 s apart. The endpoint determines eligibility. No window crosses recordings.
- RGB is a frozen 512-D ViT-B/32 embedding and validity flag. Only the latest device-time exposure at or before the tick is used, at most 250 ms old. Tracking uses the latest RGB exposure within 50 ms, then the latest sensor packets at or before that exposure within 50 ms. Native image coordinates are normalized by width and height, with u right and v down.
- The 36 channels contain gaze uv, validity and table fallback, device pose and validity, then each wrist's confidence, uv and validity, xyz, quaternion and robot-frame validity. Positions are metres. Quaternion order is xyzw. The first eight observations of the 10 cm AprilTag 0 anchor the VIO session starting at the eighth exposure. Verify the table-plane assumption for depth fallback.
- Nine padded slots represent ArUco IDs 6–14 as projected marker origins. Each token contains only uv and validity. The target slot comes from the reviewed ID in the master report. Its coordinates are read from the selected observation. A missing target contributes no selection gradient. Empty candidate sets yield no selection.
- Continue covers START up to SECOND, Fetch covers SECOND through DONE and Handover starts at THIRD. The unlabelled gap can supply context. Only certain annotations supervise learning. Hand side is scored on true Handover. The default object scope is true Fetch. Use `fetch-handover` in a separate config only if identity during Handover has been confirmed.
- The model receives only `rgb`, `rgb_valid`, `sensor` and `candidates`. The loader checks a digest of all recording–person–split assignments, rejects duplicate archives and overlapping participants, and checks hashes for the opened split. No global PCA or standardization is fitted. The model predicts only at the last tick, so attention may span the observed history.

## Fit and evaluate

The following full experiments are planned and require approval before launch. The two configurations share the zero-weight additive CLIP reference. Write results to different directories. CPU is the default. For supported CUDA environments use `--device cuda` and set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting Python.

```bash
python -m hrc.train --data "$INPUTS" --config configs/benchmark.json --output "$WORK/benchmark"
python -m hrc.train --data "$INPUTS" --config configs/pose_ablation.json --output "$WORK/pose"
MODEL="$WORK/benchmark/clip_transformer_seed42_pose0/best.pt"
python -m hrc.evaluate --data "$INPUTS" --checkpoint "$MODEL" \
  --split validation --output "$WORK/validation.json"
```

Each run directory contains `metrics.json` and `best.pt`. The matrix summary reports per-seed validation scores, means and sample SD, plus paired auxiliary-minus-zero differences when applicable. Training opens train and validation data only. Standalone evaluation uses the exact input manifest recorded in the checkpoint. Rebuilding an archive can change its hash. Keep the original package for replay or train a new checkpoint on the new manifest. Freeze models before running `--split test` with a fresh output filename for each selected run.

Confusion rows are true classes, columns are predictions. The order is Continue, Fetch, Handover and left, right. An unsupported class contributes zero to fixed-class macro-F1. Undefined conditional rates are null. The object score divides correct selections by all eligible annotated windows. Candidate recall gives the ceiling. The visible-only subset, multiple-candidate subset, normalized image L2 error, uniform choice and nearest valid gaze provide context. Missing gaze counts as a baseline miss. Joint scores also require the correct phase. Per-person summaries use equal participant weights across defined scores and disclose denominators.

## Weights and demonstration

**Research weights.** The archived full learned-gate pilot is compatible for inference. Obtain `output/paper_joint/checkpoints/learned_full_seed42/best.pt` from the authorized thesis handover or the corresponding `learned_full_seed42/best.pt` in the restricted pilot runs. Its SHA-256 is `43cb9338d4557184b9086a13c239e6c8df6a05b10b00a5673e072f8c0e6dd535`. The matching manifest SHA-256 is `8cdd9ad7677915d92e29e3e8269906c019201e28d20f293ae720a41888d077da`. No public checkpoint link exists for the seven new configurations. The quick start builds working synthetic checkpoints locally.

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
