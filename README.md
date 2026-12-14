# Egocentric intention recognition for human–robot collaboration

Given two seconds of wearable observations, the model classifies the current phase, selects a visible object during Fetch and identifies the receiving hand during Handover. The display shows the measured wrists. The system emits perception records and sends no robot commands.

**Start here for the supervisor.** The [research plan](RESEARCH_PLAN.md) gives the thesis audit, evidence for dropping pose prediction, dataset comparison and proposed experiments. The [reproduction guide](REPRODUCTION.md) covers private inputs, weights, evaluation and Aria operation. This repository has an independent history and contains code and documentation only.

## Run a small example

Use Python 3.10 from this directory. The following commands need no participant data, glasses, GPU or model downloads beyond installing the dependencies. Each model takes one optimization step on 32 synthetic windows. The example verifies the software and produces no research evidence.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
WORK="$(mktemp -d)"
python -m hrc.preprocess.fixture --output "$WORK/data"
python -m hrc.train --config configs/smoke.json --data "$WORK/data" --output "$WORK/runs"
MODEL="$WORK/runs/clip_transformer_seed42_pose0/best.pt"
python -m hrc.evaluate --data "$WORK/data" --checkpoint "$MODEL" \
  --split validation --output "$WORK/validation.json"
python -m hrc.deployment.replay --data "$WORK/data" --recording demo2 --checkpoint "$MODEL"
```

Open the loopback address printed by the last command. Play or scrub the 45 decisions. The example uses a coordinate grid and synthetic wrist measurements. Real RGB, YOLO classes and finger landmarks require the optional vision dependencies. Stop the viewer with Ctrl+C. Read `$WORK/runs/summary.json` for all seven runs. The Aria tests skip if the optional libraries are absent.

## What to review

| Topic | Entry point | Key decision |
| --- | --- | --- |
| Observations and labels | [Preprocessing](hrc/preprocess/prepare.py) · [Windows](hrc/data.py) | Every input stops at the decision tick. IDs only associate labels with candidates. |
| Models | [Joint predictor](hrc/model.py) · [Seven variants](configs/benchmark.json) | Same phase, candidate and hand heads across architectures. |
| Training | [Trainer](hrc/train.py) · [Pose comparison](configs/pose_ablation.json) | Zero pose loss by default. A training-only readout tests two auxiliary weights. |
| Evaluation | [Scoring](hrc/evaluate.py) | Missing targets count as misses. Participant and window averages are separate. |
| Deployment | [Inference](hrc/deployment/inference.py) · [Replay](hrc/deployment/replay.py) · [Live receiver](hrc/deployment/live.py) | The same scorer consumes marker locations or YOLO box centres. |

## Readiness

The original 214 recordings cover 25 people. The historical validation split has 21 right-handed receiving labels and no left-handed labels. The test target appears in only 60.9% of annotated Fetch windows. The separate 50 marker-free sessions lack intended-object labels. Resolve the meaning of Fetch and the evaluation cohort before interpreting system accuracy.

The implementation has passed synthetic training, checkpoint replay and a short recorded Aria integration check. Full retraining, physical calibration, live throughput and a robot user study remain open. No experiment results from this new benchmark are claimed. Keep inputs, outputs, participant mappings and weights in approved storage outside this checkout.
