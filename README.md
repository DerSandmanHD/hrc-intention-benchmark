# Intention recognition for human–robot collaboration

In my master's thesis, I used recordings from Aria glasses to study user intention and hand motion. I'm continuing that work here. I want to find out how well different models can recognize what a person is doing, which object they want, and which hand they will use to receive it.

The models look at about two seconds of observations. They use gaze, head motion, measured wrist positions and orientations, and the 2D positions of visible objects. Three of the seven variants also use CLIP features from the camera images. The main model uses the current wrist measurements. A separate experiment tests whether adding a future-wrist loss during training helps with intention or hand classification.

## Run a small example

The easiest way to try the repo is to run it on synthetic data. This takes one small training step per model and works on a CPU with Python 3.10. Run these commands from the repository folder.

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

Open the local address printed by the last command to see the predictions and the simulated wrist measurements. The scores for all seven runs are in `$WORK/runs/summary.json`. Tests that use Aria are skipped if the optional libraries are missing.

## Train or reproduce a run

To train on the study recordings, get the prepared data folder from the project data custodian. It contains `manifest.json` and the NPZ files it refers to. The benchmark configuration uses the same participant split and training settings for all seven models. The guide explains how to prepare the data from the archived sources, train, and evaluate a saved checkpoint. [Training and reproduction guide](REPRODUCTION.md)

For the **joint intention, object and hand pilot**, the checkpoint is already in this repo. To evaluate its original scores, use the matching input manifest and NPZ files. The **original thesis models** have their training code, two main training recipes and the available saved checkpoints here too. [Saved weights](weights/README.md) · [Original thesis models](legacy/README.md)

## Where the code is

| What | Where |
| --- | --- |
| Prepare the recordings and build training windows | [hrc/preprocess/](hrc/preprocess/) and [hrc/data.py](hrc/data.py) |
| Define the seven models | [hrc/model.py](hrc/model.py) |
| Train and compare pose-loss weights | [hrc/train.py](hrc/train.py) and [configs/](configs/) |
| Evaluate a checkpoint | [hrc/evaluate.py](hrc/evaluate.py) |
| Replay recordings with YOLO and measured hands | [hrc/deployment/](hrc/deployment/) |

## Current status

I've checked the training and evaluation pipeline on synthetic data and tried the new inference code on an Aria recording. The full benchmark on the real dataset, live tests with the glasses, and the robot study are still ahead.

The original dataset has 214 recordings from 25 people. The validation split only has right-hand receiving examples. The target object is visible in 60.9% of annotated Fetch windows in the test split, and the 50 extra recordings without object markers still need target labels. The research plan explains how I account for these limits and what I want to test next. [Research plan](RESEARCH_PLAN.md)
