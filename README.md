# Intention recognition for human–robot collaboration

In my master's thesis, I used recordings from Aria glasses to study user intention and hand motion. I'm continuing that work here. I want to find out how well different models can recognize what a person is doing, which object they want, and which hand they will use to receive it.

The models look at about two seconds of observations. They use gaze, head motion, measured wrist positions and orientations, and the 2D positions of visible objects. Three of the seven variants also use CLIP features from the camera images. The main model uses the current wrist measurements. A separate experiment tests whether adding a future-wrist loss during training helps with intention or hand classification.

## Check the public release

Start with the unit tests for data alignment, label handling and evaluation. The weight verifier checks the manifest and runs synthetic forward passes. Neither step requires participant recordings. For the scope of each result, see [the protocol](FINAL_PROTOCOL.md) and [reproduction notes](REPRODUCTION.md).

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The example below uses Bash.

## Run a small example

You can try all seven models on a CPU with Python 3.10. The example uses synthetic data and runs one training step per model. The public repository also includes [15 saved checkpoints](weights/README.md) and their supporting files. The study recordings, extracted features and new training outputs stay in controlled storage.

```bash
git clone https://github.com/DerSandmanHD/hrc-intention-benchmark.git
cd hrc-intention-benchmark
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m hrc.verify_weights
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

I keep the recordings and derived features outside GitHub. If you have the original recordings and reviews, start with the [two-recording check](REPRODUCTION.md#directly-from-the-glasses-recordings). To use the historical inputs, get the prepared folder from the project data custodian. It contains `manifest.json` and the NPZ files it refers to. The benchmark configuration uses the same participant split and training settings for all seven models. I use [one command for training and evaluation](REPRODUCTION.md#run-a-whole-matrix-or-one-model) to compare the models and generate tables. [Training and reproduction guide](REPRODUCTION.md)

For the **joint intention, object and hand pilot**, the checkpoint is already in this repo. To evaluate its original scores, use the matching input manifest and NPZ files. I also included **all six final thesis checkpoints** for the +1 s and terminal models, their training code and both recipes. You can load all 15 saved models without the study recordings. Training the thesis models from scratch requires the original training data. I haven't checked whether a new training run produces identical weights. [Saved weights](weights/README.md) · [Original thesis models](legacy/README.md)

The [held-out protocol](FINAL_PROTOCOL.md) describes the hypotheses and scoring rules. The [reproduction guide](REPRODUCTION.md#freeze-the-final-comparison) covers the checkpoint lock and paper tables.

## Where the code is

| What | Where |
| --- | --- |
| Prepare the recordings and build training windows | [hrc/preprocess/](hrc/preprocess/) and [hrc/data.py](hrc/data.py) |
| Define the seven models | [hrc/model.py](hrc/model.py) |
| Train and compare pose losses and object selection methods | [hrc/train.py](hrc/train.py) and [configs/](configs/) |
| Evaluate a checkpoint | [hrc/evaluate.py](hrc/evaluate.py) |
| Replay recordings with YOLO and measured hands | [hrc/deployment/](hrc/deployment/) |

## Current status

I rebuilt the pilot inputs on TCML from the frozen sources. With Aria Tools 2.1.2, all 214 feature files and the manifest matched the archive byte for byte. I also tested the direct extraction on two VRS recordings. All seven models finished training with three seeds each on the split that includes both hands in validation. I reloaded all 21 checkpoints and [checked the validation results](REPRODUCTION.md#check-a-completed-validation-run) against the training logs. Every score matched. After the separate validation ablations I froze the original 21 models and evaluated them once on the held-out recordings. The numerical reports and newly fitted weights are in restricted project storage. I also ran a short YOLO replay with the pilot weights. Live tests with the glasses and the robot study are still ahead.

The original dataset has 214 recordings from 25 people. The historical validation split only has right-hand receiving examples, so I added a [second split](REPRODUCTION.md#choose-a-validation-split) that includes both hands. The target marker was detected at the end of 60.9% of annotated Fetch windows in the test split, and the 50 extra recordings without object markers still need target labels. The research plan explains how I account for these limits and what I want to test next. [Research plan](RESEARCH_PLAN.md)
