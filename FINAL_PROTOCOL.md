# Held-out evaluation protocol

## Scope and approval

The comparison uses exactly the seven models in `configs/benchmark.json` and seeds 42, 43 and 44. The model with modality gating was identified on validation as the candidate for the object comparisons below. Architectures, inputs, sampling, loss weights, decision rules and checkpoint selection are closed. There is no test-time tuning, thresholding, calibration or model substitution. The test is a historical holdout for this benchmark. Earlier thesis analyses and coverage audits used the same wearers. Treat this as a within-study replication with exploratory inference.

The private lock created by `python -m hrc.final freeze` identifies every selected checkpoint by digest and epoch, the source files, recipes, validation reports, split, scoring code and this protocol. It requires the complete validation audit for 21 primary fits and 27 additional fits. Only the original 21 are evaluated on test. The additional fits address pose loss, alternate instance heads and input removal on development data only. Single-task training, detector evaluation and robot trials are separate research questions.

**A successful freeze does not grant authorization.** Obtain explicit approval of the frozen scope and lock digest before submitting the held-out job. Use a single run directory. Keep the report, outputs and lock under restricted access. Postprocess the saved report without rerunning inference. If evaluation fails, record the reason and inspect partial files before any recovery. Retain the original lock and decisions.

## Data and decision rules

- Frozen pilot archives, participant-grouped assignment with 165/26/23 recordings. The held-out 23 recordings belong to three people. Run the study container with PyTorch 2.4.1+cu124 on an L40S, batch size 32. Select the earliest maximum validation intention macro-F1 over 20 epochs. Keep all seeds.
- Score every labelled endpoint with a complete 20-tick history at 10 Hz. Missing observations use the original masks. No phase label, target identity, chosen side, event boundary or future measurement enters the forward pass. Report counts and retain missed candidates as errors. No filtering by predicted phase, prediction confidence or detector success.
- Phase classes in order are Continue, Fetch and Handover. They represent instructed phases. Fetch is indicated target selection. On true Fetch score the reviewed object instance among current marker candidates. On true Handover score the annotated receiving side. Use argmax, with first slot on ties. No object is emitted for an empty set. Exclude unknown arguments from their own denominator and from joint scoring.
- Nearest gaze selects the visible centre minimizing squared distance to gaze in normalized image coordinates. Invalid gaze or an absent target counts as a miss. Uniform random selection is integrated exactly per endpoint. Its expected hit rate is 1/K if the true instance is one of K visible candidates and zero otherwise. Both baselines use all annotated Fetch windows. Neither baseline predicts phases or hands.

## Endpoints and error analysis

Report pooled window scores as mean and sample SD over seeds. Separately report each wearer's seed mean and the equally weighted wearer mean with a 95% interval. Keep per-seed confusion counts and supports. Rows are truth, columns prediction. Normalize rows per seed before averaging. A missing class has an undefined recall. Fixed-class macro-F1 assigns zero to a class with zero F1 denominator. Leave other undefined metrics blank.

1. Intention accuracy, fixed three-class macro-F1, precision and recall by class. Inspect Fetch to Handover and Handover to Fetch confusion.
2. Receiving-hand accuracy, fixed two-class macro-F1, left/right recall and balanced accuracy. The latter requires both sides. Report majority-right as a constant comparator based on training support.
3. Instance top-1 over all annotated Fetch windows, recall ceiling, top-1 given target detection, multiple-candidate accuracy, normalized L2 centre error given detection, and both baselines. Distinguish missing target from wrong choice among detected targets. The marker centre approximates an instance location.
4. Joint accuracy requires phase plus every applicable argument. Report phase-plus-object and phase-plus-hand accuracy separately, and partition failures into phase errors and argument errors given correct phase. For each recording and phase also report correctness at the first eligible decision and the mean within that phase, with no second model selection step.

## Prespecified comparisons

All directions below express hypotheses. Use paired two-sided tests for the four comparisons. A positive difference favours the first condition.

| ID | First condition | Reference | Endpoint |
| --- | --- | --- | --- |
| H1 | Additive CLIP Transformer | Vanilla Transformer | Intention macro-F1 |
| H2 | CLIP with modality gating | Additive CLIP Transformer | Joint accuracy |
| H3 | CLIP with modality gating | Nearest gaze | All-target object top-1 |
| H4 | CLIP with modality gating | Uniform choice | All-target object top-1 |

Average matched seeds within wearer first. Compute contrasts within the same wearers, with the same eligible windows. Use 10,000 percentile bootstrap draws of entire wearers with replacement, RNG seed 42. Enumerate all sign flips of the wearer differences. Apply Holm adjustment across H1–H4 at family alpha 0.05. Omit an interval or test with fewer than two eligible people. With three wearers the smallest possible two-sided exact p-value is 0.25. Report effects, individual variability and limitations. These comparisons cannot establish significance or population-wide superiority. Never treat overlapping windows or seeds as independent users.

The study cannot establish spontaneous assistance requests, transfer success, causal effects of attention or deployment safety. Differences in CLIP availability change input information. The protocol asks participants to look at the target, making nearest gaze especially relevant. Report all seven models irrespective of rank. Reserve new wearers for independent confirmation.
