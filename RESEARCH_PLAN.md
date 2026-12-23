# Research plan for egocentric intention recognition in HRC

**Decision for the paper.** Establish the dataset and a causal, subject-disjoint benchmark first. The strongest immediate test is whether temporal context improves target selection beyond looking at the candidate nearest to the gaze point. Treat robot execution and a controlled user study as a second stage.

**First full benchmark · 23 December 2026.** We completed training and validation with revision `5e80168` on TCML with the frozen pilot inputs, [benchmark recipe](configs/benchmark.json) and [two-sided validation split](REPRODUCTION.md#choose-a-validation-split). There are 165 training recordings, 26 validation recordings and 23 held-out recordings. Each of the seven architectures trained for 20 epochs per seed (42, 43 and 44). The saved checkpoints confirm 48,049 training and 9,061 validation windows per seed, Fetch-only object supervision and zero pose loss. Independent validation and the [audit](REPRODUCTION.md#check-a-completed-validation-run) at revision `00717e0` verified all 21 selected checkpoints. The first maximum of intention macro-F1 was selected for each fit. All pooled validation metrics matched the training logs exactly after reloading. The test data and additional ablations were excluded. The checkpoints from this run and the numerical reports remain in controlled storage. See [earlier checks](#checks-after-implementation).

**Development closure · 23 December 2026.** All 27 additional fits at revision `23fb2fa` completed and passed independent validation. We checked 48 training histories, selected epochs and checkpoint digests, and rehearsed the event analysis on validation. The private evidence lock was generated and verified with revision `3163709` before the held-out evaluation. See the [protocol](FINAL_PROTOCOL.md) and [reproduction procedure](REPRODUCTION.md#freeze-the-final-comparison). The separate development arms cannot replace a primary model. Study reports and all newly fitted weights stay outside Git.

**Held-out run · 23 December 2026.** The approved comparison at revision `3163709` ran once on the original 21 selected checkpoints. The 27 development fits were excluded. We verified the output hashes, class counts, event totals, confusion matrices and joint accuracy from the saved report. The reserved test folder and private lock remain on the cluster. Use the existing report for further tables. This split has now been evaluated. Any model change informed by these results needs independent confirmation on new wearers.

### Which labels support this benchmark?

The thesis methods chapter, “Recording Procedure” and “Audio-Based Phase Segmentation”, describes a sequence of instructions. Participants first interacted with objects, then selected, looked at and pointed to one item between SECOND and DONE. After THIRD they extended the receiving hand. The benchmark predicts these recorded phases. The protocol does not independently establish a spontaneous change in the need for assistance. Since participants were instructed to look at the item, nearest gaze is an important baseline.

The two planning notes from 4 December describe different experiments. *TODO*, section 2, assigns object selection to Fetch. *Compact Joint Prediction*, sections 1–3, proposes self-retrieval versus robot assistance and scores the intended instance in both. The existing recordings support the revised December pilot protocol. We score the reviewed marker on Fetch and the receiving side on Handover. A known missing target counts as a miss. Scoring the object again on Handover would require evidence that the same target still applies. Any claim about self-retrieval versus assistance needs independently labelled choices.

The earlier five-condition study in sections 5–6 compares spatial handover strategies, including predicted wrist positions. The [study below](#proposed-robot-study) proposes comparing selection policies with a common controller. Which question to test on the robot remains a separate decision. The original methods chapter describes verbal consent for thesis use. Check institutional approval for the intended publication and any additional data access before sharing recordings or identifiable examples.

## Reproducibility audit and milestones · 23 December 2026

This table is the initial audit. See the [subsequent checks](#checks-after-implementation) for the current state. The starting point was GitHub main `5e598e0` and matching local HEAD. Fresh clone on macOS ARM, Python 3.10, separate venv. Both pip checks passed, 12 base tests plus 5 optional tests passed. The README fixture trained seven single batches, independent validation wrote JSON, all ten weight files passed digest/load/forward checks and replay returned 15 observations on a training VRS. No absolute workstation paths found in tracked source or recipes.

| Component | Evidence at audit | Missing or at risk | Priority | Estimate |
| --- | --- | --- | --- | --- |
| Access and setup | Clone and two dependency sets tested | Verify supervisor credentials separately, Linux/CUDA untested | P0 | 0.5 day |
| Sources | Descriptor and sampling digest pass. 112 selected local VRS by name (101 train, 4 validation, 7 test). | Only one out-of-date master report, no complete pilot inputs or frozen visual cache. TCML SSH timed out. | P0 | 1–2 days plus access |
| Ground truth | Locked reviews and local manifest agree on side, target, confidence and ordered command times for 214 sessions. Extra 50 records match archived inventory. | No independent class/instance boxes or marker-free targets. One-sided validation and strong wearer dependence. | P0 | 1–2 days plus annotation |
| Extraction | Locked path starts at masters and CLIP caches. Backward alignment and input whitelist tested. | Direct VRS extraction, sensitivity split, end-to-end repeatability | P0 | 2–3 days |
| Seven models | Common 20-tick window, head masks and training schedule. Separate train-only xyz readout. | Small real checks, batch evaluation, resource measurement, TCML launcher | P1 | 1–2 days |
| Scores | F1, confusion, conditional and paired scores exist | Precision/recall, exact joint accuracy, balanced hand score, intervals, comparisons, tables and plots | P1 | 2 days |
| Legacy | All six seed/config pairs resolve. Trainer imports with pandas. | Local manifest differs from lock and statuses fail the historical filter. Five final checkpoints optional. | P1 | 0.5 day plus archive |
| GUI | Local YOLO replay and current wrists work | Separate latency and stale/uncertain state, live hardware validation | P2 | 1–2 days plus lab |
| Paper | Initial comparisons and protocol exist | Primary-source matrix, ablation order, power and analysis plan | P2 | 2 days plus pilot |

At audit time ten files were available for inference. Historical scores additionally require their exact evaluation inputs, matching preprocessing and selected weights. The two main training recipes reconstruct hyperparameters and splits with the external frozen sources. We later located and verified the other five primary checkpoints. Bitwise reproduction has no supporting test across machines. The older demos and adaptation runs have distinct provenance.

### Milestones and acceptance checks

1. Rebuild inputs from VRS and locked reviews on a small development subset twice. Compare arrays, timestamp bounds, annotation joins, class support, sensor availability and visibility. Keep partial data out of full runs. Freeze a second grouped split with both sides and unchanged historical test membership.
2. Run one optimizer step per architecture on the same real training sample. Independently reload and evaluate on validation. Test pose weights on a tiny sample, check failure cases and verify no test access in fitting. Check the submission script without scheduling work.
3. Produce machine-readable and paper-ready validation reports with denominators and participant-level paired uncertainty. Validate metric edge cases by hand. Keep held-out evaluation explicit.
4. Replay a real stream with the pilot, verify measured hands, boxes, probabilities, timing and abstention. Document hardware, data and scientific limits. Final check from a fresh private clone.
5. After approval and access, profile one full epoch, freeze inputs and decisions, then schedule the matrix. Retain the historical test as a comparison only. Independent participant confirmation and physical trials follow separately.

GPU planning assumption for 50,534 training windows, 32 per batch, 20 epochs: 31,600 optimizer steps per fit. At an **assumed** 5–30 ms/step including transfer, plus 25% validation and I/O allowance, budget 0.055–0.33 GPU-hours per fit. The 21-run matrix needs about 1.15–6.91 GPU-hours. Two additional pose weights across three seeds need 0.33–1.98 hours if zero is reused (0.49–2.96 hours for all nine runs). Each further three-seed condition adds 0.16–0.99 hours. These scenarios exclude feature generation and queues. Measure on the target GPU before allocating the full workload.

## Audit before implementation · 14 December 2026

The audit covers the local thesis checkout at 9901d8a including uncommitted changes. The remote-tracking ref aa0baa8 and the local working tree differ. In particular, the 8 December pilot is outside the local commit. The two 4 December planning documents describe an earlier wrist forecasting objective. We retain their variable candidate set, masking and study ideas. The revised task uses measured wrists and predicts the receiving side.

| Requirement | Evidence in the source checkout | Work for the compact release |
| --- | --- | --- |
| Current hands | Training/model.py still predicts pose. Training/paper_joint/model.py already omits pose and uses measured hands. | Keep that model interface. Isolate a training-only auxiliary loss comparison. |
| Architectures | Training/model.py has MLP, GRU, temporal, temporal/channel and modality fusion. Training/paper_joint adds a set scorer and residual controls. Its MLP, GRU and Transformer all see CLIP. | Reuse the joint heads, distinguish sensor baselines from CLIP and implement all seven under one protocol. A residual gate is a different intervention from temporal/channel fusion. |
| Inputs and labels | Code/build_master_dataset.py defines phases and writes target and side columns. Training/paper_joint/prepare.py reads native tracking, calibrated markers and frozen visual features. | Extract minimal dependencies, enforce a feature whitelist and validate split, timestamps, hashes and supervision. |
| Object grounding | Recording-level target IDs and receiver sides exist for 214/214 in the local review join. Marker-free reviews have no intended instance. | Reproduce coverage, handle empty sets and missing targets, define independent instance annotation and detector matching. |
| Evaluation | Training/paper_joint/train.py evaluates overlapping windows. output/paper_joint/REPORT.md describes a small validation pilot. | Separate evaluation from fitting, include candidate recall, conditional and end-to-end accuracy, subject-level summaries and paired controls. |
| GUI | Training/aria_live_inference.py and aria_dashboard show observed hands, gaze and YOLO. Paper mode hides the intention panel and still runs a thesis checkpoint. | Pass detector centres into the joint scorer, show predicted state, preserve measured pose and publish observation-only records. |
| Release | The existing checkout mixes data, notebooks, results, recordings, user-specific paths and experiment history. Local masters and caches are incomplete. | Start with empty Git history. Keep code, configs, tests and documentation in an independent history. The private repo also includes the approved checkpoints listed in the weights inventory. |

## Dataset evidence and limitations

Joined the 214 frozen sequence keys in sampling_by_sequence.csv to 244 unique manual review rows. All 214 carry a target in 6–14 and confidence “certain”. This describes the annotation field, not independent agreement. The window counts below come from the archived December extraction (coverage.json). We confirmed these counts separately against the complete controlled pilot inputs on TCML.

| Split | People | Sessions | Left / right | Labelled windows | Visible Fetch target | Seen within history |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 19 | 170 | 67 / 103 | 50,534 | 7,456 / 9,758 (76.4%) | 9,093 |
| Validation | 3 | 21 | 0 / 21 | 6,576 | 977 / 998 (97.9%) | 998 |
| Historical test | 3 | 23 | 7 / 16 | 7,320 | 700 / 1,150 (60.9%) | 1,021 |

1. The visibility fraction caps all-target accuracy for a current-candidate selector. A marker centre approximates an instance location. A box centre, physical object centre and grasp point can differ. The train, validation and test ceilings differ markedly.
2. With zero left labels in validation, fixed two-class macro-F1 cannot exceed 0.5. Report class support and confusion. Use participant-grouped validation with both sides represented for the hand study. Earlier thesis work used the historical test. Reserve new wearers for confirmation.
3. The 50 additional recordings come from one wearer. Use them for a separate shift study. Require independent confirmation of the intended instance before scoring selection. A detector label or gaze fixation cannot establish intent.
4. In the archived short pilot (2,048 training windows, two epochs), nearest gaze achieved 838/998 on validation. The best reported learned mean was about 0.59. Differences in objectives, RGB and pose targets preclude attributing changes against thesis scores to one factor.

## Implementation order and evaluation design

1. Preserve cohort and data provenance. Check master labels against reviews. Select only observations at or before each decision. Never use target IDs, chosen-hand features, event times, recording order, labels or future samples as model inputs. Audit candidate permutations, missing values and label perturbations.
2. Implement MLP, GRU, vanilla Transformer and temporal/channel gated Transformer on common nonvisual signals and object positions. Add frozen CLIP to the Transformer with additive fusion, modality weighting or cross-attention. Keep identical heads and participants. Report parameter counts and runtime. Compare the additive CLIP model with vanilla to isolate appearance.
3. Use a single deterministic paired training and validation protocol. Select by validation intention macro-F1 with earliest ties. Compare zero, reduced and full auxiliary pose weights at fixed architecture, sample order and seeds. Measure paired changes in intention and hand F1. Do not select on test.
4. Integrate perception and replay, then validate live calibration and repeated detections. Freeze the study protocol before introducing physical robot motion.
5. Freeze manifests, code revision, hyperparameters and training budget with the supervisor before full runs. Publish per-seed metrics, support and failure cases. Keep participant metadata, credentials and recordings in controlled storage.

## Findings on the historical pose objective

The final thesis table in `thesis_final_v2_corrected_alignment/final_summary/final_seed_results.csv` contains a matched ablation. The two configurations agree on data, architecture and training settings except for pose weight. Both select by validation intention macro-F1 and share the same historical test endpoints (2,199 phase windows, 304 hand windows). Values are means and sample SD over seeds 42–44.

| Historical residual model | Intention macro-F1 | Receiving-hand macro-F1 |
| --- | ---: | ---: |
| Standard pose loss, weight 1 | 0.8280 ± 0.0152 | 0.9477 ± 0.0132 |
| No pose loss, weight 0 | 0.8267 ± 0.0104 | 0.9535 ± 0.0025 |
| Mean change when removed | −0.0014 | +0.0058 |

The signs reverse for seed 43 compared with 42 and 44 on both outcomes. These results offer no consistent improvement across seeds. The reduced output contract and measured-hand deployment motivate the zero-loss primary system. The older data representation and absence of an instance head limit transfer of these estimates.

## Release status and benchmark contract

The [reproduction guide](REPRODUCTION.md) describes the implemented pipeline. The primary models share width 48, a hierarchical three-class distribution, a masked instance scorer and a two-class receiving-side head. A shared MLP maps every visible centre into a token. Their masked mean summarizes the scene at each tick. A query derived from the final representation scores the current tokens. This preserves different instances of one class and avoids learning slot IDs. Invalid slots are excluded from the softmax.

| Config key | Fusion and temporal model | CLIP |
| --- | --- | --- |
| mlp | Flatten all 20 projected ticks and apply a dense layer | No |
| gru | Final state of one recurrent layer | No |
| transformer | One temporal encoder with learned positions | No |
| temporal_channel | Mix temporal and feature-channel Transformer summaries with two learned softmax weights | No |
| clip_transformer | Add a frozen scene embedding projected at each tick | Yes |
| clip_modality | Weight gaze, VIO, each wrist, object set and appearance per tick, masking unavailable groups | Yes |
| clip_cross | Sensor and candidate queries attend to valid CLIP observations within the history | Yes |

Use all training windows (48,049 in the two-sided run, 50,534 in the historical split), seeds 42/43/44, AdamW at 0.0003, weight decay 0.0001, gradient norm cap 1, batches of 32 and 20 epochs. Shuffle with a separate generator seeded identically per paired run. The Transformer uses four heads, a 96-unit feedforward layer and dropout 0.1. Compare families with shared modalities first. The CLIP contrast changes available information. Parameter counts are recorded per model.

The primary loss sums phase negative log-likelihood and the mean of each eligible cross-entropy, independently masked. Only a visible true Fetch target supplies object loss. Only a known true Handover side supplies hand loss. No ground-truth phase conditions the network. The optional training arm adds a separate linear readout of receiving-wrist xyz at +10 ticks. Apply Smooth L1 with beta 0.1 m and weights 0, 0.1 and 1 on the additive CLIP Transformer. Require Handover at both ticks and a valid later wrist. The readout is excluded from saved models and inference. This tests future translation supervision only. It differs from the original orientation and residual task.

**Endpoints.** Select the earliest maximum validation intention macro-F1. Report hand macro-F1 with both class counts, confusion matrices, object top-1 over all annotated Fetch windows, recall ceiling, conditional top-1, normalized uv error and joint phase-plus-argument accuracy. Compare uniform visible choice and nearest valid gaze on the same denominator. Report equal-participant and pooled estimates. Record latency percentiles and memory for deployment separately.

**Before confirmation.** The two-sided assignment was selected within the development cohort before full training using hand support and recording counts. Keep that assignment fixed across methods. Do not repair the historical test split by moving people. Prespecify first-decision and per-event accuracy alongside window metrics. For uncertainty, average paired seeds within participant and resample whole participants. Each split has only three validation wearers. Treat intervals as exploratory.

## Ground truth and user study priorities

1. Keep Fetch as instructed target selection. Audit whether the indicated and delivered instances agree before extending object supervision to Handover. Record ambiguous and absent targets separately. Check whether handedness is fixed per person or imposed by the procedure.
2. On the marker-free recordings, ask two independent reviewers to identify the intended instance from task evidence and eventual interaction, blind to model outputs. Record session key, interval, stable instance ID, class, visibility, box, evidence source and uncertainty. Adjudicate disagreements. Report label coverage, agreement, class support, occlusion and centre error. If task evidence is insufficient, collect instructed trials with post-trial confirmation.
3. Generate all detector boxes first with a fixed detector, threshold and class list. Align annotations by native timestamp. Associate visible annotated boxes to candidates one-to-one using an agreed overlap threshold. Treat unmatched known targets as misses. Never insert an oracle box, sort by target, infer identity from gaze alone or use future tracking to generate input positions. Test marker occlusion in RGB and randomized layouts to quantify shortcuts.
4. For a robot pilot, verify fixations, tag placement and current wrist transforms. Measure sensing, inference, communication and planning separately. Log false offers, wrong objects and hands, aborts, task completion and time to transfer. Require approved study procedures and a separate validated controller before the first physical trial.
5. For the later user study, counterbalance explicit request, gaze-based selection and the frozen learned system within participant. Hold task layout distributions, physical controller and confirmation policy constant. Record comfort and perceived control after each condition. Estimate sample size from pilot variability and a declared minimum meaningful change. Analyze paired differences with participants as the unit.

## Additional dataset checks and ablations

The 244 review rows contain 214 selected keys. Their manually supplied or automatically retained times are strictly ordered and agree with the local inventory. The review CSV matches the frozen digest. The local inventory is older than the training manifest. The 214 target counts in marker order 6 through 14 are 12, 35, 18, 20, 27, 33, 25, 14 and 30. The review decision field is blank in 75 selected rows. All 214 confidence fields say certain. Read the underlying instructions and recheck a stratified sample across every marker and side before claiming annotation accuracy.

The existing 50 marker-free sessions have tracking and hand labels for one wearer (30/10/10). They have zero target labels in either field. For the original recordings a marker identifies an instance in the scene. We have no verified marker-to-semantic-class dictionary. Keep object class, intended instance and observed centre in separate fields. A disappearing marker can mean occlusion or a detector failure. Visibility below means a marker was detected, not a human visibility judgment.

Archived coverage by split, in percent of all sampled ticks, and endpoint support by phase follow. These values come from the historical extraction, independent of the two-recording native test.

| Split | RGB | Gaze | Anchored VIO | Wrist L / R | Continue / Fetch / Handover windows |
| --- | ---: | ---: | ---: | ---: | --- |
| Train | 99.9 | 92.9 | 91.8 | 86.6 / 85.6 | 29,439 / 9,758 / 11,337 |
| Validation | 100 | 95.9 | 93.0 | 88.9 / 90.2 | 4,490 / 998 / 1,088 |
| Test | 100 | 94.8 | 97.5 | 95.7 / 89.3 | 5,155 / 1,150 / 1,015 |

Only 7 of 25 wearers have examples on both sides. A wearer-specific strategy could imitate successful hand recognition. The separate sensitivity split holds out three development wearers, requiring at least two with left labels and minimizing deviation from development side proportions by recording count. This gives train 58 left and 107 right, validation 9 left and 17 right, and the same 23 test recordings. Selection uses development labels only. Report support again after window filtering. Compare constant-right and majority-training-class baselines. Do not select the partition by model performance.

**Leakage checks.** Input generation on the native path starts at the first RGB exposure. The reviewed commands and target are read into labels after candidate and sensor extraction. The older pilot starts at the master clock and can have different context near START. Missing target candidates receive no gradient. All candidate centres have shared weights. No timestamp, marker identity, annotation or target-dependent crop enters the network. A recording-wide confidence flag filters supervision. The auxiliary +1 s target is used only in the training loss. Keep hash and split checks, review label perturbations and shuffled slot order, and inspect marker layout and visual shortcuts on the complete cohort. Unmeasured shortcuts in the raw scenes remain an open risk.

| Priority | Paired question | Control and comparison | Additional fits |
| --- | --- | --- | ---: |
| 1 | Does appearance help? Does fusion help? | Vanilla vs additive CLIP, then modality gating and cross-attention vs additive, temporal/channel vs vanilla | 0 beyond matrix |
| 1 | Does future translation supervision help? | Additive CLIP with no readout vs training-only +1 s readout at 0.1 and 1. Compare paired changes in both F1 scores. A head disconnected from the loss has no training signal. | 6 with shared zero |
| 2 | How much does gaze explain? | Nearest valid gaze, uniform choice, then drop gaze with all four channels and validity removed | 3 |
| 2 | Which measured signals matter? | Remove wrist position (both uv and xyz), orientation (both quaternions), or VIO input in turn. Keep tracking calibration fixed. | 9 |
| 2 | Do object positions improve context? | Remove pooled positions from the encoder and retain final candidate coordinates only for scoring. For a strict no-position model evaluate phase and hand alone. | 6 |
| 3 | Is joint learning beneficial? | Train phase, object and hand separately with identical per-task eligibility. Predeclare a task-specific validation criterion for each pair including its joint control. | 9 plus matched selections |
| 3 | Which instance scorer helps? | Compare the three [instance heads](#object-selection-comparison) on the additive CLIP Transformer. | 6 with shared reference |

**Approved validation follow-up.** With the original additive CLIP reference, run `pose_additional.json` (six fits), `instance_additional.json` (six) and `signal_ablation.json` (15). Use the same two-sided split, environment, training schedule, seeds, eligibility and checkpoint rule. Do not retrain the control. Compare paired changes against its saved validation runs. These are development analyses. The held-out comparison is restricted to the original seven architectures. Single-task training and complete removal of the final candidate coordinates remain outside this approved matrix.

The signal controls zero inputs inside the model at all 20 ticks. Remove gaze including both flags, the seven VIO coordinates and validity, both wrist positions (uv, uv validity and xyz), or both wrist orientations. Keep the 3D tracking flag for the remaining wrist representation and keep tracking confidence. Removing object context sets the pooled representation to zero but preserves current scoring coordinates. Derived coordinate frames and candidate lists remain fixed. These contrasts measure the incremental value of the supplied channels. They cannot establish sensor independence since calibration and image features can retain related information.

Add no tuning to the primary matrix. For a tuning study allocate equal validation-only trials and fix the search space before any test evaluation. For each predeclared hypothesis report effect sizes, apply Holm correction across its comparison family, and reserve confirmatory inference for independent users. With three wearers the smallest two-sided exact sign-flip p-value is 0.25.

### Object selection comparison

The [instance recipe](configs/instance_ablation.json) isolates the scoring head. Each condition starts with the same encoder weights for a given seed. All three use a masked softmax over current centres, share parameters across slots and return the selected centre. A missing target remains a miss in all-target evaluation even if another instance is present. With no visible candidates the output is empty. The phase determines whether an object is relevant.

| Head | How it ranks visible instances | Main limitation | Total parameters |
| --- | --- | --- | ---: |
| `clip_transformer` | One history query scores each current centre by scaled dot-product attention | Gaze alignment must be learned implicitly | 51,606 |
| `clip_relative` | Add a shared MLP score using the signed centre offset from current gaze and squared distance. Disable the term when gaze is missing. | Looking at a distractor may bias selection | 51,846 |
| `clip_instance` | Each current centre queries all 20 encoded history ticks with four-head cross-attention before scoring | Extra capacity and compute, no explicit identity tracking | 61,014 |

The main benchmark’s `clip_cross` fuses scene features with sensor history. Here the query is a candidate centre. Compare with nearest gaze and uniform choice, report all-target and visible-only top-1, and isolate multi-candidate cases. Review failures with missing gaze and repeated classes when independent labels exist. The two extra heads cost another six fits if the reference is reused. The standalone recipe repeats the reference, so budget nine fits. None can recover the location of an absent target from the candidate list.

## Related datasets and contribution

All rows concern real recordings. Units differ across studies. “Unverified” means we have no reliable figure or annotation for that field in the cited material.

| Dataset | People, recordings and duration | View, modalities and gaze | Intention, objects and hands | Robot and access |
| --- | --- | --- | --- | --- |
| This study | 25, 214 recordings, about 2.05 h of sampled timelines at 10 Hz | Egocentric Aria RGB, gaze, VIO, wrist pose, marker centres | Three phases, reviewed target marker and receiving side | Robot-frame reference, deployment pending. Controlled access |
| [MoGaze paper](https://arxiv.org/pdf/2011.11552) and [data](https://humans-to-robots-motion.github.io/mogaze/) | 7, 1,627 pick/place actions, 180 min | External motion capture plus wearable gaze for six wearers | Action segments, object motion and full-body movement, goal inference | Human manipulation, downloadable |
| [EGTEA Gaze+](https://cbs.ic.gatech.edu/fpv/) | 32, 86 sessions, 28 h | Egocentric cooking video, sound and gaze | Action segments, manipulated objects and sampled hand masks | Human cooking, project downloads |
| [HoloAssist](https://arxiv.org/pdf/2309.17024) | 222, 2,221 sessions, 166 h | Egocentric RGB-D, head pose, gaze, audio, IMU, 3D hands | Actions and verbal guidance, intervention and hand forecasting | Human instructor and performer, project release |
| [FACT HRC](https://arxiv.org/abs/2301.02938) and [data record](https://researchdata.edu.au/fact-hrc-fact-creative-tasks/2286639/) | 20, session count and duration unverified | External camera feeds and robot state, direct gaze unverified | Craft handovers and social cues, upper-body keypoints, intended-instance label unverified | Teleoperated robot, processed data and supporting materials |
| [Bimanual handovers](https://doi.org/10.1016/j.dib.2023.109277) | 12 pairs, 360 recordings, duration unverified | External RGB-D and optical motion capture, gaze unreported | Three transfer phases, object pose, upper-body motion, uni/bimanual trials | Human to human, [Zenodo](https://doi.org/10.5281/zenodo.7767535) |

[Ego4D](https://openaccess.thecvf.com/content/CVPR2022/papers/Grauman_Ego4D_Around_the_World_in_3000_Hours_of_Egocentric_Video_CVPR_2022_paper.pdf) already studies egocentric hand and interaction forecasting. MoGaze motivates the gaze baseline and HoloAssist covers interactive intervention. Neither attention layers nor a seven-model ranking alone establish novelty. The defensible question is whether temporal multimodal context adds information beyond gaze for **joint phase and applicable argument prediction** when target coverage varies. A small, restricted dataset needs reproducible evaluation, independent annotation checks and clear limitations. A deployment contribution needs measured timing and human outcomes.

## Proposed robot study

Primary hypothesis: the frozen learned policy increases the proportion of correct, intervention-free transfers over nearest gaze. A correct transfer uses the instructed instance and side within a preregistered timeout, without correction or abort. Compare explicit request as a reference. Secondary hypotheses concern shorter completion time and reduced workload without lower reported trust.

After ethics review, informed consent and independent robot safety approval, run a small feasibility pilot with new users. Pretest calibration and stopping procedures. Use randomized within-person blocks in the six possible orders, the same controller, confirmation rules, object positions and balanced receiving sides. Include familiarization, breaks, ambiguous layouts and a debrief. Confirm each target independently from the instruction. A proposed 12 scored trials per condition gives 36 per person. Stop for withdrawal, tracking loss or any unsafe condition. Log reasons and keep unsuccessful trials in the primary denominator.

Illustrative planning with a 10 percentage point minimum meaningful paired improvement, SD 0.20 of participant differences, two-sided alpha .05 and 80% power gives about 32 completers by normal approximation. Round to 36 for six balanced orders and budget 42 recruits allowing attrition. Recalculate from pilot variability with a repeated-trial simulation before recruitment. The historical 25 wearers do not establish this power.

Report participant-paired differences with intervals, then model success using a logistic mixed model with condition, order and side, participant and object effects. Analyze time to completion including timeouts as censored trials. Record object and hand accuracy separately, intervention rate, false offers, aborts, sensing-to-display latency and response time. Collect NASA-TLX workload, a prespecified trust scale and satisfaction after each block. Treat secondary contrasts as exploratory with multiplicity correction. Separate consent records and study IDs, minimize retained video and audio, set access and deletion rules with the institution before recording.

## Schedule and resources

The [IEEE RAS calendar](https://www.ieee-ras.org/event/2027-ieee-rsj-international-conference-on-intelligent-robots-and-systems-iros-70525/) lists IROS paper submission on **1 March 2027**. The [RO-MAN call](https://ro-man2027.ca/call-for-papers/) requires a full paper on **5 March 2027 at 23:59:59 EST**. Only timely submissions may be revised until **19 March**. This supersedes the earlier 7 March planning note. Our original 31 March target is too late. Choose one venue and check anonymization and submission policies before uploading.

- December — freeze the phase definitions, verified inputs and split for the first full run.
- January — review the paired validation results, missed targets, split support and uncertainty with the supervisor.
- Early February — review the paper tables and assess whether the robot part has sufficient evidence.
- By 22 February — freeze a manuscript, check submission rules and review the release with the supervisor. Plan a separate study if robot evidence is incomplete.

Reuse frozen CLIP features. Historical accounting records about 23 min for extraction and 69 s for nine two-epoch baseline pilots on two CPU cores. The matrix has 21 runs with about 21.2 million training-window presentations. The auxiliary study adds nine runs with about 9.1 million presentations, including three repeated zero-weight references. A linear extrapolation using total training and validation examples suggests roughly 4 hours wall time on two cores. Scaling by training examples alone gives about 16 hours. These are planning scenarios, sensitive to the higher channel-attention cost and the different training-to-validation ratio. Profile one approved pilot before scheduling the matrix. Reserve at least 8 GB RAM for data processing, separate space for the 68 GB raw recording set plus masters and caches, and one optional GPU for online vision. Exact costs require measurement.

## Verification on the compact release

The synthetic checks exercise all seven models and all three auxiliary weights. They also cover missing observations, endpoint alignment, participant overlap, label perturbation, candidate permutations, checkpoint replay and stream timing. The archived full pilot agrees with the original implementation to within 0.000001 on 24 synthetic windows. A short training-recording VRS replay yielded 14 decisions with detector boxes and measured hand joints after anchoring. These are integration checks only.

A fresh review join confirms the label counts above. The only locally present original master report predates the required schema and disagrees with the current review. Use the verified cluster snapshot. Detector accuracy, live hardware timing and physical trials remain outstanding.

### Checks after implementation

Native extraction from one training and one validation VRS produced byte-identical manifests, NPZ files and coverage on two passes. All seven architectures and three auxiliary settings (including the repeated control) ran with a shared 32-window training sample and one update each. Independent validation reproduced their recorded metrics. These checks cover execution and data flow. They cannot establish accuracy, sensor quality across all wearers, or generalization. The training sample has examples for each supervised head. In a separate one-update check on the same native sample, all three object selection heads reproduced all 25 validation fields after reloading their checkpoints.

A separate replay exercised YOLO, gaze, measured wrists and both quality states. Receiver construction with SDK 2.5.1 succeeded without starting a stream. The local dashboard started. Visual inspection, live hardware timing and robot testing are pending. The older local manifest fails the new preflight as intended.

**TCML checks after VPN access was restored.** The 214 master CSVs, reports, CLIP caches, marker exports, review and training manifests passed source verification. The original pilot manifest and all 214 archives passed integrity and coverage checks. The archived joint pilot matched all 14 shared validation metrics. The repository now includes all 15 available weights including the six primary historical models.

The seven new variants each ran one update with the same 32 training windows on a GTX 1080 Ti and scored 6,576 validation windows. The separate sensitivity check ran on CPU and included 9,061 validation windows with 471 left and 898 right Handover examples. Independently reloaded checkpoints reproduced the training-time validation metrics on each split. The Slurm template also launched one smoke task. No full training was performed.

All 27 tests passed on TCML with the reconstructed inputs. For all 191 development recordings, we checked the midpoint history after changing labels and future features, then reversed the candidate order for all seven architectures and both extra instance heads. The phase and hand scores remained stable and object scores followed the permutation. A separate one-step CPU check of the three heads reproduced all 25 reported fields on 6,576 validation windows after reloading. These tests cover the specified leakage paths. Scene cues and annotation quality still need independent review.

The GPU check used PyTorch 2.4.1+cu124 with the study container. Warm batch-one median forward times ranged from about 2.0 to 4.6 ms over the seven variants. Peak allocated training memory was below 90 MB in this brief check. These figures exclude the image encoders, CUDA context and display. They cannot establish sustained throughput or a full-epoch budget.

**Historical replay.** For all six selected models, the archived model and training settings matched the resolved recipes. On the original validation split all six CPU receiving-side reports and five of six intention reports matched the archived CUDA metrics exactly. For fixed +1 s seed 43 one Fetch/Continue decision changed among 1,978 windows. The GPU replay matched all stored metrics for that seed. CPU differences in mean end-to-end pose error across the six checkpoints were under 0.0004 cm and 0.002 degrees. These checks cover saved weights and validation, with no new fit or test-set ranking.

**Historical input reconstruction.** Using Aria Tools 2.1.2 on TCML with eight CPU workers, all 214 NPZ files and the manifest were byte-identical to the pilot archive. Coverage also matched. This reconstruction used the frozen masters, marker streams and CLIP caches. It proves input identity for this path only. Retraining has not been tested for bitwise identity.

**Projection sensitivity.** Comparing complete feature rebuilds to the archived inputs exposed a version dependency. With Aria Tools 2.3.0 only the gaze coordinates changed. Maximum absolute differences were 0.00093 in normalized u and 0.00180 in v across 73,650 ticks. Marker candidates, coverage, label arrays and CLIP embeddings matched. For comparisons to the historical pilot, require Aria Tools 2.1.2 and check the full manifest. The direct VRS workflow with 2.3.0 defines a separate pipeline. Never combine both in one matrix.
