# Research plan for egocentric intention recognition in HRC

**Decision for the paper.** Establish the dataset and a causal, subject-disjoint benchmark first. The strongest immediate test is whether temporal context improves target selection beyond looking at the candidate nearest to the gaze point. Treat robot execution and a controlled user study as a second stage.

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
| Release | The existing checkout mixes data, notebooks, results, recordings, user-specific paths and experiment history. Local masters and caches are incomplete. | Start with empty Git history. Ship code, configs, tests and instructions only. Keep archives and model weights in controlled storage. |

## Dataset evidence and limitations

Joined the 214 frozen sequence keys in sampling_by_sequence.csv to 244 unique manual review rows. All 214 carry a target in 6–14 and confidence “certain”. This describes the annotation field, not independent agreement. The window counts below come from the archived December extraction (coverage.json). The local copy lacks the full VRS, masters and embedding caches, so these counts need verification against the controlled inputs before publication.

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
5. Freeze manifests, code revision, hyperparameters and training budget with the supervisor before full runs. Publish per-seed metrics, support and failure cases. Keep participant metadata, credentials, videos and checkpoints outside Git.

## Related datasets

| Study | Scale and task | Comparison to our question |
| --- | --- | --- |
| [MoGaze](https://humans-to-robots-motion.github.io/mogaze/) | 1,627 pick/place actions with gaze, body and object motion | Motivates a nearest-gaze baseline and evaluation by target visibility. |
| [HoloAssist](https://arxiv.org/abs/2309.17024) | 166 hours of egocentric human collaboration, 350 instructor–performer pairs | Compares intervention prediction and hand forecasting with our phase and receiving-side labels. |
| [FACT HRC](https://arxiv.org/abs/2301.02938) | 20 people in a Wizard-of-Oz study of robot-assisted craft tasks | Relevant to real handover timing and social cues. Our first stage measures perception on recorded tasks. |
| [Bimanual handovers](https://doi.org/10.1016/j.dib.2023.109277) | 12 pairs, 240 bimanual and 120 unimanual trials with RGB-D and motion capture | Offers transfer-phase and object trajectory references. Our two-sided classifier assumes one receiving hand. |

The contribution to test is joint prediction from wearable observations with explicit visibility accounting. Different activities, viewpoints, scales and label meanings make direct cross-dataset score rankings inappropriate.

## Schedule and resources

The working year is 2027. The discussed targets are 1 March for IROS and 31 March for RO-MAN. [IEEE PaperCept](https://ras.papercept.net/conferences/scripts/start.pl) lists **7 March** for initial RO-MAN full manuscripts when checked on 14 December. Treat 1 March as an internal IROS target pending confirmation. Verify each call and choose one venue before submission.

- December — agree on Fetch semantics and annotation rules, verify restricted inputs, freeze the code and data interfaces.
- January — after approval, run the matched benchmark and pose ablation, review missed targets, audit split support and uncertainty.
- Early February — complete grouped validation and paper tables, assess whether the robot part has sufficient evidence.
- By 22 February — freeze a manuscript, check submission rules and review the release with the supervisor. Plan a separate study if robot evidence is incomplete.

Reuse frozen CLIP features. Historical accounting records about 23 min for extraction and 69 s for nine two-epoch baseline pilots on two CPU cores. Budget several CPU hours for full comparisons and validate throughput on a single short job first. Reserve at least 8 GB RAM for data processing, separate space for the 68 GB raw recording set plus masters and caches, and one optional GPU for online vision. Exact costs require measurement.
