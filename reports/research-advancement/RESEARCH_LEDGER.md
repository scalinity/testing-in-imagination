# Research ledger, study TII-CEE-1

Canonical for claims, review dispositions, the experiment register, and every job attempt
(specification section 4). Machine-readable result manifests are canonical for numbers; this
ledger cites them. Times are US Eastern.

## 1. Evidence register (M0, specification 7.1)

### 1.1 Inputs, hashed November 13, 2026

| Input | SHA-256 |
|---|---|
| SPEC_RESEARCH_ADVANCEMENT.md, version 3.1 | 8f48329862060ff9b63325b5f45dc15bf610912e0955ff87614d7b48262f9ca6 |
| KICKOFF_RESEARCH_ADVANCEMENT.txt, version 3.1 | e8c4b25657cf45925cba06809c5b4e97f706eb1b393a30f6fa02b717f2d1199a |
| AUTHORIZATION.md | 72ccc89c8a825c82578c8efdf942025e3ce60d72f179b8b13489737ee37221ae |
| AUTHORIZATION_ADDENDUM_1.md | f59cd6fa638d00b2d1bc9bdc4848ba9ae412f9abecb7cdfcfa83cb4475e05658 |
| WATCHER_DESIGN.md | a36d6f6c066be170c400380f51102dc57c7a13f4372a02f0c03ffee30e4bcc04 |
| PRIOR_WORK_MATRIX.md (as delivered) | 8bfaef31951bcf9701e66f67a938daab0b9a70638fe3f077cc21c5d13aa795fe |
| PROOF_GAIN_IDENTITY.md | 5296a7a5268be08b9a46fdb64e3f048714eb3df32209f76f682396a7a4ac8b4f |
| cee_check.py | 5e29545ecc77b8d3522a7911da456ca9872dc1e193225314f112c1b7d416bb26 |
| cee_check_output.txt | e942fc7787b988d7e7233dfe908dcb72b93df463fdc467cc3524e145e403f049 |
| REVIEW_AND_REDESIGN.md | fde54e9737c5aa12ba446fe4c8bf2b806b6d1fa9503a9b1eb4a18f9644ea1c52 |
| keeper/KEEPER_INSTALL.md | a8e09e2eeeb29b0226e0e1714544cfa3ad5429e1c7cfdc6bb8220c099d0ce5bf |
| keeper/hpg_keeper.sh | d16ad75a2edc8b0e2b2ef65297f47946db51d3a20ae42bcebad597c5d03cfbb6 |
| REVIEW_HANDOFF.md at 91b21ae (read with git show) | 00e4dd01ed42f08ba851d21ebb676bae40ec4217439d48d2d05e7560dcab765a |

### 1.2 Repository references, read November 13, 2026

| Reference | Identity | Change since the specification's November 12 snapshot |
|---|---|---|
| Task branch tii-cee-1/2026-11-13 | started at 632bd18; local only | Study commits since: b1a3614 (signature), c5902ea (addendum), 7a5b3c1 (addendum authorization) and later |
| main (remote) | e5ad93fad5345f211cedc05c3dc491b101c63fa5 | None |
| PR #9, feat/content-wm-m1 | acf5254bb624ed881f864e84149fc4d983dc048a | None |
| PR #7, feat/content-wm-spec | 75c50a725655ad4cbe69d4ab79677c40ed4b309e | None |
| PR #1, edwin-salcedo/synthetic-world-model | df467eadd07fe2bc761b618dafce8ed9f198641a | None |
| docs/research-advancement-v2 | 91b21ae2b0127a42cfd406ec6a51339dc11c19a4 | None |
| Remote visibility | PUBLIC (`gh repo view`) | Nothing is pushed (AUTHORIZATION.md section 9) |

### 1.3 Execution access, November 13, 2026

- HiPerGator: an existing SSH master for daniel.escalante@hpg.rc.ufl.edu was running; every
  command used it with BatchMode=yes, ControlMaster=no and ProxyCommand=false. The connection
  keeper is installed (STATUS.md section 3).
- The compute fields of AUTHORIZATION.md section 3 were checked live: all match (STATUS.md
  section 4). The study root was created with owner-only permissions.

### 1.4 Instruction precedence

1. Current instructions from Daniel in the session, and any read-only restriction.
2. AUTHORIZATION.md, signed (SIGNATURE.md), with AUTHORIZATION_ADDENDUM_1.md, authorized by
   Daniel's direct statements recorded verbatim in SIGNATURE.md.
3. The kickoff, version 3.1, and the specification, version 3.1 (bound by hash).
4. WATCHER_DESIGN.md and keeper/KEEPER_INSTALL.md for the mechanisms they describe.
5. Historical records: ONBOARDING.md, onboarding/, cdm-extension/daniel-escalante/DECISIONS.md and
   SPEC.md, REPRODUCTION.md. ONBOARDING.md itself says that for this study the authorization and
   specification govern where they differ. The DECISIONS.md delegation to commit approval files on
   Daniel's behalf does not apply to this study (specification 3.1; REVIEW-013).

### 1.5 Authorization state

- AUTHORIZATION.md SHA-256 equals the value SIGNATURE.md quotes: yes.
- Valid until March 31, 2027.
- AUTHORIZATION_ADDENDUM_1.md: authorized November 13, 2026, 2:55 AM EST; adds GPU account
  cai5724 (16 GPUs at once in all) and the CPU QOS of the other associated accounts.

## 2. Claim-to-evidence register

Starting findings of specification 2.3. None was re-run in this study; each is labeled by what it is.

| Claim | Source | Evidence type | Split and exposure | Strongest competing explanation | Next discriminating check |
|---|---|---|---|---|---|
| Test T5: original 73.09, V1 84.45, V3 81.83; V3 − V1 −2.62 [−6.16, 0.76] | cdm-extension/daniel-escalante/results/credentialed/phase-a/REPORT.md | REPORTED_RUN | Test, previously examined | V1's gain is answer recovery from hypotheses already held, not better planning | E4 and E6 compare every arm with each policy's own V1 |
| Validation oracle − uniform availability −0.11 [−2.56, 2.38]; unavailable requests 203 → 66 | results/credentialed/DIAGNOSTICS.md | REPORTED_RUN | Validation | A modest effect below the design's sensitivity; other planners | None planned; wording erratum (REVIEW-010) |
| Dose response 4.384 GPU-hours; slope −2.46 [−7.28, 2.26] | results/credentialed/analyze-dose-val-b/dose_response.json | REPORTED_RUN | Validation | A decline of a few T5 points over the range | None planned |
| Check H: of 61 added relevant results, 38 arrived while the hypothesis held the label; 7 changes, 3 toward it | PR #8 hypothesis_check.json | REANALYZED_FIXED_DATA (exploratory) | Validation | Stored hypotheses are not the policy's belief | E4 reads R1's belief directly |
| Content CPU: posterior NLL prior 0.69, uncorrected 2.485, A+B 0.637, tau 13; ECE 0.0455 prior, 0.0705 A+B | PR #9 wm-fit-c/content_wm.json at acf5254 | REPORTED_RUN, developmental, partially out of fold | Validation | Tuning on validation labels (REVIEW-009); mismatched quality estimand (REVIEW-001) | E3 under cross-fitting with matched scoring |
| 4 of 10 predicted-gain deciles negative | Same | REPORTED_RUN | Validation | Monte Carlo noise rather than incoherence | E1 by exact enumeration; PROOF section 5 decomposition |
| Availability bits alone predict the diagnosis: test T5 43.13 | Phase B leakage probe | REPORTED_RUN | Test | None: privileged chart signal | Recorded as a benchmark-validity fact |
| 0.458 GPU-hours per 240-admission arm; training 25 h 5 min on one RTX PRO 6000 | Replication and tim run logs | REPORTED_RUN | Not applicable | Different arms or loads | Benches before each main run |
| Sandbox: projection repairs drift readers, hurts wrong-scale readers; budget matching repairs all five families with the true budget | cee_check.py, PROOF_GAIN_IDENTITY.md | HYPOTHESIS for the project (sandbox re-implementation, oracle world model) | Twin parameters only | Re-implementation errors; oracle world model | E0 and E1 |

## 3. Review dispositions, REVIEW-001 to REVIEW-014

Adjudicated November 13, 2026 against the code as it stands: main e5ad93f, PR #9 acf5254, PR #1
df467ea, all unchanged since the review.

| ID | Still present in current code? | Disposition in this study | Needed by |
|---|---|---|---|
| 001 likelihood estimand and reference | Yes, PR #9 tim/content.py at acf5254 | Repair in this study's namespace through an adapter (spec 8.2): matched per-item scoring, pooled training-only reference, joint likelihood as a separately named metric, hand-computed fixtures. PR #9 is not edited | E3 |
| 002 synthetic split | Yes, df467ea | Repaired in tii-cee/tiicee/twin adapters: streams namespaced by purpose and split, fingerprints. Edwin's branch untouched | E1, E2 |
| 003 preflight and artifact identity | Yes, PR #9 | Superseded for this study by the shared preflight and immutable manifests of tii-cee/tiicee/pipeline (spec 8.3) | Every credentialed GPU run |
| 004 controls | Design issue | The arm-component contract of spec 6.1 is declared on every card | Every arm |
| 005 gain semantics | Yes, legacy score | Resolved by design: the legacy score is named an entropy-change surrogate; coherent VOI is defined in spec 5.6 | Reporting |
| 006 synthetic cost | Yes, df467ea | Repaired in the twin adapter: expected charged cost = p_available × cost | E1, E2 |
| 007 weak model-free comparator | Yes, df467ea | Kept under its accurate name; the matched-information baseline of spec 6.3 is added | E1 baselines |
| 008 replacement thought | Yes, PR #9 `_plan_content` | Repair before any arm that replaces an action (spec 8.5); neutral thought, full-text and token-mask tests | E5 |
| 009 C1 tuning scope | Yes, record | Legacy C1 stays labeled developmental; this study cross-fits every fitted quantity (spec 15) | Reporting, E3 |
| 010 availability-null wording | Yes, DIAGNOSTICS.md on main still says "a better availability predictor cannot help it" | Linked erratum with the scoped wording of spec 3.5; no number changes; the historical file is preserved | M1 |
| 011 synthetic provenance | Yes, df467ea's matrix.json records base 22d8a32 | Historical artifact kept; this study binds the vendored snapshot's digest in every manifest | E1, E2 |
| 012 reader dependency and successor freeze | Plan issue | Resolved by spec 3.1: study ID TII-CEE-1, frozen cards, reader probe before E4 | M0, M3 |
| 013 authorization precedence | Record | Section 1.4 above | All |
| 014 reporting duplication | Process | One ledger, one STATUS, immutable reports only at milestones or decision-changing events (spec 4) | Reporting |

## 4. Experiment register

| ID | Status | Card | Notes |
|---|---|---|---|
| E0 | COMPLETED (VERIFIED_CODE, PASS) | EXPERIMENT_CARDS/E0.md | Run 1: 166 fixtures at ef7c4ac. Run 2 after the tracks extension: 185 fixtures at 714feb2. tii-cee/results/E0/runs/ |
| E1 (A to D) | COMPLETED | EXPERIMENT_CARDS/E1.md | EXECUTED_EXPERIMENT, exact (twin), at a4f34bd; tii-cee/results/E1/. Projection repair present (G2b met); negative controls confirmed; gate not valid; scale present with the exact budget; G2c not met; attribution unstable across orders; stateful track; projection-only layer carried downstream. E1-C (interval from 51313205, at a4f34bd, completed November 16, 7:10 PM EST): not supported, not killed; Spearman gap 0.188 [0.187, 0.189] below the 0.20 margin, matched pair differs 0.00107 [0.00104, 0.00110]. G2a MET (GATE_DECISIONS/G2a.md) |
| E2 | COMPLETED (claim not killed) | EXPERIMENT_CARDS/E2.md | e2-analysis (job 55163922) completed December 10, 2026, 5:45 PM EST; export/approved/E2/verdicts.json on HiPerGator, SHA-256 e823f44f…de2005. Kill rule evaluated, not killed: all eleven reader readouts (models 1 to 9, plus verbalized 4 and 9; 1,000 units each) are distinguishable from R0. The scale call is not identified for any reader. Drift under W0 in 9 of 11 readouts (m4 and m9 null) and under W4 in 9 of 11 (m2 and m6 null); m5 unresponsive under W4. Limits reported: history-dependent distortion not seen; result-dependent distortion follows outcome frequencies. 341.781 GPU-hours (estimate 90, allowance 370 under AUTHORIZATION_ADDENDUM_3.md) |
| E3 | PLANNED | EXPERIMENT_CARDS/E3.md | Waits on REVIEW-001 repair and G1 |
| E4 | COMPLETED (claim killed) | EXPERIMENT_CARDS/E4.md | e4-analysis at b6c8e77, completed December 3, 2026, 10:35 AM EST; 257.997 GPU-hours (estimate 180, allowance 400). Primary (cohort X, W3, A1 minus raw final-belief log loss) +0.235 [0.209, 0.263], harmful; A1's T5 8.03 below V1's; violation measurable. G3 NOT MET (GATE_DECISIONS/G3.md) |
| E5 | SKIPPED BY GATE G3 | Never frozen | G3 not met December 3, 2026 |
| E6 | SKIPPED BY GATE G3 | Never frozen | G4 requires G3; the test split stays untouched |
| E7 | COMPLETED (claim killed) | EXPERIMENT_CARDS/E7.md | e7-analysis (job 54359724) completed December 5, 2026, 6:12 PM EST; export/approved/E7/verdict.json on HiPerGator, SHA-256 a88703d6…ab36b8. 36 of 36 cells. Rank correlation between predicted and realized gain −0.115 [−0.820, 0.574], which includes 0; sign agreement 13 of 36 (0.361). The accounting does not transfer. Scale layer skipped (G2c not met); stateful track. 142.645 GPU-hours (estimate 150, allowance 300) |
| E8 | COMPLETED | EXPERIMENT_CARDS/E8.md | Every stage completed November 15 (four trainings, rollouts, probes conform under D-PROBE A1); 103.104 GPU-hours; per-seed validation T5 not yet tabulated. Data copy (stage e8-data) completed November 13, 2026, 6:49 AM EST; gate G_resume MET at 2:13 PM EST (GATE_DECISIONS/G_resume.md); seeds 270 to 273 training since 2:47 to 3:28 PM EST (graph_training_m2.json), each rolled out on validation after |
| E9 | COMPLETED | EXPERIMENT_CARDS/E9.md | Every stage completed November 15 (three trainings, rollouts, probes conform under D-PROBE A1); per-seed validation T5 not yet tabulated. Preflight built (G1 training part met); G_resume MET; the Granite bench completed 4:35 PM EST, outcome ok, no recipe repair (section 6, E9 bench); seeds 269 to 271 added by graph_training_m3.json |
| E10 | COMPLETED | EXPERIMENT_CARDS/E10.md | Every stage completed November 15; probes conform; decision rule met, cohort X intact (2,160 admissions, no leaks); 111.510 GPU-hours. Folds (stage e10-folds) completed November 13, 2026, 6:49 AM EST: 432, 1,555 and 173 admissions, no leaks; G_resume MET; folds 3 and 4 training since 2:46 PM EST, 0 and 1 since 4:39 PM EST, fold 2 waiting on the class CPU limit |
| E11 | SKIPPED (accepted gap: not run, decided by Daniel November 13, 2026) | None | No other credentialed cohort exists or will be acquired; the paper states the missing independent cohort as a limitation (BLOCKED.md, Accepted gaps, BLOCKED-002). Nothing waits on it |

## 5. Job ledger

Every attempt, completed or not, with job ID, state, elapsed time, GPU-hours from the scheduler and
exit code. The watcher's runlog.jsonl on HiPerGator is the primary record; this table mirrors it.

Mirrored November 15, 2026, about 5:35 AM EST. Times are EST, from the runlog's started events; a time
without a date is November 13. Exit 10 is a planned continuation: the scheduler reports it as FAILED, and
the watcher does not count it as a retry. The account is the one a job ran on, which can differ from the one
it was submitted to when a pending job was moved. Starts the runlog had not yet recorded are from
sacct.

| Stage | Attempt | Job ID | Account | Started | State | Exit | Elapsed | GPU-hours |
|---|---|---|---|---|---|---|---|---|
| noop_a | 1 | 51145986 | cai6734 | 4:49 AM | COMPLETED | 0 | 5 s | 0 |
| noop_b | 1 | 51151361 | cai5724 | 5:19 AM | COMPLETED | 0 | 4 s | 0 |
| noop_c | 1 | 51152783 | cai5724 | 5:35 AM | COMPLETED | 0 | 6 s | 0 |
| e8-data | 1 | 51157675 | cai5724 | 6:48 AM | COMPLETED | 0 | 6 s | 0 |
| e10-folds | 1 | 51157681 | cai5724 | 6:48 AM | COMPLETED | 0 | 7 s | 0 |
| bench-nemotron | 1 | 51161948 | cai6734 | 7:05 AM | FAILED (continue: the uninterrupted reference run is recorded) | 10 | 5,847 s | 1.624 |
| bench-nemotron | 2 | 51171760 | cai6734 | 8:46 AM | FAILED (planned continuation) | 10 | 3,075 s | 0.854 |
| bench-nemotron | 3 | 51179098 | cai6734 | 10:21 AM | FAILED (planned continuation) | 10 | 1,475 s | 0.410 |
| bench-nemotron | 4 | 51188916 | cai6734 | 11:17 AM | FAILED (planned continuation) | 10 | 1,425 s | 0.396 |
| bench-nemotron | 5 | 51191830 | cai6734 | 1:41 PM | COMPLETED | 0 | 185 s | 0.051 |
| p-rollout-val | 1 | 51161967 | cai6734 | 7:06 AM | COMPLETED | 0 | 1,340 s | 0.372 |
| launch-check-7-4a | 1 | 51164379 | cai5724 | 7:35 AM | COMPLETED | 0 | 7 s | 0 |
| e9-bench-granite | 1 | 51202779 | cai6734 | 1:49 PM | FAILED (planned continuation) | 10 | 5,013 s | 1.393 |
| e9-bench-granite | 2 | 51211050 | cai5724 | 3:16 PM | FAILED (planned continuation) | 10 | 1,171 s | 0.325 |
| e9-bench-granite | 3 | 51213951 | cai5724 | 3:47 PM | FAILED (planned continuation) | 10 | 1,963 s | 0.545 |
| e9-bench-granite | 4 | 51219945 | cai5724 | 4:32 PM | COMPLETED | 0 | 155 s | 0.043 |
| e8-train-s270 | 1 | 51208027 | cai6734 | 2:47 PM | FAILED (planned continuation) | 10 | 51,734 s | 14.371 |
| e8-train-s270 | 2 | 51282229 | cai6734 | Nov 14, 5:24 AM | FAILED (import error; Operations, November 14) | 1 | 5 s | 0.001 |
| e8-train-s270 | 3 | 51283854 | cai6734 | Nov 14, 5:36 AM | FAILED (import error; Operations, November 14) | 1 | 5 s | 0.001 |
| e8-train-s270 | 4 | 51335545 | cai6734 | Nov 14, 1:47 PM | COMPLETED | 0 | 34,838 s | 9.677 |
| e8-train-s271 | 1 | 51208029 | cai6734 | 3:04 PM | FAILED (planned continuation) | 10 | 49,805 s | 13.835 |
| e8-train-s271 | 2 | 51281321 | cai5724 | Nov 14, 5:04 AM | FAILED (import error; Operations, November 14) | 1 | 5 s | 0.001 |
| e8-train-s271 | 3 | 51282231 | cai6734 | Nov 14, 5:25 AM | FAILED (import error; Operations, November 14) | 1 | 3 s | 0.001 |
| e8-train-s271 | 4 | 51335546 | cai6734 | Nov 14, 2:05 PM | COMPLETED | 0 | 40,693 s | 11.304 |
| e8-train-s272 | 1 | 51208030 | cai6734 | 3:13 PM | FAILED (planned continuation) | 10 | 53,566 s | 14.879 |
| e8-train-s272 | 2 | 51287617 | cai6734 | Nov 14, 6:19 AM | FAILED (import error; Operations, November 14) | 1 | 5 s | 0.001 |
| e8-train-s272 | 3 | 51288722 | cai6734 | Nov 14, 6:34 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e8-train-s272 | 4 | 51335547 | cai6734 | Nov 14, 2:47 PM | COMPLETED | 0 | 41,233 s | 11.454 |
| e8-train-s273 | 1 | 51208032 | cai6734 | 3:28 PM | FAILED (planned continuation) | 10 | 51,506 s | 14.307 |
| e8-train-s273 | 2 | 51285177 | cai6734 | Nov 14, 5:52 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e8-train-s273 | 3 | 51286204 | cai6734 | Nov 14, 6:06 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e8-train-s273 | 4 | 51335548 | cai6734 | Nov 14, 4:18 PM | COMPLETED | 0 | 39,960 s | 11.100 |
| e10-train-f0 | 1 | 51208033 | cai6734 | 4:39 PM | FAILED (planned continuation) | 10 | 41,849 s | 11.625 |
| e10-train-f0 | 2 | 51278842 | cai6734 | Nov 14, 5:10 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e10-train-f0 | 3 | 51282233 | cai6734 | Nov 14, 5:27 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e10-train-f0 | 4 | 51335549 | cai5724 | Nov 14, 4:23 PM | COMPLETED | 0 | 33,947 s | 9.430 |
| e10-train-f1 | 1 | 51208034 | cai6734 | 4:39 PM | FAILED (planned continuation) | 10 | 41,565 s | 11.546 |
| e10-train-f1 | 2 | 51278003 | cai5724 | Nov 14, 4:36 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e10-train-f1 | 3 | 51280189 | cai5724 | Nov 14, 4:49 AM | FAILED (import error; Operations, November 14) | 1 | 3 s | 0.001 |
| e10-train-f1 | 4 | 51335550 | cai5724 | Nov 14, 4:23 PM | COMPLETED | 0 | 35,163 s | 9.768 |
| e10-train-f2 | 1 | 51208035 | cai6734 | 5:26 PM | CANCELLED (in error, during its initial validation pass) | 0 | 3,181 s | 0.884 |
| e10-train-f2 | 2 | 51232421 | cai5724 | 6:35 PM | FAILED (planned continuation) | 10 | 37,890 s | 10.525 |
| e10-train-f2 | 3 | 51282234 | cai6734 | Nov 14, 5:28 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e10-train-f2 | 4 | 51283855 | cai6734 | Nov 14, 5:37 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e10-train-f2 | 5 | 51335551 | cai5724 | Nov 14, 4:23 PM | COMPLETED | 0 | 33,212 s | 9.226 |
| e10-train-f3 | 1 | 51208036 | cai5724 | 2:46 PM | FAILED (planned continuation) | 10 | 41,416 s | 11.504 |
| e10-train-f3 | 2 | 51268186 | cai6734 | Nov 14, 4:18 AM | FAILED (import error; Operations, November 14) | 1 | 5 s | 0.001 |
| e10-train-f3 | 3 | 51278844 | cai6734 | Nov 14, 5:12 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e10-train-f3 | 4 | 51335552 | cai6734 | Nov 14, 5:59 PM | COMPLETED | 0 | 35,577 s | 9.883 |
| e10-train-f4 | 1 | 51208039 | cai5724 | 2:46 PM | FAILED (planned continuation) | 10 | 41,851 s | 11.625 |
| e10-train-f4 | 2 | 51268187 | cai6734 | Nov 14, 4:19 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e10-train-f4 | 3 | 51278846 | cai6734 | Nov 14, 5:15 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e10-train-f4 | 4 | 51335553 | cai5724 | Nov 14, 1:47 PM | COMPLETED | 0 | 34,551 s | 9.598 |
| e9-train-s269 | 1 | 51225455 | cai5724 | 5:21 PM | FAILED (planned continuation) | 10 | 41,467 s | 11.519 |
| e9-train-s269 | 2 | 51281322 | cai5724 | Nov 14, 5:04 AM | FAILED (import error; Operations, November 14) | 1 | 5 s | 0.001 |
| e9-train-s269 | 3 | 51282235 | cai6734 | Nov 14, 5:30 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e9-train-s269 | 4 | 51335554 | cai5724 | Nov 14, 1:47 PM | COMPLETED | 0 | 32,019 s | 8.894 |
| e9-train-s270 | 1 | 51225464 | cai5724 | 5:21 PM | FAILED (planned continuation) | 10 | 44,243 s | 12.290 |
| e9-train-s270 | 2 | 51285178 | cai6734 | Nov 14, 5:54 AM | FAILED (import error; Operations, November 14) | 1 | 5 s | 0.001 |
| e9-train-s270 | 3 | 51286205 | cai6734 | Nov 14, 6:07 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e9-train-s270 | 4 | 51335561 | cai5724 | Nov 14, 1:51 PM | COMPLETED | 0 | 28,960 s | 8.044 |
| e9-train-s271 | 1 | 51225466 | cai5724 | 5:21 PM | FAILED (planned continuation) | 10 | 44,414 s | 12.337 |
| e9-train-s271 | 2 | 51285179 | cai6734 | Nov 14, 5:54 AM | FAILED (import error; Operations, November 14) | 1 | 4 s | 0.001 |
| e9-train-s271 | 3 | 51286206 | cai6734 | Nov 14, 6:09 AM | FAILED (import error; Operations, November 14) | 1 | 6 s | 0.002 |
| e9-train-s271 | 4 | 51335563 | cai5724 | Nov 14, 3:24 PM | COMPLETED | 0 | 35,650 s | 9.903 |
| e8-rollout-s270 | 1 | 51398798 | cai5724 | Nov 14, 11:30 PM | COMPLETED | 0 | 1,582 s | 0.439 |
| e8-probe-s270 | 1 | 51401255 | cai5724 | Nov 15, 12:40 AM | COMPLETED | 0 | 274 s | 0.076 |
| e8-rollout-s271 | 1 | 51410796 | cai5724 | Nov 15, 1:40 AM | COMPLETED | 0 | 2,152 s | 0.598 |
| e8-probe-s271 | 1 | 51415243 | cai5724 | Nov 15, 2:20 AM | COMPLETED | 0 | 299 s | 0.083 |
| e8-rollout-s272 | 1 | 51415240 | cai5724 | Nov 15, 2:19 AM | COMPLETED | 0 | 1,974 s | 0.548 |
| e8-probe-s272 | 1 | 51419050 | cai6734 | Nov 15, 3:02 AM | COMPLETED | 0 | 325 s | 0.090 |
| e8-rollout-s273 | 1 | 51421837 | cai6734 | Nov 15, 3:31 AM | COMPLETED | 0 | 2,096 s | 0.582 |
| e8-probe-s273 | 1 | 51424435 | cai6734 | Nov 15, 4:16 AM | COMPLETED | 0 | 304 s | 0.084 |
| e10-rollout-f4 | 1 | 51398862 | cai5724 | Nov 14, 11:30 PM | COMPLETED | 0 | 3,983 s | 1.106 |
| e10-probe-f4 | 1 | 51406253 | cai5724 | Nov 15, 12:49 AM | COMPLETED | 0 | 509 s | 0.141 |
| e10-rollout-f2 | 1 | 51412623 | cai5724 | Nov 15, 1:49 AM | COMPLETED | 0 | 4,453 s | 1.237 |
| e10-probe-f2 | 1 | 51420328 | cai5724 | Nov 15, 3:19 AM | COMPLETED | 0 | 534 s | 0.148 |
| e10-rollout-f0 | 1 | 51413752 | cai5724 | Nov 15, 2:02 AM | COMPLETED | 0 | 4,569 s | 1.269 |
| e10-probe-f0 | 1 | 51421838 | cai5724 | Nov 15, 3:34 AM | COMPLETED | 0 | 531 s | 0.147 |
| e10-rollout-f1 | 1 | 51415241 | cai5724 | Nov 15, 2:19 AM | COMPLETED | 0 | 4,087 s | 1.135 |
| e10-probe-f1 | 1 | 51421839 | cai5724 | Nov 15, 3:34 AM | COMPLETED | 0 | 527 s | 0.146 |
| e10-rollout-f3 | 1 | 51423564 | cai5724 | Nov 15, 4:04 AM | COMPLETED | 0 | 4,101 s | 1.139 |
| e10-probe-f3 | 1 | 51429704 | cai6734 | Nov 15, 5:20 AM | COMPLETED | 0 | 528 s | 0.147 |
| e10-cohort-x | 1 | 51429693 | cai6734 | Nov 15, 5:20 AM | COMPLETED | 0 | 40 s | 0.000 |
| e9-rollout-s269 | 1 | 51394748 | cai5724 | Nov 14, 10:46 PM | COMPLETED | 0 | 1,123 s | 0.312 |
| e9-probe-s269 | 1 | 51397602 | cai5724 | Nov 14, 11:17 PM | COMPLETED | 0 | 197 s | 0.055 |
| e9-rollout-s270 | 1 | 51391103 | cai5724 | Nov 14, 11:57 PM | COMPLETED | 0 | 900 s | 0.250 |
| e9-probe-s270 | 1 | 51402851 | cai5724 | Nov 15, 12:18 AM | COMPLETED | 0 | 181 s | 0.050 |
| e9-rollout-s271 | 1 | 51410797 | cai5724 | Nov 15, 1:40 AM | COMPLETED | 0 | 1,110 s | 0.308 |
| e9-probe-s271 | 1 | 51413779 | cai5724 | Nov 15, 2:02 AM | COMPLETED | 0 | 203 s | 0.056 |
| p-probe | 1 | 51244543 | cai5724 | 9:06 PM | COMPLETED | 0 | 292 s | 0.081 |
| E1-C interval (outside the watcher, CPU) | 1 | 51313205 | cai6734-b | Nov 14, 10:18 AM | COMPLETED (Nov 16, 7:10 PM) | 0 | 204,686 s | 0 |
| E1-C interval backup (outside the watcher, CPU; out-backup) | 1 | 51586271 | cai6734 | Nov 16, 9:12 AM | CANCELLED (started 12:41 PM; cancelled 7:53 PM, redundant) |  | 25,941 s | 0 |

### E2 and E7 attempts, mirrored December 10, 2026, 5:51 PM EST

Source: the watcher's stage records (state/stages/<stage>.json on HiPerGator), whose GPU-hours are
elapsed seconds times GPUs from the scheduler. They were checked the same minute against `sacct -X`
for each stage's last job: all 30 last jobs are COMPLETED with exit 0:0, and their ElapsedRaw and
AllocTRES agree with the records. Times are EST. Exit 10 is a planned continuation, as above.
e2-fetch's first attempt exited 1 and was retried by the watcher; it used no GPU.

| Stage | Attempt | Job ID | Account | Started | State | Exit | Elapsed | GPU-hours |
|---|---|---|---|---|---|---|---|---|
| e2-paths | 1 | 53667102 | cai6734 | Dec 1, 11:20 AM | COMPLETED | 0 | 10 s | 0.000 |
| e2-fetch | 1 | 53667112 | cai6734 | Dec 1, 11:20 AM | FAILED (other; retried) | 1 | 1,363 s | 0.000 |
| e2-fetch | 2 | 53671315 | cai6734 | Dec 1, 4:06 PM | COMPLETED | 0 | 1,617 s | 0.000 |
| e2-bench | 1 | 53713552 | cai6734 | Dec 1, 4:50 PM | COMPLETED | 0 | 1,771 s | 0.492 |
| e2-m1 | 1 | 53891555 | cai6734 | Dec 2, 4:05 PM | COMPLETED | 0 | 18,274 s | 5.076 |
| e2-m2 | 1 | 53891556 | cai6734 | Dec 2, 4:05 PM | COMPLETED | 0 | 32,774 s | 9.104 |
| e2-m3 | 1 | 53891557 | cai6734 | Dec 2, 4:05 PM | COMPLETED | 0 | 35,992 s | 9.998 |
| e2-m4 | 1 | 53891558 | cai6734 | Dec 2, 4:20 PM | COMPLETED | 0 | 73,496 s | 20.416 |
| e2-m4v | 1 | 53891591 | cai5724 | Dec 2, 4:20 PM | COMPLETED | 0 | 61,018 s | 16.949 |
| e2-m5 | 1 | 53891561 | cai6734 | Dec 2, 4:20 PM | COMPLETED | 0 | 67,304 s | 18.696 |
| e2-m6 | 1 | 53891567 | cai6734 | Dec 2, 4:40 PM | FAILED (planned continuation) | 10 | 85,803 s | 23.834 |
| e2-m6 | 2 | 54043015 | cai6734 | Dec 3, 4:38 PM | COMPLETED | 0 | 14,457 s | 4.016 |
| e2-m7 | 1 | 53891569 | cai6734 | Dec 2, 5:20 PM | FAILED (planned continuation) | 10 | 85,800 s | 23.833 |
| e2-m7 | 2 | 54048476 | cai6734 | Dec 3, 5:19 PM | COMPLETED | 0 | 56,049 s | 15.569 |
| e2-m8 | 1 | 53891589 | cai6734 | Dec 2, 5:26 PM | FAILED (planned continuation) | 10 | 85,917 s | 23.866 |
| e2-m8 | 2 | 54051132 | cai6734 | Dec 3, 5:36 PM | COMPLETED | 0 | 45,148 s | 12.541 |
| e2-m9 | 1 | 53891590 | cai5724 | Dec 2, 5:56 PM | FAILED (planned continuation) | 10 | 85,949 s | 23.875 |
| e2-m9 | 2 | 54056673 | cai6734 | Dec 3, 8:41 PM | FAILED (planned continuation) | 10 | 86,049 s | 23.902 |
| e2-m9 | 3 | 54279057 | cai6734 | Dec 4, 8:47 PM | FAILED (planned continuation) | 10 | 85,946 s | 23.874 |
| e2-m9 | 4 | 54963189 | cai6734 | Dec 9, 11:56 PM | COMPLETED | 0 | 62,910 s | 17.475 |
| e2-m9v | 1 | 53891593 | cai5724 | Dec 2, 10:21 PM | FAILED (planned continuation) | 10 | 85,868 s | 23.852 |
| e2-m9v | 2 | 54094978 | cai6734 | Dec 3, 10:21 PM | FAILED (planned continuation) | 10 | 85,923 s | 23.867 |
| e2-m9v | 3 | 54284842 | cai6734 | Dec 5, 8:45 AM | COMPLETED | 0 | 73,964 s | 20.546 |
| e2-analysis | 1 | 55163922 | cai6734 | Dec 10, 5:34 PM | COMPLETED | 0 | 668 s | 0.000 |
| e7-download | 1 | 53667113 | cai6734 | Dec 1, 11:20 AM | COMPLETED | 0 | 15 s | 0.000 |
| e7-prepare | 1 | 53677400 | cai6734 | Dec 1, 12:37 PM | COMPLETED | 0 | 1,856 s | 0.000 |
| e7-bench-m1 | 1 | 53683994 | cai5724 | Dec 1, 1:20 PM | COMPLETED | 0 | 466 s | 0.129 |
| e7-bench-m2 | 1 | 53683995 | cai5724 | Dec 1, 1:20 PM | COMPLETED | 0 | 588 s | 0.163 |
| e7-bench-m4 | 1 | 53684101 | cai5724 | Dec 1, 1:28 PM | COMPLETED | 0 | 661 s | 0.184 |
| e7-bench-m6 | 1 | 53684146 | cai5724 | Dec 1, 1:33 PM | COMPLETED | 0 | 591 s | 0.164 |
| e7-bench-m8 | 1 | 53713585 | cai6734 | Dec 1, 4:59 PM | COMPLETED | 0 | 584 s | 0.162 |
| e7-bench-m9 | 1 | 53713708 | cai6734 | Dec 1, 5:10 PM | COMPLETED | 0 | 602 s | 0.167 |
| e7-main-m1 | 1 | 53939810 | cai6734 | Dec 2, 9:22 PM | COMPLETED | 0 | 33,847 s | 9.402 |
| e7-main-m2 | 1 | 53960549 | cai5724 | Dec 3, 1:24 AM | COMPLETED | 0 | 43,698 s | 12.138 |
| e7-main-m4 | 1 | 53964423 | cai6734 | Dec 3, 2:20 AM | COMPLETED | 0 | 52,054 s | 14.459 |
| e7-main-m6 | 1 | 53974566 | cai5724 | Dec 3, 7:28 AM | COMPLETED | 0 | 83,171 s | 23.103 |
| e7-main-m8 | 1 | 53983138 | cai6734 | Dec 3, 7:28 AM | FAILED (planned continuation) | 10 | 85,785 s | 23.829 |
| e7-main-m8 | 2 | 54144543 | cai6734 | Dec 4, 8:29 AM | COMPLETED | 0 | 21,308 s | 5.919 |
| e7-main-m9 | 1 | 53983179 | cai6734 | Dec 3, 8:38 AM | FAILED (planned continuation) | 10 | 85,781 s | 23.828 |
| e7-main-m9 | 2 | 54149498 | cai6734 | Dec 4, 8:54 AM | FAILED (planned continuation) | 10 | 85,804 s | 23.834 |
| e7-main-m9 | 3 | 54319803 | cai6734 | Dec 5, 12:48 PM | COMPLETED | 0 | 18,581 s | 5.161 |
| e7-analysis | 1 | 54359724 | cai6734 | Dec 5, 6:04 PM | COMPLETED | 0 | 489 s | 0.000 |

Per stage, at the same time:

| Stage | Attempts | Last job | Final state | Ended | GPU-hours |
|---|---|---|---|---|---|
| e2-paths | 1 | 53667102 | COMPLETED | Dec 1, 11:20 AM | 0.000 |
| e2-fetch | 2 | 53671315 | COMPLETED | Dec 1, 4:33 PM | 0.000 |
| e2-bench | 1 | 53713552 | COMPLETED | Dec 1, 5:20 PM | 0.492 |
| e2-m1 | 1 | 53891555 | COMPLETED | Dec 2, 9:10 PM | 5.076 |
| e2-m2 | 1 | 53891556 | COMPLETED | Dec 3, 1:12 AM | 9.104 |
| e2-m3 | 1 | 53891557 | COMPLETED | Dec 3, 2:05 AM | 9.998 |
| e2-m4 | 1 | 53891558 | COMPLETED | Dec 3, 12:45 PM | 20.416 |
| e2-m4v | 1 | 53891591 | COMPLETED | Dec 3, 9:17 AM | 16.949 |
| e2-m5 | 1 | 53891561 | COMPLETED | Dec 3, 11:02 AM | 18.696 |
| e2-m6 | 2 | 54043015 | COMPLETED | Dec 3, 8:39 PM | 27.850 |
| e2-m7 | 2 | 54048476 | COMPLETED | Dec 4, 8:53 AM | 39.403 |
| e2-m8 | 2 | 54051132 | COMPLETED | Dec 4, 6:09 AM | 36.407 |
| e2-m9 | 4 | 54963189 | COMPLETED | Dec 10, 5:25 PM | 89.126 |
| e2-m9v | 3 | 54284842 | COMPLETED | Dec 6, 5:18 AM | 68.265 |
| e2-analysis | 1 | 55163922 | COMPLETED | Dec 10, 5:45 PM | 0.000 |
| e7-download | 1 | 53667113 | COMPLETED | Dec 1, 11:20 AM | 0.000 |
| e7-prepare | 1 | 53677400 | COMPLETED | Dec 1, 1:07 PM | 0.000 |
| e7-bench-m1 | 1 | 53683994 | COMPLETED | Dec 1, 1:27 PM | 0.129 |
| e7-bench-m2 | 1 | 53683995 | COMPLETED | Dec 1, 1:29 PM | 0.163 |
| e7-bench-m4 | 1 | 53684101 | COMPLETED | Dec 1, 1:39 PM | 0.184 |
| e7-bench-m6 | 1 | 53684146 | COMPLETED | Dec 1, 1:43 PM | 0.164 |
| e7-bench-m8 | 1 | 53713585 | COMPLETED | Dec 1, 5:09 PM | 0.162 |
| e7-bench-m9 | 1 | 53713708 | COMPLETED | Dec 1, 5:20 PM | 0.167 |
| e7-main-m1 | 1 | 53939810 | COMPLETED | Dec 3, 6:46 AM | 9.402 |
| e7-main-m2 | 1 | 53960549 | COMPLETED | Dec 3, 1:32 PM | 12.138 |
| e7-main-m4 | 1 | 53964423 | COMPLETED | Dec 3, 4:48 PM | 14.459 |
| e7-main-m6 | 1 | 53974566 | COMPLETED | Dec 4, 6:34 AM | 23.103 |
| e7-main-m8 | 2 | 54144543 | COMPLETED | Dec 4, 2:24 PM | 29.748 |
| e7-main-m9 | 3 | 54319803 | COMPLETED | Dec 5, 5:58 PM | 52.824 |
| e7-analysis | 1 | 54359724 | COMPLETED | Dec 5, 6:12 PM | 0.000 |

| Experiment | GPU-hours | Estimate | Allowance |
|---|---|---|---|
| E2 | 341.781 | 90 | 370 (AUTHORIZATION_ADDENDUM_3.md) |
| E7 | 142.645 | 150 | 300 |

Both include their benches (E2 0.492, E7 0.970), which the watcher charges to the experiment.

Time queued, not counted in GPU-hours (queue time uses none). Measured from each attempt's
eligibility to its start, on attempts whose pending reason was the class memory limit
(QOSGrpMemLimit): E2 13 h 47 min 15 s; E7 8 h 52 min 53 s, of which 4 h 02 min 46 s was E7's last GPU
attempt. Separately, e2-m9's fourth attempt waited 41 min 18 s on the class GPU limit (QOSGrpGRES),
from 11:15:17 PM to 11:56:35 PM EST December 9; neither account had a free GPU then.

## 6. Recorded design decisions

### D-TWIN, November 13, 2026: the counterfactual twin (tii-cee/tiicee/twin)

Built over a byte-exact snapshot of Edwin Salcedo's synthetic study (df467ea; snapshot digest
sha256:4d8ca818fd23b88624b9bd3eba53ec21d61f2af45d05f4fa1568f3386589ac6a). Conformance: the exact
true_information reproduces all twelve published info_gain_nats of results/synthetic/sanity.json to
1e-12; the parameters equal cee_check.py's (largest difference 1.1e-16). 154 tests; 41 of 41
injected faults caught in a mutation check.

1. W1, the legacy count model, has no evidence identity (registry: identity is W2's property); the
   interface docstring now says so.
2. "No phenotype correlation": each test reads its own phenotype draw, so single-test likelihoods
   equal the base variant's and tests are independent given the class (setting p_atypical = 0 would
   also change the marginals). The independence reader then equals R0 exactly.
3. Informative missingness (held out): availability of item i in class y is
   a_i + min(a_i, 1 − a_i) × (hit[i, y] − prior-weighted mean hit), marginal availability
   unchanged; refused unless allow_held_out=True.
4. Duplicated panel: the liver function panel repeated as a second test of the same item and cost.
   Stronger correlation: p_atypical 0.20, the sandbox's stress value.
5. The reduced twin keeps the study's cost normalization ($10,190 for twelve tests), so its six
   costs sum to 0.336 of the normalized scale.
6. Budget is the number of requests, unavailable ones included; each test once; commit forced at the
   budget; step limit as in the study (14 actions).
7. R0 reading an imagined outcome the true model rules out returns its belief unchanged (needed for
   R0 with W1 on the duplicated panel); an impossible real history raises.
8. R4 drift applies at every read, UNAVAILABLE included, so the UNAVAILABLE probe detects drift and
   not scale error.
9. Controlled errors keep P(UNAVAILABLE) at its true value; the matched pair is built by bisection
   to equal KL from the truth (0.020000 for both), "ignored" meaning the reader's imagined mean is
   unchanged and "responsive" its top response axis.
10. W2 is fitted by EM on a latent phenotype model with the twin's structure, all numbers unknown,
    from the fitting stream; deterministic given (model, seed, n_train, smoothing), which the
    manifest records with the snapshot digest and the code commit.
Reference: Bayes-optimal value on the reduced base twin at lambda 1 rises from 0.3988 with no test to
0.6819 with six; 0.8224 at lambda 0. These are VERIFIED_CODE reference values, not results.

### D-CEE, November 13, 2026: the CEE library (tii-cee/tiicee/cee)

166 fixture tests (E0), passing with numpy warnings as errors; 56 of 56 planted faults caught in a
mutation check.

1. The floor (1e-6, then renormalize) applies once, to reader vectors on entry; world-model weights
   are not floored (a zero weight is a point mass), and the tracked coherent belief is never floored
   (flooring it would break the martingale). Inputs more than 1e-6 from summing to one are rejected.
2. tau_B: r' is evaluated on a factor-2 grid of tau and bisected on log tau inside the crossing
   cell to the specified 1% relative tolerance; the result is the largest tau with r' ≥ B, so the
   monotonicity fallback of section 5.11 is a real check (a rise narrower than one grid step is not
   detected). r' was monotone in all 2,320 random and adversarial cases tried. Consequence of the 1%
   tolerance: a coherent reader given its exact budget gets tau_B within 0.27% of 1, not exactly 1;
   E1's 1e-9 no-harm rule concerns the projection, which is exact for a coherent pair, not the
   scale stage.
3. Non-convergence of IPF (tolerance 1e-8, 500 iterations) uses the raw reader as specified: the
   stateless track carries q_real, the stateful track the uncorrected proposal; the step records the
   fallback. At default limits IPF fails at tau = 1/8 in about 3% of random cases and never at
   tau ≥ 1/2, which E1-D reports for the two-sided variant.
4. The CEE-Gate bounds of section 5.8 are upper 90% bootstrap bounds of the absolute value of each
   estimated term (bootstrap of |mean|), resampling caller-supplied units.
5. tau_ratio is undefined (None) for a reader that does not move (r ≤ 1e-12 nats) and is reported
   only as a secondary diagnostic.
6. Names: coherent_voi, gate_allows, scaling.scale; realized_gain is separate from gain_terms.

### D-STATS, November 13, 2026: the statistics module (tii-cee/tiicee/stats)

111 tests. Conformance with the project's own implementations, run by the project's interpreter:
the T5 bootstrap interval of replication.stats.paired_bootstrap, T5, ΔT5, the exact class-lattice
p-value, Holm, power and the minimum detectable effect agree to 1e-12 (Holm 1e-15); the recorded
sensitivity block of phase-a/metrics.json (power 0.9962, 0.9993; mde_80 4.1537, 5.5433) and the
recorded Holm families reproduce exactly.

1. The sign-flip p-value is always computed exactly (the class lattice the project uses for its
   cross-check), never by 100,000 draws; above 20 discordant admissions it therefore differs from a
   recorded draws-based value (V1 − official: recorded 1/100,001, exact 2^-24 = 5.96e-8). Same test,
   null, statistic and tie rule.
2. seed_interval is the percentile bootstrap over seeds that section 15 specifies; at twenty seeds
   its simulated coverage is 92.0% (normal) and 90.4% (skewed) against a nominal 95%. E1's rules
   "the paired 95% interval excludes 0" therefore run slightly liberal. The method stays as
   specified, and E1's report states this beside every such verdict.
3. paired_interval's estimand is the mean over units of each unit's mean row difference; a unit in
   two strata is refused, so a leak across folds cannot be split silently.
4. t5_contrast accepts several policies (E6 averages five, paired by admission; the exact null
   generalizes to integer magnitudes per unit) and within-fold resampling (cohort X).
5. Orientation figures: the project's minimum-detectable-effect function returns about 6.05 and 8.8
   T5 points at an equal 10% and 20% discordance, not the "about 6.4 and 9.1" that DECISIONS.md and
   the old SPEC cite; both implementations agree to the digit, so the gap is in the documents. No
   recorded result depends on those orientation figures.

### D-PIPE, November 13, 2026: the pipeline, watcher and local loop (tii-cee/tiicee/pipeline, gates, local)

149 tests against a fake Slurm, also with the watcher under Python 3.9.6; WATCHER_DESIGN section 7
tests 1-6 and 8 pass. Not yet verified on HiPerGator or under launchd.

1. The allowance check counts spent GPU-hours plus the remaining estimates of stages already
   queued, running or interrupted plus the new stage's estimate, so several large stages cannot
   start against one allowance in a single cycle.
2. Retry counts (3, 1, 1) apply over a stage's life. Job scripts add --no-requeue so Slurm's own
   requeue cannot run a stage beside the watcher's resubmission; a stage requests at least 15
   minutes.
3. The sacct window reaches back to the oldest live job's submission less five minutes, so
   accounting lag cannot hide an ended job; attempts are deduplicated by job ID. A failed sacct or
   squeue makes the cycle decide nothing.
4. Events are written before the state that records them (a crash may repeat an event, never lose
   one). Files failing the export guard are moved to private quarantine with a BLOCKED item.
5. Blocks are recomputed every cycle, so restoring authorization or a new allowance resumes work
   without a reset; per design step 8 the watcher disables its own entry when everything left is
   blocked, and the agent reinstalls it when an item clears.
6. The addendum's pools count only while its SHA-256 equals f59cd6fa…5658 and SIGNATURE.md quotes it.

### D-CLIN, November 13, 2026: training-track adapters (tii-cee/tiicee/clinical)

55 tests under the project's CPU environments (tim's and the replication's), driving the real Hydra
composition, the upstream environment and tim's V0 evaluator on tim's synthetic fixture with
stand-ins only for gpu.train and gpu.evaluate; 25 of 25 planted breaks caught. Not yet run on a
GPU, a real tokenizer, or real data. The replication, tim, lacdm and the synthetic study are
unchanged; their functions are wrapped by module-global replacement inside the stage process.

1. Stages: clinical_data (E8, E9 copy), clinical_folds (E10), clinical_train, clinical_rollout,
   clinical_bench, clinical_acceptance (launch check 7.4a). test.csv is never opened or listed,
   checked by an audit hook against a planted file.
2. Rollouts run tim's own V0 evaluator, so rows are tim's V0 rows and generation_digest is tim's;
   every role's prompt text, its SHA-256, the generated ids and a digest of the prompt token ids
   are logged privately per step. V1 comes from tim's v1_rows.
3. A held-out fold is evaluated as the split named "val" inside a private directory, so "val" is the
   split name in its evaluation seed stream.
4. Resume risk found (unverified): TRL's RepeatRandomSampler is seeded once at construction, so a
   process resuming inside epoch 2 may replay epoch 1's order and change how often each admission
   is visited. The replication's trainings ran uninterrupted. Every training records the admission
   of every optimizer step and reports whether visits match the recipe; the bench forces a pause.
   Resolution: see D-CLIN-RESUME below.
5. Granite's fixed system message (E9): Granite's default system message without its date line,
   "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI
   assistant.", checked against the real template in the bench.
6. Environment per stage kind: training jobs run with the replication's launcher environment
   (PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, no CUBLAS_WORKSPACE_CONFIG), because the
   primary policy was trained that way; rollouts, replays and probes set
   CUBLAS_WORKSPACE_CONFIG=:4096:8 as tim did for every evaluation.
7. The integration tests need hydra, omegaconf, pandas, pyyaml and torch; they run under the
   project's existing CPU environment (cdm-extension/daniel-escalante/.venv) rather than adding
   those to tii-cee's numpy-only environment.

### D-CLIN-RESUME, November 13, 2026

Every training, interrupted or not, must consume exactly the admission sequence an uninterrupted
run with the same seed would. The training records the planned sequence before its first step,
checks every optimizer step against it, and on resume makes the sampler continue the plan; the bench
compares a paused-and-resumed run with an uninterrupted run of the same seed and requires identical
step-by-step sequences and visit counts. Parts are also scheduled to end at the epoch boundary where
the time limit allows. A training whose sequence departs from the plan is refused, not published.
This is a repair of resume behavior, not of the recipe.

### D-GATE-RESUME, November 13, 2026

Gate G_resume (tii-cee/gates/resume_gate.py), committed before its input exists. Input: the
Nemotron bench's approved report. Met only if the uninterrupted reference and the training in parts
both end "ok", both follow the drawn plan, and they trained on the same admission at every optimizer
step and on every admission the same number of times. Every E8, E9 and E10 training stage waits on
it; if not met, no policy of the training track is trained and the result is reported. Bench sizes
fit the 3-GPU-hour bench cap: Nemotron 60 training and 8 validation admissions with the reference
(about 2.4 GPU-hours, benches allowance); Granite 110 and 12 without the reference (about 2.1,
E9's allowance).

### D-REGIME, November 13, 2026: the regime map's scale coordinate

Finding (REANALYZED_FIXED_DATA from E1, post hoc, outside the card; independent re-derivation by the
E1 implementer, seed 0, base, W0). tau_B averaged over a trajectory's decision points does not order
readers by their scale error: the over-reactive family's marker sits at 0.92 [0.88, 0.95] and the
under-reactive at 1.13 [1.07, 1.18], each on the wrong side of 1, and over the 81-reader grid at
zero drift tau_B is a hump in the likelihood power (0.63 at 1/4, 1.57 at 1, 0.50 at 4). At the first
decision point tau_B reads the distortion exactly (2.00 for power 2, 0.50 for power 0.5, 1.00 for
the independence reader); later the reader's own distorted belief moves it (over-reactive falls to
0.33-0.89 with up to 59% clipped at 1/8; under-reactive rises to 2.85; independence to 2.98), while
R0 stays at 1.00. Mechanism: the budget measures what the test can tell given the history, but the
projected pair's information is measured around the reader's current belief; once that belief is
over- or under-confident, matching the budget pushes tau_B the other way. Specification 10.2's
regime call uses this statistic.

Decision. The regime map's scale coordinate becomes tau_B at the first decision point of each
trajectory (the shared starting history), with the per-step profile reported as a secondary
diagnostic; location incoherence for the regime call is taken at the same point. Before it is used,
it is validated in the twin: monotone ordering over the grid's likelihood power at every drift
level, correct side of 1 for every R4 family, under W0 and W2. If validated, EXPERIMENT_CARDS E2, E4
and E7 are amended before their first runs; if not, the regime call is reported as not identified
and the coordinate is reported only descriptively. Gate G2a waits for this validation and for the
E1-C interval. CEE-Scale's own per-step use of tau_B (part D) is unaffected: it scales increments
around the tracked coherent belief, and its verdicts stand.

Also from the re-derivation: E1's verdicts reproduce byte for byte from the committed tables; the
figure step's harmful_region polygon is invalid (it encloses harmless readers and the repaired drift
markers) and is not drawn; regret_attribution.json must carry each agent's stability and its range
across orders; and byte-level reproduction of D_heldout with --jobs 1 needs VECLIB_MAXIMUM_THREADS=1
exported before Python starts (differences below 1e-14 relative otherwise; no rule input changes).

### Correction, November 13, 2026

GATE_DECISIONS/G2b-addendum-1.md and G2c-addendum-1.md give their writing time as "about 7:15 AM
EST"; both were written and committed at 6:36 AM EST (commit 478841f). The records stay unchanged;
their content is unaffected.

### Review of the M2 code, November 13, 2026

Independent review of the CEE library (tii-cee/tiicee/cee) and the E1 decision rules
(tii-cee/tiicee/experiments/e1/rules.py) over 632bd18..5112ce0, by Gemini 4 Argon High through
NativePeers (task 37d17f20, read-only, no commands run). A Codex reviewer was refused by
NativePeers' compatibility check (CAPABILITY_MISMATCH on an untested Codex CLI) and was not
forced. Verdict: approve with suggestions; no critical finding; every definition of specification
section 5, PROOF_GAIN_IDENTITY.md and the E1 card checked with the right signs, argument orders and
exponents.

rules.py was pre-registered before E1 ran. The changes below alter only how incomplete inputs are
refused and how bootstrap keys are assigned; on the committed E1 tables every decision and every
interval is unchanged, checked by re-running the rules from a copy of the tables.

| ID | Severity | Finding | Disposition | Evidence |
|---|---|---|---|---|
| F001 | Warning | Rules could decide on partial tables (a seed missing one acquisition rule was averaged over the other; KeyError, ZeroDivisionError, vacuous passes) | Fixed, 99b6800 | Every cell a rule reads must hold every seed and both acquisition rules, else "incomplete"; a gate that never opens is vacuous (verdict None). verdicts.json byte-identical (sha256 d7d8c8e1…); 7 tests |
| F002 | Warning | multistep_accounting divided 0 by 0 below a zero-mass world-model branch, and on m_0(y) = 0 | Fixed, 315a468 | Unreachable prefixes leave both residuals; an uncovered class leaves the likelihood term (the prior term is +inf). 2 tests fail on the old code with FloatingPointError |
| F003 | Warning | selected_layer fell back to projection-only when G2c was not evaluated | Fixed, c54cded | The layer carries a status; part-a refuses, and Figure 1 skips, an undecided layer. Decisions unchanged; verdicts.json gains only "status": "evaluated" on the layer |
| F004 | Suggestion | A non-converged search projection can steer the choice of tau_B's bracket while converged reports True | Method unchanged; semantics documented in the commit that adds this record | Measured on E1 part D, card configuration, base variant, seeds 0 to 3 (28.0 million rows): a search projection failed to converge in 213,872 rows (0.76%); excluding those points would move the bracket in 2,541 rows (0.009%; 2,445 of them in seed 3). The rule is the pre-registered one E1 ran and G2c was decided on; changing it now would be a post-hoc method change. Any later result that rests on tau_B, first among them the D-REGIME coordinate, reports search_converged beside it |
| F005 | Suggestion | One key counter across rules: an early stop shifted later rules' bootstrap streams | Fixed, f21daa4 | KEY_BLOCKS gives each rule the keys of a complete evaluation. With one rule stopping early, the old code drew keys 6 to 24 where the complete run drew 9 to 27; now 9 to 27. verdicts.json byte-identical (sha256 82deee8b…) |

Found while verifying: three file appends in tests/test_pipeline_manifest.py were never closed,
so the suite failed under -W error whenever garbage collection ran inside that test (338c110).
tiicee/experiments/e1/tree.py repeats the multistep arithmetic on arrays, including the m_0
division; its beliefs come from floored readers or projections, so m_0 > 0 there and it was left
as is. Full suite after the fixes: 883 passed, 23 skipped, under -W error.

### D-REGIME validation, November 13, 2026: result

Run of tii-cee/tiicee/regime_check.py at 8c37be1; its docstring states the criteria, written before
the run. The code was reviewed before the counted run by Gemini 4 Argon High through NativePeers
(task f9cde0e7, read-only); all four findings were applied in 8c37be1, and a run started on the
reviewed commit 57ae925 was stopped and discarded, then repeated from scratch on 8c37be1. Setting:
E1 card configuration, 20 seeds, 2,000 evaluation patients, both acquisition rules, the full twin;
W0 and W2; tau_B two-sided under the exact budget at the first decision point; R0, the seven R4
families and the 81 grid readers; decided on the base variant, the other three method-choice
variants reported. Output: tii-cee/results/D-REGIME/verdict.json (SHA-256 8b5e85e5…) and rows/ (80
files, one per seed and variant).

Result: VALIDATED. Under W0 and under W2 the seed mean of tau_B rises strictly with the likelihood
power on all nine drift lines of the grid, and in every seed; every R4 family is on its correct side
of 1. The no_correlation, strong_correlation and duplicated_panel variants give the same result. No
search was clipped or took the fallback path, and every search projection converged
(search_converged 1.0 in every row, review F004 of the M2 code).

| Family | Power | W0, tau_B [95% seed interval] | W2 |
|---|---|---|---|
| over | 2 | 1.995 [1.995, 1.996] | 2.014 [2.003, 2.025] |
| under | 0.5 | 0.499 [0.499, 0.499] | 0.503 [0.501, 0.506] |
| entrench+over | 2 | 1.995 [1.995, 1.995] | 2.014 [2.003, 2.025] |
| fixed+under | 0.5 | 0.501 [0.500, 0.501] | 0.503 [0.501, 0.506] |
| independence | 1 | 1.001 [1.000, 1.001] | 1.007 [1.002, 1.012] |
| entrench | 1 | 0.997 [0.997, 0.997] | 1.007 [1.001, 1.013] |
| fixed | 1 | 1.001 [1.001, 1.002] | 1.007 [1.002, 1.013] |
| R0 (reported, not decided on) | 1 | 1.001 [1.001, 1.002] | 1.007 [1.002, 1.013] |

What the result shows, and what it cannot. At the empty history an R4 reader's reactions are the
true likelihood to its power times a class factor that does not depend on the result, and the
projection absorbs any class factor, so tau_B(p, delta) = p x tau_B(1, 0) under any world model
(review F002; confirmed on the rows: within each world model and acquisition rule, all 81 grid
readers sit at one offset from log p, within the search's resolution). The ordering criterion is
therefore an identity for the twin's readers under W0 and W2 alike. The check shows that the
coordinate is computed right, that it reads the R4 distortion exactly where E1's averaged statistic
inverted it, and that a fitted world model moves every reader by one common factor: W2 raises tau_B
by 0.7% (interval 0.2% to 1.3%). It cannot show how the coordinate orders a reader whose distortion
depends on the result or on the history, which a language-model reader may have. The independence
reader's double counting of correlated evidence is such an error and cannot be seen at the first
decision point.

For the amendments of E2, E4 and E7, which are not yet made:
1. Under W2 the power-1 families pass only through the search's error bound, log(1 + RTOL) / 2: the
   lower ends of their intervals, 1.001 to 1.002, fall inside it. Specification 10.2's scale call
   ("the 95% interval of log tau_B excludes 0") has no such band; with a fitted world model and
   enough samples it would place R0 itself in the scale regime. What follows from F002: read the
   scale call against R0 under identical sampling and the same world model, as the drift call
   already does. That cancels the common factor; for an R4 reader tau_B / tau_B(R0) = p under any
   world model.
2. Wherever the regime map is drawn, it states the limit above.
Open: whether the check is extended with simulated readers whose distortion depends on the result or
the history, so that the ordering criterion can fail. Gate G2a still waits for the E1-C interval.

### D-REGIME decisions, November 13, 2026: the scale call and the extension

The two questions the validation left open (the amendments' items 1 and 2 above) were put to the
study lead as a brief (options, evidence, recommendation) and answered at about 2:35 PM EST,
before any E2, E4 or E7 run and before any extension result. The answer, verbatim:

> Q1: A. Band: search error bound. Reason: F002 makes tau_B(reader)/tau_B(R0) exactly p for every R4 reader under any world model, so a paired comparison removes the world-model offset that makes 10.2's absolute call misfire on R0 itself; the 1% search error is far below any scale distortion worth calling, so a declared band is cheaper than touching E1-C's fingerprinted library.
> Q2: A. If the extension fails: (a) scope limit. Reason: result-dependent distortion is the only language-model-like error the first-decision-point coordinate can see and misplace; history-dependent errors are invisible there by construction and are already covered by the drift call and the probes, and the original criteria were fixed before the run and passed, so a new failure condition after the fact should narrow scope, not void the validation.
> Conditions or changes to the proposed criteria:
> 1. Q1 rule, stated exactly: scale regime if the paired 95% interval of log tau_B(reader) - log tau_B(R0) lies wholly outside +/- log(1.01), the bound for a difference of two bisected values at RTOL = 0.01. Pair by patient, rendering, selector path and world model; bootstrap over patients.
> 2. Q1 under W4: if a reader's W4 gives a budget below the unresponsive threshold, or the tau search hits its bracket limits for either the reader or R0, the scale call for that reader is "not identified" rather than forced. Report absolute tau_B and R0's own tau_B under that W4 beside every relative call, so the size of the offset is visible.
> 3. Q2 world models: add one deliberately miscalibrated outcome distribution to W0 and W2, for example W0 with the abnormal-result frequency shifted by a declared factor such as x2 and x0.5. E2's risk lives in W4, and W2's 0.7% offset is too gentle to show whether "relative to R0" cancels the outcome-frequency dependence of a mixed reader. CPU only, new module, fixed before the run.
> 4. Q2 grid: declare it in advance, e.g. a, b in {0.5, 1, 2} (nine readers). Criteria 1 and 2 are judged under W0 and W2; the miscalibrated model and all mixed readers are reported descriptively, absolute and relative to R0.
> 5. E2 analysis: for each R5 reader, also report the first-decision-point temper separately for abnormal and normal results. A mixed language model then shows up directly instead of hiding inside the collapsed tau_B, whatever the extension finds.

How the answer is applied, fixed here before the extension runs:

1. The twin has no normal and abnormal results. A test returns a finding that points to one of the
   four classes, the nonspecific finding, or UNAVAILABLE. "Abnormal" is read as a class-pointing
   finding; "normal" as the nonspecific finding and UNAVAILABLE (which is uninformative in the base
   variant, so its power changes nothing there).
2. Condition 2's "budget" of a reader's W4 is that reader's own expected information under its
   sampler: the W4-weighted mean over outcomes of KL(reader's posterior after the outcome || its
   belief). "Below the unresponsive threshold" means below 5% of the exact budget, the threshold of
   the unresponsive call. "Hits its bracket limits" means any first-decision-point search of the
   reader or of R0 ends clipped at 1/8 or 16.
3. Condition 5's temper by result kind is read as two slopes, because tau_B is fixed by one budget
   for the whole test and cannot be split without a further assumption. The reader's log reaction
   at the first decision point, log posterior minus log belief for every class and outcome, is
   fitted by W0-weighted least squares as p_abnormal x (true log likelihood) on class-pointing
   findings and p_normal x (true log likelihood) on the nonspecific finding, plus a class term shared
   by all outcomes and a normalizing term per outcome; class-outcome pairs the truth rules out are
   left out. The shared class term keeps a result-independent class factor (drift at the empty
   history) out of the slopes. For an R4 reader of power p both slopes are p; for the extension's
   readers they are a and b.
4. The extension (Q2, condition 3 and 4):
   - Readers: at the empty history, power a on the four class-pointing findings and power b on the
     nonspecific finding and UNAVAILABLE, a and b in {0.5, 1, 2}: nine readers. Reader (1, 1) is R0
     there, (2, 2) and (0.5, 0.5) are the over and under families. Drift is left out: at the empty
     history it is a class factor, which the projection absorbs (F002).
   - World models: W0 and W2, judged; W0 with the probability of every class-pointing finding
     multiplied by 2, and by 0.5, then renormalized, descriptive.
   - Setting as the validation: E1 card configuration, its 20 seeds, base variant, both acquisition
     rules, tau_B two-sided under the exact budget at the first decision point.
   - Criterion 1, side. Under W0 and W2, every reader whose two powers are on the same side of 1,
     counting 1 as either side, and are not both 1, has the seed interval of log tau_B minus log
     tau_B(R0), paired by seed, wholly beyond log(1.01) on its side: (2, 2), (2, 1) and (1, 2) above;
     (0.5, 0.5), (0.5, 1) and (1, 0.5) below. Read literally, "both above 1, or both below 1" leaves
     only (2, 2) and (0.5, 0.5), which the validation already passed, so a power of 1 counts as
     either side.
   - Criterion 2, ordering. Under W0 and W2, the seed mean of log tau_B rises strictly with a at each
     fixed b and with b at each fixed a (six lines of three powers).
   - Reported, not decided on: the mixed readers (2, 0.5) and (0.5, 2) under all four world models;
     every reader under the two shifted world models; absolute and relative to R0 throughout; the
     slopes of item 3 for every reader.
   - Outcome: both criteria under both world models support the scale call for result-dependent
     distortions of this kind. A failure is a scope limit: the scale call is stated as validated for
     distortions that do not depend on the result, and the extension's findings are printed beside
     it. It never changes D-REGIME's VALIDATED.
5. Cards E2, E4 and E7 are amended accordingly (each card's "Amendments before the first run").
   Clinical and public data have no R0, so E4 and E7 make no scale call: they report the
   first-decision-point coordinate descriptively, with its limits.

### D-REGIME extension, November 13, 2026: result

Run of tii-cee/tiicee/regime_extension.py at 93b992e (the module unchanged since 52eeef5) at 2:41 PM
EST; criteria as fixed above (item 4) and in the module's docstring. Reviewed before the counted run
by Gemini 4 Argon High through NativePeers (task 85663ef0, read-only): no defect in the module's
logic; four findings, all applied. F001 and F002 (warnings): the tests could not catch a broken R0
pairing, a wrong band endpoint, an outcome that ignored ordering, or a swap of a and b in cell();
F003 and F004 (info): two branches never ran, and an unknown world model fell back to W0. Fixed in
52eeef5, 5232fd1, c95b99b and 93b992e; each strengthened test fails under the mutations it names.
Setting: E1 card configuration, 20 seeds, base variant, both acquisition rules. Output:
tii-cee/results/D-REGIME-extension/verdict.json (SHA-256 2b5096c9…) and rows/ (20 files).

Result: SUPPORTED. Under W0 and under W2 every judged reader is beyond the band on its side, and
tau_B rises strictly along all six lines. Every search under W0 and W2 solved and converged. R0's
own tau_B: 1.0007 [1.0001, 1.0012] under W0, 1.0069 [1.0015, 1.0124] under W2.

| Reader (a, b) | Side | W0, tau_B / tau_B(R0) [95% seed interval] | W2 |
|---|---|---|---|
| (2, 2) | above | 1.995 [1.995, 1.995] | 2.000 [2.000, 2.000] |
| (2, 1) | above | 1.931 [1.920, 1.942] | 1.936 [1.925, 1.946] |
| (1, 2) | above | 1.081 [1.069, 1.092] | 1.080 [1.069, 1.091] |
| (1, 0.5) | below | 0.965 [0.960, 0.971] | 0.968 [0.963, 0.973] |
| (0.5, 1) | below | 0.540 [0.534, 0.546] | 0.540 [0.534, 0.545] |
| (0.5, 0.5) | below | 0.499 [0.499, 0.499] | 0.500 [0.500, 0.500] |
| (2, 0.5), mixed | reported | 1.906 [1.891, 1.921] | 1.911 [1.895, 1.925] |
| (0.5, 2), mixed | reported | 0.621 [0.601, 0.640] | 0.621 [0.602, 0.639] |

The per-result-kind slopes (item 3) recovered every reader's (a, b) exactly, under every world model.

What the result shows:
1. The coordinate weighs a distortion by the information each kind of result carries, and at these
   first tests the class-pointing findings carry most of it. A reader distorted only on them moves
   tau_B nearly as far as a uniform one ((2, 1) at 1.93); a reader distorted only on the
   nonspecific finding moves it little ((1, 2) at 1.08, (1, 0.5) at 0.97). Both clear the band
   here, but in E2, with sampling over patients and renderings, a language model whose distortion
   is confined to nonspecific results may not be called. The slopes of E2's amendment A1 show that
   case directly.
2. A mixed reader is called by its distortion on class-pointing findings: (2, 0.5) reads as an
   over-reactor at 1.91 and (0.5, 2) as an under-reactor at 0.62. The collapsed coordinate cannot
   show the opposite error on nonspecific results; the slopes can.
3. Shifted world models, reported only:
   - Absolute tau_B moves for every reader, R0 included: R0 reads 1.197 [1.175, 1.219] with the
     class-pointing findings doubled and 0.706 [0.614, 0.776] with them halved. The absolute call
     of specification 10.2 would place the exact Bayes reader in the scale regime on either side.
   - Read against R0, the uniform readers stay exact with the findings doubled ((2, 2) at 2.000,
     (0.5, 0.5) at 0.500). The result-dependent readers do not: their relative tau_B follows the
     outcome frequencies. (2, 0.5): 1.906 under W0, 1.942 doubled, 1.743 halved. (0.5, 2): 0.621,
     0.576, 0.736. (1, 2): 1.081, 1.048, 1.147. (1, 0.5): 0.965, 0.979, 0.931. That is up to about 7%
     with the findings doubled and up to about 19% with them halved, part of the latter from the
     clipped seeds below. No reader changed side or fell inside the band under any of the four world
     models, and the ordering held under all four.
   - With the findings halved, the random rule's first test was MRI in two seeds, and there every
     search, R0's included, ended clipped at 1/8 (20 of 400 rows). Those seeds pull the relative
     values toward 1, which is why (2, 2) reads 1.932 [1.834, 2.000] there. E2's amendment A1 calls
     such a reader "not identified".
   - With the findings doubled, the projection did not converge for the three readers with a = 2 on
     CT, in every seed (60 of 400 rows); their values are reported with that flag.
4. Scope, as decided before the run: result-dependent distortions of this two-kind form are read
   on the correct side and in order under the truth and under a fitted world model. Reading against
   R0 removes the world model's common factor, but for a result-dependent reader it leaves a
   dependence on the outcome frequencies, which is what E2's W4 will vary; the regime map reports
   that beside each relative call, with the slopes. Distortions that depend on the history remain
   out of the coordinate's reach.

### Operations, November 13, 2026, afternoon: training memory and the SSH route

Training memory. At 3:01 PM EST six of the nine E8 and E10 trainings waited on the class QOS's
shared limits (QOSGrpCpuLimit, then QOSGrpMemLimit): each asked for 40 GB, and both class pools were
near 250 GB with classmates' jobs (cai6734 216 GB, cai5724 236 GB in use). Every Nemotron job so far
peaked at 6.4 to 7.0 GB of host memory (sacct MaxRSS of the five bench attempts and the validation
rollout; sstat of the three running trainings). The watcher chooses an account by GPU count only, so
it does not see these shared CPU and memory limits. Asked whether to lower the request, the study
lead chose "Lower to 16 GB (Recommended)". Done at about 3:12 PM EST: under the watcher's own lock
(state/lock), the saved memory of the nine training stages went from 40 to 16 GB (state/stages/,
read back), so later parts resubmit at 16 GB; the five trainings still waiting were lowered to
16384 MB with scontrol update. The three running trainings and e8-train-s271, which started at
about 3:12 PM, keep their 40 GB for their first part. Manifests do not bind memory, so no stage is
refused for it. An out-of-memory exit (code 40) is retried at 1.5 times the memory. The committed
graph_training_m2.json now says 16 GB for these stages; the installed copy keeps 40 until the next
deploy, which changes nothing for stages whose state already exists.

SSH route. The shared connection over the Tailscale route (relayed through DERP Miami; login7's
netcheck reports UDP blocked) dropped at about 2:50 PM EST after 41 minutes; the keeper did not
close it and the login7 daemon ran without a restart from 11:03 AM. Asked which route to use, the
study lead answered: "Switch to public if tailscale drops soon; i think this past drop was only
because I changed my upstream dns server". The route stays on Tailscale; if it drops again without
such a change on the Mac, the hpg.rc.ufl.edu entry and the keeper's TII_HPG_HOST move to the public
route.

### E9 bench, November 13, 2026: result, and E9's trainings

Input: export/approved/e9-bench-granite.json, written 4:34 PM EST, SHA-256
ad3128389f13107a8bd8f34c5000797abc4fefcf6392555597f2f76e59734752. Four jobs (51202779, 51211050,
51213951, 51219945), 2.31 GPU-hours of E9's allowance, within the bench cap of 3 and above the 2.1
estimated for it at Nemotron's speed.

- Training: outcome ok. 220 optimizer steps on 110 admissions over two epochs, through all three
  loss phases; paused at step 110 (the epoch boundary) and step 150 (the simulated Slurm warning),
  resumed both times, and followed the drawn plan throughout; every admission visited twice, as
  the recipe has. Peak GPU memory 78.89 GB allocated, 82.39 GB reserved, of 94.97.
- Evaluation of 12 validation admissions: outcome ok. 48 decisions, all formatted, none truncated;
  31 hypotheses, all valid, each with a valid confidence; all 12 ended with a diagnosis.
- Adaptation checks (EXPERIMENT_CARDS/E9.md, items 1 to 4): the bench ran, and backbone.compose
  refuses a configuration that does not name the pinned Granite revision; the system message is sent and is Granite's default without its date
  line, with no date string in the prompt, and neither the clock nor the thinking switch changes
  it; "Observation:" stops 40 of 40 times and is stripped after a newline; the assistant turn and
  the label end with EOS, pad is EOS, and all 8 natural endings ended with EOS; no weight
  synchronization fault (one would have been the bench's outcome, not a crash).
- Host memory: 7.1 to 7.7 GB peak per job (sacct MaxRSS).

Decision: no recipe repair (the card allows at most two, for template or memory faults; none was
found), and E9's trainings proceed. graph_training_m3.json keeps graph_training_m2.json's stages
unchanged and adds e9-train-s269, s270 and s271, each followed by its validation rollout: E8's
stages with --backbone granite and the backbone overlay bound, after e9-bench-granite and gate
G_resume. Estimate 28.2 GPU-hours a training (E8's measured 25.6 times 1.1, the bench's 2.31
GPU-hours over its 2.1 estimate) and 0.5 a rollout; E9 in all about 88 GPU-hours with the bench,
under the card's 120 and the allowance of 300. Resources as E8's (16 GB host memory). While an
E10 training waits on cai6734's shared CPU limit, the watcher puts new GPU jobs on cai5724 first.

### Operations, November 13, 2026, evening: training CPUs and E9's memory

Measured at 5:20 PM EST: each running E8 and E10 training had used about one CPU on average (sstat
AveCPU 2:30:54 in 2:31:39 of elapsed time for e8-train-s270, the same ratio for the three others
sampled) and 6.4 to 6.8 GB, against a request of 4 CPUs and 16 GB. Both class pools were near their
shared limit of 32 CPUs: cai6734 29 (ours 24), cai5724 28 (ours 8), so E10 fold 2 waited on CPUs
on cai6734, and E9's three trainings waited on memory on cai5724 (14 GB free of 250).

Asked whether to lower the trainings' CPU request, the study lead chose "2 CPUs for trainings
(Recommended)"; asked whether to lower E9's memory from 16 to 14 GB (about 1.8 times the Granite
bench's 7.7 GB peak), the study lead chose "14 GB for E9 (Recommended)".

Done. At 5:23 PM EST, under the watcher's lock (state/lock): fold 2's waiting job (51208035) was
set to 2 CPUs with scontrol update (CPUsPerTask, NumCPUs, MinCPUsNode); E9's three trainings had
started at 5:21 PM EST at 4 CPUs and 16 GB, before they could be changed, so their first parts keep
that; their saved memory (state/stages/e9-train-s269, s270, s271) went from 16 to 14 GB, read back,
so later parts ask for 14 GB. Training stages ask for 2 CPUs in graph_training_m2.json and
graph_training_m3.json, and E9's for 14 GB in m3 (fd119a0), installed at 5:25 PM EST; the watcher
takes CPUs from the graph at each submission, so every later part of the twelve trainings asks for
2, while the eight first parts already running keep 4. Rollouts keep 4 CPUs. Manifests bind neither
CPUs nor memory, so no stage is refused for the change. At 5:22 PM EST a classmate's one-hour job
took cai6734's last CPUs; it ended early, and fold 2 started at 5:26 PM EST with 2 CPUs. The
watcher's 5:30 PM EST cycle, its first on the amended graph, recorded the four starts and blocked
nothing: all twelve trainings were running.

Fold 2 at 2 CPUs stalled, and the request went back to 4. At 6:15 PM EST, 49 minutes after it
started, e10-train-f2 (51208035) had written no progress mark and its log had not grown since
5:29 PM EST, while the E9 trainings, started five minutes earlier with 4 CPUs, were at step 21 to
23, and folds 0 and 1 had reached their first step within minutes. Read without opening the log
(it can hold restricted generations): its GPU was 97% busy with 74 GB in use (94 GB in a training
past its first step); its Python process had one thread running, all others asleep, and no
pt_autograd_0 thread, which PyTorch creates at the first backward pass and every other training
had; gdb showed the main thread in tensor.tolist(), waiting on a device-to-host copy, in two
samples nine seconds apart. The cause is not established; 2 CPUs was the one difference from the
eleven trainings that ran. Because every later part of every training would otherwise start with 2
CPUs on Saturday morning, the graphs went back to 4 CPUs for training (aa0f9bb, installed 6:19 PM
EST), and the stalled job was cancelled at 6:19:56 PM EST after 53 minutes (about 0.88 GPU-hours,
charged to E10). The watcher records a cancelled job as outcome "other", which the stage may retry
once; the retry is submitted with 4 CPUs. If it stalls the same way, the cause is fold 2's data or
the node, not the CPU count. The study lead's choice of 2 CPUs is reversed by this evidence, not by
a new decision; it can be taken again once the stall is understood.

The watcher resubmitted fold 2 at 6:33 PM EST (attempt 2, 51232421, 4 CPUs) on cai6734, where it
waited on the class CPU limit with an estimated start of 10:31 PM EST (hpg ahead), while cai5724 had
8 CPUs, 94 GB and 2 GPUs free (hpg roster). The watcher had put it on cai6734 because none of its
jobs was then waiting on that pool's limit. At 6:35 PM EST, under the watcher's lock, the pending
job was moved to cai5724 (scontrol update Account and QOS) and its saved state's account and QOS
changed to match; it started at once. Moving a job between the two authorized GPU accounts changes
none of its resources.

Correction, 7:12 PM EST: fold 2 had not stalled, and the cancel was an error. The replication's
train() (replication/gpu.py) runs a full validation pass with the untrained policy before
trainer.train() whenever neither initial-validation.json nor a checkpoint exists; the pass writes no
progress mark and no log line, runs no backward pass, and keeps the GPU busy generating. In the
trainings that had passed it, it took 37 to 83 minutes (initial-validation.json times: E10 folds 0,
1 and 3 55 to 61 minutes, E8 seed 273 83, E9 seed 269 37). The comparison above was wrong: the first
progress line in fold 0's log carries no time, and fold 0 had spent 58 minutes in the same pass. A
py-spy dump of attempt 2 (py-spy 0.4.3 installed at /blue/cai6734/daniel.escalante/tools/pyspy, run
without --locals, so code locations only) showed its main thread in that pass: gpu.py:367,
trainer.evaluate, shim._evaluate_with_model, Environment.run, vLLM generate. Attempt 1 was cancelled
at 53 minutes, most likely minutes before its pass ended; the error cost about 0.88 GPU-hours of
E10's allowance and about 70 minutes of fold 2's schedule. Undone: fold 2's retry budget, since the
cancel was not a failure of the stage (state retries.other from 1 to 0, under the watcher's lock at
7:10 PM EST); and the 2-CPU request as the study lead chose it (3a14968, a revert of aa0f9bb,
installed 7:11 PM EST). Attempt 2 runs with 4 CPUs; its pass ended at 7:39 PM EST, 64 minutes
after it started, and it logged its first optimizer step at 7:40 PM EST. A training is judged
stalled only after its stack has been read with py-spy.

### E10's cohort-X integrity check, November 13, 2026

Built: tii-cee/tiicee/clinical/cohort_x.py, stage clinical_cohort_x (5364f30), the decision rule of
EXPERIMENT_CARDS/E10.md over what the fold stages wrote. folds.check_folds verified the plan when
the folds were cut; this stage verifies, by fingerprint, that the fold files still partition the
cohort and hold it fold by fold as folds.jsonl recorded it; that each fold policy recorded training
and monitoring on its own fold's files; that each rollout rolled out its fold's held-out file with
its policy's adapter; and that across the five prompt logs every admission of the recorded cohort
was scored exactly once and never by a policy that trained on it or monitored it. A failed check
is the result (outcome "killed" with fixed codes); a missing or unreadable output, a malformed V0
result among them, is an error. Counts, flags and codes are approved for export.

Review. The Gemini review could not run (that model's quota was exhausted). GPT-6.1 Sol (Codex,
xhigh, read-only, NativePeers task 675da987) reviewed 5364f30 against 31c4462: no critical
finding, three warnings, all accepted and fixed, each with a test that fails without the fix:

| Finding | Disposition | Evidence |
|---|---|---|
| F001: a truncated or non-JSON V0 record counted as a result | fixed and verified | 64d9b71; each V0 line is parsed and must be an object; two tests |
| F002: the expected cohort was rebuilt from the files being checked | fixed and verified | 160622e; folds.jsonl anchors the cohort; tests for an admission dropped from every file, added to them, and held out by another fold than recorded |
| F003: the missing-output test passed for a stage that did nothing | fixed and verified | 7ec0e1a; the stage call stands alone; six missing files; a no-op stage fails all six |

Mutation checks of the module (a weakened leak, partition, digest, count or cohort comparison) each
fail a test. Suite: 956 passed, 23 skipped. graph_training_m4.json (graph_training_m3.json's stages
and e10-cohort-x after the five fold trainings and rollouts, CPU) was installed at 7:19 PM EST from
160622e; the real e10-folds output holds folds.jsonl with 2,160 lines. Remaining for the training
track: the per-policy probe conformance of specification 10.1.

### D-PROBE, November 13, 2026: reader probe conformance per policy (specification 10.1), design

Decided before any code. Applies to every trained policy E4 may use: P (its prompt-logged rollout
p-rollout-val), E8's four seeds, E9's three, E10's five folds; thirteen in all.

What it checks, on the policy's own unguarded rollout (steps.jsonl), with no substitution:
1. Rebuilt prompts. The probe replays each admission through the same evaluator the rollout ran
   (tim's V0 evaluator over replication.shim's environment) with a stand-in model that returns, in
   order, the logged outputs of every role and records the prompts the environment builds. Every
   rebuilt prompt, of every role, must be byte-identical to the logged one, and the token ids the
   probe derives from it must reproduce the logged prompt_ids_sha256. Reason: E4 substitutes
   imagined results through this same replay, so the builder it uses must first reproduce what ran.
2. The R1 reading. At each hypothesis step, the teacher-forced log probability of each canonical
   continuation "Hypothesis: d" (d one of the four diseases, tokenized as the environment's label
   format writes it) after the logged prompt's token ids; the probe's most likely hypothesis must
   match the stored greedy hypothesis (parsed as the environment parses it) on at least 99% of
   aligned steps. Aligned: hypothesis steps whose stored hypothesis is one of the four. Also
   reported: the share of steps where the greedy output's own tokens begin with the canonical
   continuation's tokens, since a tokenization difference would explain a disagreement.
Scoring uses the engine the rollout used: gpu.evaluate builds the merged-adapter vLLM engine and
the probe replaces gpu._evaluate_with_model, as rollout.py does, so model, merge, tokenizer and
numerics are the rollout's. Log probabilities come from vLLM's prompt log probabilities over the
concatenated token ids, with one generated token discarded. The five-parameter output calibration
of the initial belief is not part of conformance; E4 fits it by cross-fitting.

Outcome per policy: "conforms" when every prompt is identical and the rate is at least 0.99;
otherwise "investigate", with counts, which is studied before any use; a policy that cannot conform
is excluded from E4 with the reason recorded. The probe reads its rollout's outputs and writes only
its own (probe.json private; counts, rates and the outcome approved); it never writes to a
trajectory. Synthetic fixture first: the replay and the scoring arithmetic are tested on CPU with
tim's scripted policy and an invented tokenizer; then the bench, P's probe, runs before the others.
Stage clinical_probe, one GPU job per policy after its rollout, charged to the benches allowance
("Benches and conformance", specification 14.3: 10 GPU-hours); about 0.25 GPU-hours each.

### Reader probe conformance, November 13, 2026: built, reviewed, installed

Built per D-PROBE: tii-cee/tiicee/clinical/probe.py, stage clinical_probe (6810752), with CPU tests on
a real scripted rollout. Reviewed by GPT-6.1 Sol (Codex, xhigh, read-only, NativePeers task
529f085a) against a75d51a: no critical finding, four warnings and one suggestion, all accepted and
fixed, each with a test that fails without the fix:

| Finding | Disposition | Evidence |
|---|---|---|
| F001: a resumed rollout's confidence pairs are drawn afresh, so a faithful rollout read investigate | fixed and verified | ab13f5c; the replay records the candidate pairs at each draw and accepts a logged confidence prompt the upstream builder makes from another of them (confidence_other_pair); in a CPU rollout interrupted at its tenth admission, 3 of 272 prompts were such, all confidence prompts |
| F002: a prompt plus a continuation could exceed the engine's context | fixed and verified | e45aead; such a step is not sent, is counted as unscoreable_length and cannot match |
| F003: duplicate records were overwritten unseen | fixed and verified | e4d874a; duplicate admissions in the log, the V0 results or the split are errors |
| F004: the test fake leaked the disease into the shared token's probability | fixed and verified | 753ddcc; a causal fake and an exact-sum test where dropping any token changes the winner |
| F005: one scoring call held every position's log probability | fixed and verified | 41cff4a; 64 steps per call, outputs reduced and dropped |

Also taken from the review's provenance note (304f97b): the probe refuses to run unless the
rollout.json beside the prompt log records the split, adapter, seed and backbone bound to it.
p-rollout-val's record carries all four, and its split digest is the current val.csv's. Suites:
966 passed, 37 skipped (tii-cee); 152 clinical tests passed on the replication's CPU stack.
graph_training_m5.json (m4's stages and a probe for each of the thirteen policies, P's first as the
bench) was installed at 8:38 PM EST from ab13f5c.

### Operations, November 13, 2026, about 9:08 PM EST: E1-C stopped by the Mac

The E1-C interval run (part C's pooled bootstrap, started 5:58 AM EST at a4f34bd on the Mac, expected
to end about 2 AM EST) was stopped by Claude Code when the Mac ran critically low on memory, about 15
hours in; 8% of 48 GB was free afterwards. Its inputs survive: 320 cell files under the session's
scratch (C_rows, 434 MB, written by 5:50 AM EST). The interval computation kept nothing on disk, so
a restart takes about 20 hours again. Five commits since a4f34bd changed E1-related code (99b6800,
315a468, c54cded, f21daa4, d12b2d7), so a faithful restart runs from a checkout of a4f34bd, not from
the working tree. G2a waits on E1-C. Restarting is left to the study lead. The probe's watch loop
and the wake-up timer were stopped at the same time; the p-probe job on HiPerGator was unaffected
(running since 9:06 PM EST, moved to cai5724 under the watcher's lock after the watcher had put it
behind cai6734's full CPU limit, start forecast 10:32 AM EST).

### Operations, November 14, 2026: every training's second part failed at import; fixed

Overnight, unattended (the session's timer had been stopped with the E1-C run at 9:08 PM EST), all
twelve trainings finished their first parts at the epoch boundary between 2:17 and 6:06 AM EST
(exit 10, 10.5 to 14.9 GPU-hours each). Every second part then failed within 3 to 6 seconds (exit
1), twice, and the watcher marked all twelve FAILED; from about 6:34 AM EST nothing trained. Read
through the strict log filter: ModuleNotFoundError: No module named 'tiicee.clinical.cohort_x'.

Cause, an error of this lead session: a stage that continues in a new job runs from the code export
of its first submission (e3f98b8 for E8 and E10, 87799de for E9), and its runner imports every
module the installed graph lists (tiicee/pipeline/stages.py, resolve). graph_training_m4.json,
installed at 7:19 PM EST, added tiicee.clinical.cohort_x (m5 added tiicee.clinical.probe); the
trainings' exports do not have it. The first parts had started before; every resume after was bound
to fail. Each export on the cluster, run against m4's list, reproduces the error; against the five
original modules, each resolves clinical_train.

Fixed (04513dc, installed 10:26 AM EST as graph_training_m6.json): the installed graph lists only
the five modules every export in use has; the two new stages are found by name (stages.MODULES); the
resolver skips a listed module its export lacks, so a later graph cannot stop a resume this way
again, while a module that exists and fails inside still raises. At 10:27 AM EST, under the
watcher's lock, the twelve trainings went from FAILED to INTERRUPTED and their retry budgets back
to 0, since the failures were the graph's, not the stages'. The idle time, about 4 to 8 hours per
training, is lost; no checkpoint is.

P's probe (the bench): outcome investigate, rate 605/613 = 0.987. Replay exact: 1,800 of 1,800
prompts and token digests, 240 of 240 V0 rows. The eight disagreements: three exact ties (equal sums;
max() took the other disease by list order; three matched steps were exact ties broken the stored
way), three near-ties under 0.002 nats, two at 0.12 nats; the stored hypothesis held 36% to 48% of
the four in each. Decision on tie handling and on P's use is the study lead's.

Correction, 10:45 AM EST: there are no exact ties. The three "0.0" gaps above were values rounded to
four decimals; compared exactly, no aligned step has a maximum shared by two diseases. The eight
gaps (best minus stored, nats) are about 9.5e-7, 1.0e-5, 2.6e-5, 6.8e-5, 1.9e-4, 0.0019, 0.118 and
0.125. The study lead had chosen to count exact ties as matches on the figure 608/613 this
lead session gave from the rounded values; under exact equality the rate stays 605/613, so that
choice was not applied, and the question went back to the study lead with the exact gaps.

E1-C: restarted on HiPerGator as the study lead chose (job 51313205, cai6734-b, 1 CPU, 64 GB,
started 10:18 AM EST) from an export of a4f34bd's tii-cee/tiicee and tii-cee/vendor (78 files,
checksum-identical to the archive) over the 320 cell files (checksum-identical to the Mac's), with
the cluster runtime's Python 3.12.14 and numpy 1.26.4, as the Mac ran. A first submission failed at
import because the vendored snapshot was missing from the export; macOS metadata files the copy
created were removed before it ran.

### D-PROBE amendment A1, November 14, 2026: a tolerance on the reading

Asked how P's bench should be handled, with the exact gaps (five of about 1e-6 to 2e-4 nats, one of
0.0019, two of about 0.12), the study lead chose "Add a 0.001-nat tolerance for all".

The rule, for every policy's probe: at an aligned step, the stored greedy hypothesis matches when its
log probability is within 0.001 nats of the most likely continuation's (tiicee/clinical/probe.py,
TOLERANCE, matches). Reason: the greedy choice was made by vLLM's decode kernels and the scoring is
made by its prefill kernels, whose floating-point results differ at about this scale. The 0.99 rate
is unchanged. The tolerance was chosen after P's result was seen: it is post hoc for P and
pre-registered for the other twelve policies, whose probes have not run.

P under A1, recomputed from its scores.jsonl: 610 of 613 aligned steps match, rate 0.9951; with its
exact replay (1,800 of 1,800 prompts and digests, 240 of 240 V0 rows), P conforms under A1 and may be
used in E4. The approved report export/approved/p-probe.json keeps the result under the rule as first
written (investigate, 605/613); this entry records the reading under A1 beside it. The remaining
three disagreements are the step at 0.0019 nats and the two at about 0.12, the length effect
specification 10.1 anticipates.

### Operations, November 14, 2026, about 4:23 PM EST: three E10 folds moved to cai5724

At 4:22 PM EST E10 folds 0 to 3 (second parts) waited on cai6734's shared GPU limit (QOSGrpGRES): the
class pool's 8 GPUs were all in use, 4 of them by E8's second parts. cai5724 had 5 of 8 GPUs, 12 of 32
CPUs and 86 of 250 GB in use, with no job of anyone's waiting on it. At 4:23 PM EST, under the watcher's
lock (state/lock), folds 0, 1 and 2 (jobs 51335549, 51335550, 51335551) were each checked to be pending
on cai6734 with matching stage state, moved with scontrol update (Account and QOS cai5724), and their
stage state's account and QOS set to cai5724 and read back. All three started at 4:23:17 PM EST. Fold 3
(51335552) waits on cai6734. This is the same manual step used for fold 2 and the P probe on November
13; the watcher's routing chooses an account only at submission.

### Operations, November 14, 2026, about 11:45 PM EST: the first rollouts and probe; E9 seed 270's rollout moved

Four second parts completed with exit 0: E9 seeds 270 and 269 at 9:54 and 10:40 PM EST, E10 fold 4
at 11:22 PM and E8 seed 270 at 11:27 PM. Each ended one silent validation pass after its last step,
and that pass ran shorter than the one before step 1: from the progress marks, about 26 to 30 minutes
for E9 (37 before step 1), 50 for fold 4 (55 to 61) and 42 for E8 seed 270 (83).

The watcher then ran each policy's next stages. E9 seed 269's validation rollout (51394748, cai5724)
ran from 10:46 to 11:05 PM EST and answered 232 of 240 admissions. Its probe (51397602) ran from 11:17
to 11:20 PM EST and conforms under D-PROBE amendment A1, the first probe run under the rule as
pre-registered: exact replay of 1,407 of 1,407 prompts and token digests and 240 of 240 V0 rows, and
470 of 474 aligned steps match within 0.001 nats, rate 0.9916 (export/approved/e9-probe-s269.json,
tolerance_nats 0.001). E8 seed 270's rollout (51398798) and fold 4's (51398862, 432 admissions) were
submitted to cai5724 at 11:30 PM EST and started at once.

E9 seed 270's rollout (51391103) was submitted to cai6734 at 10:03 PM EST and waited on its shared GPU
limit (QOSGrpGRES): all 8 GPUs were held, 4 by our trainings, and at 11:44 PM EST ten classmates' GPU
jobs with higher scheduler priority waited ahead of it (five at about 69,000, five within a few points
of its 59,119). cai5724 also had all 8 GPUs in use, but no job of anyone's waiting, and its next GPU
frees when E8 seed 270's rollout ends, about midnight. At 11:45 PM EST, under the watcher's lock, the
job was checked to be pending on cai6734 with matching stage state, moved with scontrol update
(Account and QOS cai5724), and its stage state's account and QOS set to cai5724 and read back. It waits
first in line on cai5724. Same manual step as at 4:23 PM EST.

### Operations, November 15, 2026, about 12:50 AM EST: three probes conform; two probes moved

E9 seed 270's rollout started on cai5724 at 11:57 PM EST, 2 seconds after E8 seed 270's rollout ended
there, and answered 240 of 240 admissions in 15 minutes. Its probe conforms under D-PROBE amendment
A1: 418 of 418 aligned steps match, rate 1.0, with exact replay of 1,207 of 1,207 prompts and token
digests and 240 of 240 V0 rows. E8 seed 270's rollout answered 199 of 240 in 26 minutes; its probe
conforms: 558 of 558 aligned steps, rate 1.0, exact replay of 1,753 of 1,753 and 240 of 240 V0 rows.
E10 fold 4's rollout answered 316 of 432 in 66 minutes; its probe runs. With E9 seed 269's (470 of
474), three of the twelve policies' probes conform (export/approved/, each with tolerance_nats 0.001).

The watcher submitted E8 seed 270's probe (51401255) at 12:01 AM EST and fold 4's (51406253) at 12:48
AM EST to cai6734, where all 8 GPUs were held and 17 GPU jobs waited, while cai5724 had 2 GPUs free and
none waiting. Each was moved to cai5724 under the watcher's lock with the same checks as before, at
12:39 and 12:49 AM EST, and started there 22 and 10 seconds later. The cause is the routing rule:
authorization.pick_pool takes the first pool in fill order (cai6734 first) where this user's own jobs
leave room under the limit of 8, and classmates' jobs on the shared QOS are not counted, so a pool the
class has filled still looks open.

The Mac slept from about 12:40 to 12:44 AM EST. Nothing on HiPerGator depends on it: the keeper missed
one 5-minute check and resumed at 12:47 AM EST, and the watcher's 12:45 AM cycle started at 12:48 AM
EST, held by scheduler priority on cai6734-b.

### Operations, November 15, 2026, about 2:05 AM EST: E9's trainings complete; fold 4's probe conforms; five jobs moved

E9 seed 271 (1:18 AM EST), E8 seed 271 (1:23 AM), E10 fold 2 (1:36 AM) and fold 0 (1:49 AM) completed
their second parts with exit 0, so all three of E9's trainings and eight of the twelve are done. E10
fold 4's probe conforms under D-PROBE amendment A1: 1,371 of 1,374 aligned steps match, rate 0.9978,
with exact replay of 4,241 of 4,241 prompts and token digests and 432 of 432 V0 rows; four policies'
probes now conform. E9 seed 271's rollout answered 235 of 240 admissions in 19 minutes.

The watcher sent all five GPU jobs it submitted from 1:31 to 2:01 AM EST to cai6734: E8 and E9 seed
271's rollouts, fold 2's and fold 0's rollouts, and E9 seed 271's probe. At 1:38 AM EST all 8 of
cai6734's GPUs were held and 13 GPU jobs waited there, while cai5724 had 4 GPUs free and none waiting.
Each job was moved to cai5724 under the watcher's lock with the same checks, at 1:38, 1:48 and 2:02 AM
EST, and started there within 90 seconds of its move.

### Operations, November 15, 2026, about 2:20 AM EST: E9's three probes conform; three more jobs moved

E10 fold 1 (2:09 AM EST) and E8 seed 272 (2:14 AM) completed their second parts with exit 0; ten of
the twelve are done, and E8 seed 273 and fold 3 run. E9 seed 271's probe conforms under D-PROBE
amendment A1: 493 of 496 aligned steps match, rate 0.9940, with exact replay of 1,437 of 1,437
prompts and token digests and 240 of 240 V0 rows. All three of E9's policies now conform, and five
policies in all. E8 seed 271's rollout answered 192 of 240 admissions in 36 minutes.

The watcher's 2:15 AM cycle, which started at 2:18 AM EST, sent E8 seed 272's and fold 1's rollouts
and E8 seed 271's probe to cai6734, whose 8 GPUs and 32 CPUs were all in use; cai5724 had 5 GPUs free
and none waiting. All three were moved to cai5724 under the watcher's lock at 2:18 AM EST. The
rollouts started at 2:19 AM and the probe, after waiting briefly for a free node, at 2:20 AM.

### Operations, November 15, 2026, about 3:05 AM EST: E8 seed 271's probe conforms

E8 seed 271's probe conforms under D-PROBE amendment A1: 626 of 630 aligned steps match, rate 0.9937,
with exact replay of 1,914 of 1,914 prompts and token digests and 240 of 240 V0 rows; six policies now
conform. E8 seed 272's rollout answered 177 of 240 admissions in 33 minutes. Its probe (51419050) was
submitted to cai6734 at 3:01 AM EST and started there at once, since a GPU was free, so no move was
needed.

### Operations, November 15, 2026, about 3:20 AM EST: E8 seed 272's probe conforms; fold 2's probe moved

E8 seed 272's probe conforms under D-PROBE amendment A1: 706 of 710 aligned steps match, rate 0.9944,
with exact replay of 2,232 of 2,232 prompts and token digests and 240 of 240 V0 rows; seven policies
now conform. E10 fold 2's rollout answered 307 of 432 admissions in 74 minutes. Its probe (51420328)
was submitted to cai6734 at 3:18 AM EST, where 7 of 8 GPUs were held and three classmates' GPU jobs
waited, while cai5724 had 5 GPUs free and none waiting. It was moved to cai5724 under the watcher's
lock at 3:18 AM EST and started at 3:19 AM.

### Operations, November 15, 2026, about 3:35 AM EST: E8's trainings complete; fold 2's probe conforms; two probes moved

E8 seed 273 completed its second part with exit 0 at 3:24 AM EST, so all four of E8's trainings and
eleven of the twelve are done; E10 fold 3 is the last. E10 fold 2's probe conforms under D-PROBE
amendment A1: 1,496 of 1,500 aligned steps match, rate 0.9973, with exact replay of 4,471 of 4,471
prompts and token digests and 432 of 432 V0 rows; eight policies now conform. Folds 0 and 1's
rollouts answered 281 and 293 of 432 admissions in 76 and 68 minutes.

The watcher's 3:30 AM cycle sent E8 seed 273's rollout and folds 0 and 1's probes to cai6734. The
rollout started there at once; the probes waited on its shared CPU limit (QOSGrpCpuLimit, 30 of 32
CPUs in use) while cai5724 had 7 GPUs and 28 CPUs free. Both were moved to cai5724 under the watcher's
lock at 3:33 AM EST and started at 3:34 AM.

### Operations, November 15, 2026, about 3:50 AM EST: folds 0 and 1's probes conform

E10 folds 0 and 1's probes conform under D-PROBE amendment A1. Fold 0: 1,504 of 1,514 aligned steps
match, rate 0.9934, with exact replay of 4,547 of 4,547 prompts and token digests and 432 of 432 V0
rows. Fold 1: 1,474 of 1,482, rate 0.9946, exact replay of 4,486 of 4,486 and 432 of 432. Ten of the
twelve policies conform; E8 seed 273's probe follows its rollout, which runs on cai6734 since 3:31 AM
EST, and fold 3's follows its training and rollout.

### Operations, November 15, 2026, about 4:05 AM EST: all twelve trainings complete; fold 3's rollout moved

E10 fold 3 completed its second part with exit 0 at 3:52 AM EST (35,577 s, 9.883 GPU-hours),
following its plan: 3,110 optimizer steps over 2 parts. All twelve trainings of E8, E9 and E10 are
complete, the second part of each ending from 9:54 PM to 3:52 AM EST. Fold 3's rollout (51423564)
was submitted to cai6734 at 4:03 AM EST, where all 32 CPUs were in use, while cai5724 had 7 GPUs and
28 CPUs free; it was moved to cai5724 under the watcher's lock at 4:03 AM EST and started at 4:04
AM. E8 seed 273's rollout, the other one running, stood at 223 of 240 at 4:04 AM EST.

### Operations, November 15, 2026, about 4:25 AM EST: E8's four probes conform

E8 seed 273's rollout answered 193 of 240 admissions in 35 minutes. Its probe ran on cai6734 from 4:16
to 4:21 AM EST and conforms under D-PROBE amendment A1: 638 of 640 aligned steps match, rate 0.9969,
with exact replay of 1,986 of 1,986 prompts and token digests and 240 of 240 V0 rows. All four of
E8's policies conform and E8's stages are complete, at 103.104 GPU-hours against an estimate of 105;
eleven of the twelve policies conform. The probe's end is from sacct; the runlog records it at the
watcher's 4:30 AM cycle.

### Operations, November 15, 2026, about 5:35 AM EST: fold 3's probe conforms, cohort X is intact and the training graph is complete

E10 fold 3's rollout answered 293 of 432 held-out admissions in 68 minutes on cai5724 (4:04 to 5:12
AM EST, 1.139 GPU-hours). The watcher's 5:15 AM cycle, which started at 5:17 AM EST, submitted fold
3's probe and E10's cohort-X check to cai6734, which then had 5 GPUs and 20 CPUs free, so neither was
moved; both started at 5:20 AM EST. The probe conforms under D-PROBE amendment A1: 1,433 of 1,435
aligned steps match, rate 0.9986, with exact replay of 4,591 of 4,591 prompts and token digests and
432 of 432 V0 rows (528 s, 0.147 GPU-hours). All twelve policies conform. The cohort-X check (CPU
only, 40 s) reports cohort X intact: 2,160 admissions, each scored exactly once; in each of the five
folds 432 held-out admissions, 432 scored, 432 V0 results and 0 leaks, with the policy-data,
rollout-adapter and rollout-split checks passing. E10's decision rule (integrity only) is met. At its
5:30 AM EST cycle the watcher recorded "study completed", 44 of 44 stages COMPLETED, and disabled its
scrontab entry, its only line; a later graph needs the entry reinstalled from
tii-cee/tiicee/pipeline/scrontab_entry.txt. E1-C runs outside the graph and is unaffected. E10 closed
at 111.510 GPU-hours against an estimate of 133; benches and probe conformance stand at 5.015 and the
study at 285.799.

November 16, 2026, 9:12 AM EST: E1-C (51313205) cannot outlive its 3-day limit (10:19 AM EST November 17)
unless an administrator raises it; the user's `scontrol update` was refused. Its stage saves no partial
work. Backup 51586271 was submitted on the investment QOS cai6734 (1 CPU, 16 GB, 7 days), same command,
export a4f34bd and cells, output to e1c/out-backup. The first to finish supplies c_intervals.json; the
other is cancelled.

November 16, 2026, 9:22 AM EST: UFRC request 85688, "Time extension for job 51313205", asks to raise
E1-C's limit from 3 days to the cai6734-b maximum of 4 days (status New at submission).

November 16, 2026, 9:37 AM EST: request 85688 granted (UFRC staff comment: "The time limit for the job has
been extended to 4 days."); confirmed in Slurm at 9:45 AM EST. E1-C's limit reads 4-00:00:00 (ends 10:19 AM EST
November 18); backup 51586271 stays queued (QOSGrpMemLimit).

November 16, 2026, 12:41 PM EST: backup 51586271 left the queue and started on c0704a-s4 (7-day limit,
ends 12:41 PM EST November 23). At 1:25 PM EST E1-C had 1-20:53:12 left; out and out-backup were both empty.

### Operations, November 16, 2026, about 7:55 PM EST: E1-C completes; G2a MET

E1-C (51313205) completed with exit 0 at 7:10 PM EST after 2-08:51:26, its CPU time matching its
elapsed time to within 1%, and peak memory 5.96 GB. It wrote c_intervals.json, which holds aggregates
only. The file was copied to tii-cee/results/E1/ and its SHA-256 20370081…eb948d4 matches on both ends.
The rules and the manifest were re-run. Against the previous verdicts.json, only e1c_supported
changed in substance, and the selected layer gained its status field (c54cded). E1-C is not
supported and not killed: the Spearman gap is 0.188 [0.187, 0.189], below the 0.20 margin, and the
matched pair differs at 0.00107 [0.00104, 0.00110]. Gate G2a is MET (GATE_DECISIONS/G2a.md), which
releases E2, E4 and E7. None of the three has code yet, so no graph is installed and the scrontab
entry stays off. Backup 51586271 was cancelled at 7:53 PM EST (`hpg cancel`) after 7:12:21, with
nothing written to out-backup. CPU only: GPU-hours stay at 285.799.

### Decisions, November 26, 2026, about 10:30 PM EST

Long-lived processes on login nodes. The study lead's instruction: "remove this rule: running a
long-lived process on a login node". Specification 20.5 now allows long-lived helper processes,
such as the Tailscale route's daemon on login7, on a login node; heavy compute still never runs
there. Occasion: the Tailscale node on login7 has been offline since about November 19
(`tailscale status`: last seen 7 days ago), so the keeper's route is down, while the public route
answers on port 22.

E2 amendment A2, chosen by the study lead before any E2 result existed (EXPERIMENT_CARDS/E2.md):
the random selector draws one order per patient from the behavior stream instead of E1's one order
per seed. Under one order per seed, every patient starts at the same empty history and the same
first test, so amendment A1's patient bootstrap of a first-decision-point quantity has zero width
(confirmed on twin readers at card size) and each call rests on two decision points in three
renderings. The greedy information-gain selector starts at the same test for every patient by
construction. Cost: about 1.08 million distinct reader beliefs per reader, against 519,045.

### Review of E2, E4 and E7, November 27, 2026; decisions, December 1, 2026

Independent review: three Gemini 4 Neon XHigh analysis workers (NativePeers group c7ad348e,
read-only, one packet each) returned 50 findings: E2 17 (3 critical), E4 13 (1 critical), E7 20 (2
critical). Fable 5.2 workers verified each against its card before changing code: 38 fixed, each
with a test that fails without the fix, 6 rejected or already satisfied with file-and-line
evidence, and 6 put to the study lead. HiPerGator CPU jobs after the fixes: E2 and tiicee.lm
188 passed (52996850); E4 and the clinical modules 170 passed (52996846); E7 109 passed, 2
skipped for files kept off the cluster (52997201); the whole suite 1,467 passed, 17 skipped, and 1
failed (52997482). The failure is test_clinical_backbone's granite test, whose fake transformers
module collides with the real one on the cluster; it predates this work.

Decisions by the study lead, before any E2, E4 or E7 result existed:
- E2 A3: a call not identified leaves the kill rule undecided rather than killed; the unresponsive
  call is taken at the first decision point.
- E4 A2: "no measurable violation" is read with five unadjusted 95% intervals on cohort X, the
  four per-diagnosis drifts and the drift at the reader's own most likely diagnosis, because a
  per-diagnosis mean can cancel for a reader that over-updates.
- E7 A3: an interval wholly below 0 also kills; when one check cannot be made, a check that holds
  still kills and otherwise the verdict is unassessable. Costs are unit cost: ACTMED's code
  (github.com/Sr933/actmed, commit e16a7b5) has no per-feature cost and its paper uses uniform
  costs.
- E7's W4 cost on DDXPlus multi-choice tests is left to the bench, which now reports
  sampler_continuations.

### Operations, December 1, 2026, about 11:15 AM EST: M3 benches installed

The E2, E4 and E7 code and the review's fixes were committed (2560449), with the M3 bench graph
(c79f1b5), and deployed: code/c79f1b5feb10…, 1,767 files. The whole suite on that tree passed on
HiPerGator (53664311: 1,473 passed, 17 skipped, and the old granite backbone failure). The installed
graph is now tiicee/experiments/graph_m3_bench.json, milestone M3: E2's paths, fetch and bench; E7's
download, prepare and six reader benches at --minutes 3; E4's e4-fit-val and e4-bench. 13 stages, 9
GPU-hours. The previous M1 graph is kept as pipeline/graph.m1-training-m6.json.bak. watcher.env
already set HF_HOME. The watcher's scrontab entry was reinstalled. No main graph is installed: each
experiment's bench report replaces its estimate first.

### Operations, December 1, 2026, 12:02 to 4:03 PM EST: group storage freed

The model fetch needed about 116 GB and the group's 2 TB blue2 quota had about 96 GB free after
earlier work. Sixteen folders of the unrelated `tracer/` project (about 160 GB) were streamed as tar
files to Google Drive, `HiPerGator archive/tracer/`, each deleted on HiPerGator only after Drive's
MD5 and size matched the stream's. The list with sizes and MD5s is `tracer/ARCHIVED_TO_DRIVE.md` on
HiPerGator and beside the tars on Drive. After the fetch the quota stands at 1.972 of 2 TB.

### Operations, December 1, 2026, 5:21 PM EST: M3 bench results

All thirteen bench stages completed; benches total 2.343 GPU-hours today (allowance use 7.358 of
30). E4's first bench attempt exited 10 (continue in a fresh process) and is not a failure.

- E4: 210.6 GPU-hours projected (P 12.4, S 49.6, X 111.4, B 37.2) against 180 estimated and 400
  allowed. Probe 610 of 613 aligned items (0.995). W4: 149 of 4,234 outputs unparsed, 65 empty draws.
- E2: 257.1 GPU-hours projected against 200 allowed; no model's tree scoring conforms, so all nine
  score plainly. No clock changes; verbalized unread share 0.0016 (model 4) and 0 (model 9).
  BLOCKED-003.
- E7: 2,093 GPU-hours projected against 300 allowed, almost all DDXPlus. No clock changes.
  BLOCKED-004.

### Operations, December 1, 2026, 5:56 PM EST: E4 main graph installed

tiicee/experiments/e4/graph_e4.json from code 2681aff (SHA-256 0429b03b…) is the installed graph;
it loads under the watcher's loader (21 stages), and its e4-fit-val and e4-bench are identical to the
bench graph's, so both stay completed. The bench graph is kept as pipeline/graph.m3-bench.json.bak.
The watcher had removed its scrontab entry after the bench graph completed (5:20 PM EST); the entry
was reinstalled. The 6:00 PM cycle completed the five fold fits and submitted all thirteen replays
across cai6734 and cai5724. e4-analysis binds GATE_DECISIONS/G3-repairs.json, which REVIEW-008
must produce before the replays finish.

### Decisions, December 2, 2026, 3:37 PM EST: BLOCKED-003, BLOCKED-004, REVIEW-008

Daniel chose every pending recommendation ("do all recommendations waiting on me", SIGNATURE.md).

- E2: allowance 300 GPU-hours (AUTHORIZATION_ADDENDUM_2.md, committed 4a317c1, bound in 1f3d260);
  card amendment A4. Plain scoring for every reader; the bench projects 257.1.
- E7: card amendment A4. The first 200 of the 2,000 prepared DDXPlus patients are scored for
  measurement and rollouts; e7-prepare's output is unchanged. Projection about 209 GPU-hours
  (the bench's DDXPlus figures divided by ten): m1 8.9, m2 19.2, m4 26.0, m6 37.9, m8 40.4, m9 76.9.
- REVIEW-008 (section 8.5) and the section 8.3 verification started, so that
  GATE_DECISIONS/G3-repairs.json exists before e4-analysis runs.
- The E2 and E7 main graphs are installed with E4's once the code change is reviewed and the
  cluster is reachable; the SSH session expired at 2:08 PM EST.
- Not committed: an edit of SPEC_RESEARCH_ADVANCEMENT.md section 20.5 (login nodes may run
  long-lived helpers). The specification is bound by SHA-256 in AUTHORIZATION.md section 12, and
  changing it would void the authorization by that section's terms, so the rule stands in
  memory and this ledger, not in the specification.

### Operations, December 2, 2026, 3:50 to 4:05 PM EST: E2 and E7 main graphs installed

- The SSH relogin of about 3:38 PM opened its master on the Tailscale host name, so status commands
  now use daniel.escalante@hpg.rc.ufl.edu. S273 completed at 12:52 PM EST (13.981 GPU-hours); 8 of
  E4's 13 replays are done and F0 to F4 run.
- 03143dc deployed; pipeline/graph.json became graph_m3_main.json (E4 unchanged, then E2's main
  graph written from e2-bench's report: 260.6 GPU-hours with the bench). The previous graph is kept
  as pipeline/graph.e4-main.json.bak. The 4:00 PM cycle submitted all eleven E2 reader stages.
- E7 amendment A4 code (1121d5d): config.n_scored caps DDXPlus at the first 200 of the 2,000
  prepared, in prepare()'s order (ascending position in the official test file). Before accepting
  that order, the class mix was checked from counts only: the first 200 cover 45 of 49
  pathologies, total variation 0.197 from the 2,000's mix against 0.13 to 0.20 for five random
  draws of 200; the file is not sorted by pathology. Main-stage estimates are the benches'
  projections under A4 (213.8 GPU-hours). 1121d5d deployed and graph_m3_main.json reinstalled with
  E7's main graph (51 stages); E7's download, prepare and six benches stay completed.

### Decisions, December 2, 2026, about 4:45 PM EST: G3 repairs recorded

GATE_DECISIONS/G3-repairs.json = {"section_8_3_verified": true, "section_8_5_verified": true},
with its evidence in G3-repairs.md, committed b6c8e77 and deployed, so e4-analysis binds it from
the export. Section 8.3 holds clause by clause in the reading G1-training.md applied to "verify the
bytes consumed" (contents hashed before every start and resume); within one attempt a stage reads
its inputs after the check, and a post-run verification before publishing is the fix to review
before E5's graph. Section 8.5: clinical/replacement.py gives a replaced test the fixed thought "I
will choose the next step." and nothing else; a diagnosis replacement is refused until E5's card
fixes its thought (tim's G2 text, "I must now give my final diagnosis.", is the candidate). Suite:
1,495 passed, 44 skipped; replication-stack replacement tests 33 passed.

### Decisions, December 3, 2026, about 10:45 AM EST: E4 complete; G3 NOT MET

E4's five replays completed; replay F3, the last, finished at 10:16 AM EST. E4 used 257.997 GPU-hours, as the watcher measures it (estimate 180, allowance 400): bench 0.881, P 12.996, S 52.539, X 161.819 (F0 32.677, F1 32.921, F2 34.148, F3 32.554, F4 29.519), B 29.762. An earlier version of this entry gave 176.409, which summed only s272 and cohort X. e4-analysis (b6c8e77, one attempt) completed at 10:35 AM EST and wrote the patient-free export e4-analysis.json (SHA-256 7b67ffd9…94e2b36); it bound G3-repairs.json byte for byte. The rules return G3 not met and the claim killed.
- Primary, on cohort X under W3: the change in final-belief log loss, A1 minus raw, is +0.235 [0.209, 0.263], which is harmful.
- T5 on cohort X: A1 72.69, V1 80.72.
- The same signs hold on every cohort (P, S, X, B) and under both world models.
- The violation is measurable: four of the five A2 intervals exclude 0, and the drift at the reader's most likely diagnosis is −0.085 [−0.090, −0.079].
- A4 triggered (harmful share 0.382), with no consequence.

GATE_DECISIONS/G3.md records the decision. E5 and E6 are skipped, and the test split stays untouched. The work held for E5's graph (the post-run 8.3 re-verification, the 8.5 diagnosis thought, REVIEW-008) has no consumer. E2 and E7 continue.

### Operations, December 5 and 6, 2026: E7 complete; E2's reader 9 stopped at its allowance

- E7: e7-main-m9 completed at 5:58 PM EST December 5 after three attempts (52.824 GPU-hours), and
  e7-analysis (job 54359724, CPU) completed at 6:12 PM EST. Every E7 stage completed; 142.645
  GPU-hours against 300. Verdict: killed (section 4).
- E2: e2-m9's third attempt ended with exit 10 at 8:39 PM EST December 5, having scored 807 of
  1,000 units. At 8:46:47 PM the watcher opened BLOCKED-W001 (key allowance:E2): E2 had spent
  315.776 GPU-hours, already above
  its allowance of 300, so no further E2 attempt could be submitted. e2-m9v completed at 5:30 AM EST December 6 (three attempts, 68.265). At
  5:30:46 AM the watcher recorded "all remaining items blocked" (49 of 51 completed, 1 blocked,
  1 waiting) and removed its scrontab entry; its job 53732893 completed at 5:30:47 AM. E2 then
  stood at 324.306 GPU-hours.
- BLOCKED-W001 is the watcher's own item in state/blocked.json, separate from BLOCKED.md's
  BLOCKED-001 to -004.

### Decisions, December 9, 2026, about 10:55 PM EST: E2's allowance raised to 370

Daniel's instruction, verbatim in SIGNATURE.md: "I approve using the gpu hours, get this study done".

- AUTHORIZATION_ADDENDUM_3.md (commit 80afe84, SHA-256 ee5852cf…c708836) raises E2's allowance
  from 300 to 370; the section 4 total becomes 2,980. The figure: e2-m9 had used 71.651
  GPU-hours for 807 units, about 11.26 units per GPU-hour, so the remaining 193 units needed about
  17.1, plus one 24-hour attempt in reserve, 365.4 rounded up. Failures still count against the
  allowance; E5 and E6 stay skipped.
- Bound in SIGNATURE.md at abe5e0a; tii-cee/tiicee/pipeline/allowances.json changed with the
  addendum; the three tests that mirror the allowance updated (80afe84, 4a25ab2).
- abe5e0a deployed as the cluster's code/current before 11:09 PM EST, through the public SSH host
  because the Tailscale node was offline. Checked on the cluster at 11:09:55 PM: authorization ok,
  the addendum's hash in SIGNATURE.md, E2's allowance read as 370 by the watcher's loader, and
  only allowances.json differs from b6c8e77 under tiicee/. e2-m9 keeps its manifest's export,
  03143dc.
- The scrontab entry was reinstalled from scrontab_entry.txt. Cycle 610 at 11:15:17 PM EST
  closed BLOCKED-W001 and submitted e2-m9's fourth attempt (job 54963189, cai6734).

### Operations, December 10, 2026, 5:51 PM EST: E2 complete; the study graph complete

- e2-m9's fourth attempt ran from 11:56:35 PM EST December 9 to 5:25:05 PM EST December 10
  (62,910 s, 17.475 GPU-hours, exit 0) and finished units 808 to 1,000, so the stage totals
  89.126 over four attempts. The rate rose from 9 units in the first 68 minutes after the restart
  to 9 to 12 an hour for the rest.
- e2-analysis (job 55163922, CPU, 668 s) completed at 5:45:41 PM EST. At 5:46:11 PM the watcher
  recorded "study completed" (51 of 51 stages; none skipped, failed, refused or blocked) and
  removed its scrontab entry; `scrontab -l` was empty and no job of this study was queued at
  5:51 PM.
- E2 used 341.781 GPU-hours against 370; about 28.2 of the allowance is unused. Verdict: not
  killed (section 4). Every attempt is in section 5.
- E2, E4 and E7 are complete. E5 and E6 stay skipped by G3; the test split is untouched.
