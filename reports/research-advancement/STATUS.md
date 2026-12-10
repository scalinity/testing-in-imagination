# STATUS, study TII-CEE-1

Updated December 10, 2026, about 6:00 PM EST. Times are US Eastern.

## 1. Where the study is

- The study graph is complete. At 5:46:11 PM EST December 10 the watcher recorded "study completed"
  (51 of 51 stages; none skipped, failed, refused or blocked) and removed its scrontab entry. At
  5:51 PM no job of this study was queued or running and `scrontab -l` was empty.
- Milestones: M0 CLOSED (MILESTONES/M0.md). M1 and M2: no closure record; open in them are E3
  (PLANNED, waits on the REVIEW-001 repair and G1) and E8 and E9's per-seed validation T5 of V0 and
  V1 (not tabulated). M3, the measurement tier: E2, E4 and E7 all COMPLETED; no closure record is
  written. M4 and M5 NOT STARTED.
- Gates: G0 MET; G_resume MET; G2a MET; G2b MET; G2c NOT MET (CEE-Scale stays in the twin; charts get
  projection only, stateful track); G3 NOT MET (GATE_DECISIONS/G3.md, December 3, 2026), so E5 and
  E6 are skipped and the test split is untouched.
- Experiments:
  - E0 COMPLETED, PASS. E1 COMPLETED at a4f34bd (E1-C not supported, not killed).
  - E2 COMPLETED December 10, 5:45 PM EST: claim not killed. All eleven reader readouts are
    distinguishable from R0; the scale call is not identified for any reader; drift under W0 in 9
    of 11 readouts and under W4 in 9 of 11; m5 unresponsive under W4. 341.781 GPU-hours against
    370 (export/approved/E2/verdicts.json, SHA-256 e823f44f…de2005).
  - E4 COMPLETED December 3, 10:35 AM EST: claim killed, G3 NOT MET. Primary +0.235 [0.209, 0.263]
    (harmful); A1's T5 72.69 against V1's 80.72. 257.997 GPU-hours against 400.
  - E7 COMPLETED December 5, 6:12 PM EST: claim killed. Rank correlation −0.115 [−0.820, 0.574];
    sign agreement 13 of 36 cells. 142.645 GPU-hours against 300
    (export/approved/E7/verdict.json, SHA-256 a88703d6…ab36b8).
  - E8, E9 and E10 COMPLETED (November 15). E10's decision rule is met; cohort X intact.
  - E3 PLANNED. E5 and E6 SKIPPED BY GATE G3. E11 SKIPPED (accepted gap).
  - RESEARCH_LEDGER.md section 4 has every experiment's row; section 5 every attempt.
- BLOCKED items (BLOCKED.md): BLOCKED-001, BLOCKED-003 and BLOCKED-004 CLOSED. BLOCKED-002 CLOSED
  as an accepted gap: no independent cohort, so E11 does not run. None is open.
- Watcher item BLOCKED-W001 (state/blocked.json on HiPerGator, key allowance:E2; separate from
  BLOCKED.md): opened 8:46:47 PM EST December 5, when E2 had spent 315.776 GPU-hours against 300;
  CLOSED 11:15:17 PM EST December 9 under AUTHORIZATION_ADDENDUM_3.md (allowance 370).
- Next executable actions: none is started by this close-out. The open items are listed under
  Milestones above.

## 2. Authorization

- AUTHORIZATION.md SHA-256 72ccc89c…21ae equals the value quoted in SIGNATURE.md (commit b1a3614).
  Valid until March 31, 2027.
- AUTHORIZATION_ADDENDUM_1.md (SHA-256 f59cd6fa…5658, commit c5902ea): authorized by Daniel's
  direct statements of November 13, 2026, recorded verbatim in SIGNATURE.md (commit 7a5b3c1). GPU
  jobs may use accounts cai6734 and cai5724, 16 GPUs at once; CPU jobs the burst and CPU QOS the
  addendum lists. Every GPU job stays on one RTX PRO 6000.
- AUTHORIZATION_ADDENDUM_2.md (SHA-256 089373b9…5750b6, commit 4a317c1, bound in 1f3d260): E2's
  allowance 300 GPU-hours, chosen December 2, 2026.
- AUTHORIZATION_ADDENDUM_3.md (SHA-256 ee5852cf…c708836, commit 80afe84, bound in SIGNATURE.md at
  abe5e0a): E2's allowance 370 GPU-hours and section 4's total 2,980, from Daniel's instruction of
  December 9, 2026, about 10:55 PM EST, recorded verbatim. abe5e0a is the cluster's code/current.

## 3. Setup items from the launch prompt

1. Connection keeper: installed November 13, 2026 at 2:45 AM EST, following KEEPER_INSTALL.md's
   section for an existing master. A master for daniel.escalante@hpg.rc.ufl.edu was already
   running, so none was started. The existing `Host hpg.rc.ufl.edu` entry in ~/.ssh/config was
   kept with its ControlPath; only `ServerAliveCountMax 5` and `TCPKeepAlive yes` were added
   (backup at ~/.ssh/config.bak-tii-20261113). keeper.conf sets TII_HPG_HOST to
   daniel.escalante@hpg.rc.ufl.edu and TII_REMOTE_EVENTS to
   /blue/cai6734/daniel.escalante/private/tii-cee-1/state/events.tsv. Both plists passed
   `plutil -lint`; both launch agents are bootstrapped; the first keeper cycle logged "ok";
   caffeinate is running. If the session drops, the one command to run is `sshhiper` (or
   `ssh -fN daniel.escalante@hpg.rc.ufl.edu`).
2. Compute fields of AUTHORIZATION.md section 3, checked read-only at about 2:46 AM EST:

   | Field | Recorded value | Live value | Result |
   |---|---|---|---|
   | Slurm account | cai6734 | association cai6734 with QOS cai6734, cai6734-b | Match |
   | GPU QOS | cai6734: 8 GPUs, 32 CPUs, 250 GB | cpu=32, gres/gpu=8, mem=250G; MaxWall 31 days | Match |
   | CPU QOS | cai6734-b: CPUs and memory, no GPUs | cpu=288, gres/gpu=0, mem=2250G; MaxWall 4 days | Match |
   | GPU partition | hpg-rtx6000, gpu:rtx_pro_6000 | hpg-rtx6000 up, 45 nodes of 8 × rtx_pro_6000; partition MaxTime 14 days | Match |
   | Most GPUs at once | 8 | QOS gres/gpu=8 (16 with the addendum's cai5724) | Match |
   | Private data location | …/private/mimic-iv-ext-cdm/1.1/ | present (existence only; not listed) | Match |
   | Study storage root | …/private/tii-cee-1 | absent, then created with owner-only mode drwx--S--- | Created |
   | Model cache | HF_HOME from the private .env, pattern /blue/<group>/<user>/cache/hf | /blue/cai6734/daniel.escalante/cache/hf; Nemotron at revision 54641c16…e153fc7 present | Match |

   Free space on /blue/cai6734: 746 GB of 2.0 TB, shared by the class.
3. Model access: `hf auth whoami` reports no Hugging Face login, and no token file exists (checked
   by existence only; no token was read). None of the nine panel models has a shared copy under
   /data/ai/models; the READMEs there list CLIP, NLP checkpoints (Megatron, UF models, GatorTron,
   Llama, LLaVA-Med, Meditron), NVIDIA NGC models and protein-folding models. All nine panel models
   are ungated per AUTHORIZATION.md section 5, so no login is needed to download them.

## 4. DEFAULT items (specification 2.7)

| # | Decision in force | Status |
|---|---|---|
| D1 | Course checkpoint Friday, December 4, 2026 | Confirmed |
| D2 | GPU-hours unconstrained November 13 to about December 13, 2026, at least 8 GPUs at once | Confirmed; 16 at once with the addendum |
| D3 | Jobs at most 24 hours, split into resumable parts | Confirmed |
| D4 | Account cai6734, GPU QOS cai6734, CPU QOS cai6734-b, partition hpg-rtx6000, study root …/tii-cee-1 | Verified live November 13, 2026 (section 3) |
| D5 | Whether logged trajectories store full prompts | Answered (7.4a): no prompts stored; the primary policy's validation rollout is regenerated once with prompt logging, accepted at ≥ 99% answer agreement |
| D6 | E6 is the one additional, disclosed use of the 240 test admissions | Confirmed (stricter) |
| D7 | Reader panel of nine ungated US-origin models; second backbone granite-3.3-8b-instruct | Confirmed |
| D8 | Public datasets downloadable from official sources | Confirmed; CKD, HCV, DDXPlus are CC BY 4.0; Pima excluded, license unverifiable (E7 amendment A1) |
| D9 | No other credentialed cohort; E11 blocked | Confirmed; accepted as a gap by Daniel November 13, 2026: E11 skipped, not run (BLOCKED-002) |
| D10 | No push | Confirmed |
| D11 | PhysioNet Credentialed Health Data Use Agreement 1.5.0 | Confirmed; DATA_USE_CHECK.md: F1 and F2 pass |
| D12 | ICML 2027 target | The 2027 call is published (7.4g); its rules replace the assumed 2026 ones |
| D13 | 15-minute watcher cycle and held SSH session within UF policy as documented | Re-read (7.4c); the daemon-server page is gone (404), so the fallback is unconfirmed; the live no-op cycle settles whether scrontab can call Slurm |
| D14 | Method plus mechanism framing | Confirmed |
| D15 | AUTHORIZATION.md valid until March 31, 2027 | Confirmed |

## 5. Running and queued jobs

None at 5:51 PM EST December 10. The last two jobs were e2-m9's fourth attempt (54963189, completed
5:25 PM EST, exit 0) and e2-analysis (55163922, completed 5:45 PM EST, exit 0). The watcher's
scrontab entry is removed, as it removes itself when the graph completes.

Every attempt: RESEARCH_LEDGER.md section 5.

## 6. GPU-hours by experiment

Measured from the watcher's stage records and sacct. Training graph at 5:30 AM EST November 15; E4 at
10:35 AM EST December 3; E2 and E7 at 5:51 PM EST December 10. Every stage of both graphs has ended.

| Experiment | Spent | Of which | Estimate | Allowance |
|---|---|---|---|---|
| Benches and probe conformance (training graph) | 5.015 | p-rollout-val 0.372; Nemotron bench 3.335 over five attempts; probes: P 0.081, E9 seeds 269 to 271 0.055, 0.050 and 0.056, E8 seeds 270 to 273 0.076, 0.083, 0.090 and 0.084, E10 folds 4, 2, 0, 1 and 3 0.141, 0.148, 0.147, 0.146 and 0.147 | 10 | 30 |
| E8 | 103.104 | four first parts 57.392; four second parts 43.534; four rollouts 2.168; eight import failures 0.010 | 105 | 210 |
| E9 | 66.171 | Granite bench 2.306; three first parts 36.146; three second parts 26.841; three rollouts 0.870; six import failures 0.008 | 120 | 300 |
| E10 | 111.510 | five first parts 56.825; five second parts 47.903; five rollouts 5.887; cohort-X check 0 (CPU only); fold 2's cancelled attempt 0.884; ten import failures 0.011 | 133 | 270 |
| E4 | 257.997 | bench 0.881; P 12.996; S 52.539; X 161.819; B 29.762 | 180 | 400 |
| E2 | 341.781 | bench 0.492; m1 5.076; m2 9.104; m3 9.998; m4 20.416; m4v 16.949; m5 18.696; m6 27.850; m7 39.403; m8 36.407; m9 89.126 (four attempts); m9v 68.265 (three attempts); paths, fetch and analysis 0 (CPU) | 90 | 370 |
| E7 | 142.645 | six benches 0.970; m1 9.402; m2 12.138; m4 14.459; m6 23.103; m8 29.748 (two attempts); m9 52.824 (three attempts); download, prepare and analysis 0 (CPU) | 150 | 300 |
| Total | 1,028.222 | | | |

The M3 benches (E2 0.492, E4 0.881, E7 0.970) are counted in their experiments' rows, where the
watcher charges them; the December 1 ledger entry also reported them against the benches allowance.
The total counts them once. Exit-10 continuations count in full. Queue time is not counted:
attempts waiting on the class memory limit queued 13 h 47 min 15 s (E2) and 8 h 52 min 53 s (E7),
recorded separately in RESEARCH_LEDGER.md section 5. Estimates and allowances: AUTHORIZATION.md
section 4 as changed by Addenda 2 and 3.
