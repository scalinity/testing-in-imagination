# BLOCKED items, study TII-CEE-1

Each item is something only Daniel can resolve. Each names what waits on it, the exact one-step
request, and the pre-registered path taken meanwhile. An item is closed by recording its
resolution here with the date; it is never deleted.

## BLOCKED-001: sign the compute addendum (opened November 13, 2026)

- What waits: GPU jobs on account `cai5724` and CPU jobs on the burst and CPU QOS of `cai5720`,
  `cai5724` and `cai5731`. Nothing else waits; every experiment can run on the `cai6734`
  allocation alone, only more slowly (8 GPUs at once instead of 16).
- Why it is blocked: Daniel's instruction of November 13, 2026 ("You can use any compute
  available on HiPerGator") widens AUTHORIZATION.md section 3, which lists `cai5724` as not
  authorized. The agent cannot extend that file, and the watcher and later sessions check only
  signed, hashed files, so the instruction is drafted as
  `reports/research-advancement/AUTHORIZATION_ADDENDUM_1.md` for signature.
- Request, one step: paste this paragraph in the session, or add it yourself to SIGNATURE.md:

  > I, Daniel Escalante, have reviewed and authorize AUTHORIZATION_ADDENDUM_1.md at reports/research-advancement/AUTHORIZATION_ADDENDUM_1.md, commit c5902ea4eb2e7d739bf73b83366e877f05dd32f2, SHA-256 f59cd6fa638d00b2d1bc9bdc4848ba9ae412f9abecb7cdfcfa83cb4475e05658. Record this paragraph verbatim in SIGNATURE.md as my signature, commit it, and bind the addendum's hash into every manifest.

- Meanwhile: every job runs on `cai6734` and `cai6734-b` as AUTHORIZATION.md section 3 states.
- Status: CLOSED November 13, 2026, 2:55 AM EST. Daniel confirmed the instruction directly in the
  session; both statements are recorded verbatim in SIGNATURE.md and bound to the addendum's
  SHA-256. GPU work may use 16 GPUs at once, 8 on each of `cai6734` and `cai5724`.

## BLOCKED-003: E2's measured cost exceeds its allowance (opened December 1, 2026)

- What waits: E2's main runs, all nine readers. Nothing else waits.
- Why it is blocked: the bench (job 53713552, 0.492 GPU-hours) projects 257.1 GPU-hours against
  an allowance of 200 (estimate 90): 194.5 for the logit readout of models 1 to 9 and 62.7 for the
  verbalized readout of models 4 and 9. No model's tree scoring conforms to its plain scoring
  (mean gap 0.053 to 0.140 nats against 0.05; largest gap 0.26 to 1.89 against 0.5), so every
  model is scored on the plain path, which is the reference and the slower one. AUTHORIZATION.md
  section 4 forbids a submission that would exceed the allowance. The bench's other checks pass:
  no clock changes on any model; unread share 0.0016 for model 4 and 0 for model 9.
- Choices:
  1. Raise E2's allowance to 300 GPU-hours and run as benched (plain scoring throughout).
     Recommended: the measurement is unchanged, and E4's projection of 210.6 against 400 leaves
     the study total well inside 2,810.
  2. Drop the verbalized readout of models 4 and 9: 194.5 GPU-hours, inside 200 with 5.5 to spare,
     which a single failed job could consume. Loses E2's logit-versus-verbalized comparison.
  3. Loosen the tree tolerance so tree scoring is used. Not recommended: the tree path moves
     beliefs by up to 0.27 in total variation (model 2), which would enter every reading.
- Status: CLOSED December 2, 2026, 3:37 PM EST. Daniel chose choice 1 ("do all recommendations
  waiting on me", SIGNATURE.md). E2's allowance is 300 GPU-hours under AUTHORIZATION_ADDENDUM_2.md;
  E2 card amendment A4 records it. E2 runs as benched.

## BLOCKED-004: E7's measured cost exceeds its allowance (opened December 1, 2026)

- What waits: E7's main runs, all six readers. Nothing else waits.
- Why it is blocked: the six benches (1.000 GPU-hours together) project 2,093 GPU-hours against an
  allowance of 300 (estimate 150). DDXPlus is almost all of it, because the reader-as-sampler
  pairing scores every option of every remaining evidence question at every state: about 87,000
  to 118,000 continuation tokens per state against about 400 to 530 for HCV or CKD, which cost
  under 0.2 GPU-hours per reader together.

  | Reader | DDXPlus measurement | DDXPlus rollouts | Total |
  |---|---|---|---|
  | m1 SmolLM2-1.7B | 29.6 | 59.3 | 89.0 |
  | m2 granite-3.3-2b | 45.8 | 146.4 | 192.4 |
  | m4 OLMo-2-7B | 60.4 | 199.6 | 260.1 |
  | m6 granite-3.3-8b | 86.2 | 292.8 | 379.1 |
  | m8 phi-4 | 92.0 | 311.8 | 404.1 |
  | m9 OLMo-2-32B | 171.0 | 597.4 | 768.6 |
  | Total | 485.0 | 1,607.3 | 2,093.3 |

  Rollouts of m2 to m9 completed no patient in the bench and use the bound of 28 states per
  patient; m1's completed patient used 19, so those rollout figures may be about a third high.
  No model changed clocks.
- Choices (each an amendment to the E7 card):
  1. Score 200 of the 2,000 sampled DDXPlus patients (the first 200 of the seed-0 sample), for
     measurement and rollouts: about 210 GPU-hours. Recommended: DDXPlus then has as many patients
     as HCV (184) and CKD (120), the decision rule bootstraps datasets before patients, and every
     cell and baseline is kept.
  2. Measurement only on DDXPlus, rollouts kept on HCV and CKD: about 486 GPU-hours. Over the
     allowance alone; fits with 1,000 patients (about 243).
  3. Drop reader 9: about 1,325 GPU-hours. Over the allowance alone.
  4. Raise the allowance to cover the full design (about 1,500 to 2,100 GPU-hours). Not
     recommended: it would take most of the study's remaining 2,810.
  5. Sample the outcome options instead of enumerating them: needs new code and its review.
- Status: CLOSED December 2, 2026, 3:37 PM EST. Daniel chose choice 1 ("do all recommendations
  waiting on me", SIGNATURE.md). E7 card amendment A4: the first 200 of the 2,000 sampled DDXPlus
  patients are scored, about 210 GPU-hours within the allowance of 300.

# Accepted gaps

Limits Daniel has accepted for the study. Nothing waits on them and they are not requests; each is
stated in the paper as a limitation.

## BLOCKED-002: no independent credentialed cohort for E11 (opened November 13, 2026)

- What waits: E11 only (audit and replay on an independent clinical cohort, specification 12).
- Why it is blocked: AUTHORIZATION.md section 7 lists no other credentialed cohort, and launch
  check 7.4f found only `mimic-iv-ext-cdm` among the dataset directories in approved private
  storage (names only were read). The agent never requests or acquires credentialed data.
- Request, one step: if you hold credentialed access to another diagnostic cohort that already sits
  in approved private storage on HiPerGator, add it in a new authorization naming the dataset,
  version, path and its data use agreement. E11 would then run audit and replay only, with its card
  frozen before any access. If you hold none, no action is needed; the paper states the gap.
- Meanwhile: E7 (four public complete-record datasets) and the E2 reader panel are the study's
  evidence beyond its own agent and environment, as specification 12 states; they are breadth, not
  clinical validation.
- Status: ACCEPTED GAP, closed November 13, 2026. Accepted by Daniel on November 13, 2026: he holds
  no access to another credentialed diagnostic cohort and will not acquire one. E11 does not run;
  the paper states the missing independent cohort as a limitation, as specification 12 describes.
  Nothing waits on this item.
