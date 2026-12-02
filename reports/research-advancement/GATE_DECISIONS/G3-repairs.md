# G3 repairs: specification sections 8.3 and 8.5

Recorded December 2, 2026 by the lead session. G3-repairs.json is the record e4-analysis binds
(tiicee/experiments/e4/rules.py, REPAIRS). Gate G3 itself is decided by e4-analysis from E4's rule
and this record. The evidence is the code and tests at the commit that adds this file, written by a
worker and checked by the lead session: the whole tii-cee suite passed (1,495 passed, 44 skipped)
and the replacement tests that need the replication's packages passed on its environment (33).

## Section 8.3, preflight and artifact binding (REVIEW-003): verified

Clause by clause, with new tests in tii-cee/tests/test_pipeline_preflight.py (10 tests, 21 cases)
beside the existing manifest and watcher tests. No pipeline behaviour was changed.

| Clause | Verdict |
|---|---|
| One shared preflight at scheduling and at execution | Met. The watcher binds (manifest.ensure) and the job verifies (manifest.verify) with the same authorization, stage description, bound digests and code identity. |
| Manifest before the first episode or step; immutable | Met. Written before sbatch and verified before the stage is entered; written once, read-only, an edit is a refusal. |
| Each bound item | Met for E4: adapters, fits (retrieval index, references, budget tables), probe outputs, the card, code export with its submodule pin, and AUTHORIZATION.md's SHA-256. E4 has no availability-model or calibration artifact; an E5 graph must bind its calibration parameters. |
| Verify the bytes consumed | Met in the reading G1-training.md already applied: every bound input's contents are hashed before every start and resume. |
| Verified again on every resume | Met, including the exit-10 continue path. |
| A mismatch is a refusal, never retried, never a new test key | Met. |

Limit of the clause (d) reading, stated rather than hidden. A stage opens its bound files itself
after the check, so a file replaced during one attempt would be read unverified for that attempt;
the next start or resume refuses it. The worker demonstrated this with a throwaway stage. Bound
inputs are read-only outputs of completed stages, so only a hand edit could open the window. The
smallest fix, verifying once more after the stage returns and before it publishes, is left for
review before E5's graph is installed, together with one hand-rebinding path (a manifest removed by
hand lets an interrupted normal stage finish under two manifests; a test stage is refused).

## Section 8.5, trajectory consistency (REVIEW-008): verified for replaced tests

tii-cee/tiicee/clinical/replacement.py: replace_action gives a replaced test the fixed thought "I
will choose the next step." and no other (cdm-extension/daniel-escalante/SPEC.md section 3.3 step 6;
the content specification REVIEW-008 cites). layered_class asks the layer before the environment
reads each turn. tim is not edited. tests/test_clinical_replacement.py checks the assembled text,
token mask, completion ids and next prompt against a turn the policy would have written itself, the
limits under which a replacement is made or refused, and that with no layer firing every episode is
byte-identical to the unlayered one (ten scripted behaviours, digests from 2681aff, and tim's V0
capture of 24 admissions and 272 generations, digest 98a42707…).

For E5, before its arms run:
- A replacement that gives a diagnosis is refused, not guessed. tim's specification gives its forced
  diagnosis (G2) the thought "I must now give my final diagnosis."; if E5's commit is written into
  the trajectory, that text is adopted on E5's card first.
- Replacing arms must go through this module; nothing can enforce that on code not yet written.
- Everything ran on the mock tokenizer; a replaced turn under the real tokenizer on a GPU has not run.
