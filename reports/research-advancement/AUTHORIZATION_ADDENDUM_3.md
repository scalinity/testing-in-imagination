# AUTHORIZATION ADDENDUM 3 for study TII-CEE-1: E2's GPU allowance to finish reader 9

Written December 9, 2026 by the executing agent from Daniel Escalante's instruction of the same
day, recorded verbatim in SIGNATURE.md. It authorizes nothing until SIGNATURE.md binds that
instruction to this file's SHA-256 and the commit that contains it, as AUTHORIZATION.md section 12
describes. Once hashed it is never edited; a change needs a new addendum.

## 1. What it changes

One row of AUTHORIZATION.md section 4, as AUTHORIZATION_ADDENDUM_2.md left it: E2's allowance rises
from 300 to 370 GPU-hours. E2's estimate stays 90 as written. Every other allowance, and every
other section, stays as written. AUTHORIZATION.md and AUTHORIZATION_ADDENDUM_2.md are not edited
and keep their hashes.

| Experiment | Estimate (GPU-hours) | Allowance before | Allowance now |
|---|---|---|---|
| E2 reader panel on twin text | 90 | 300 | 370 |
| Total of section 4 | 1,333 | 2,910 | 2,980 |

## 2. Why

On December 5, 2026 at 8:46 PM EST the watcher raised BLOCKED-W001 (key allowance:E2, stage
e2-m9): stage e2-m9, reader 9's logit readout, had ended its third 24-hour attempt (job 54279057,
exit 10, a planned checkpoint) and E2's spend had passed 300. e2-m9v, already running, completed
after it. E2's analysis depends on e2-m9 and has not run.

Measured from the watcher's stage files at 11:04 PM EST on December 9, 2026:

- E2 spent 324.306111 GPU-hours; nothing is running.
- e2-m9 used 71.651111 GPU-hours over three attempts and scored 807 of 1,000 cases
  (state/progress/e2-m9.json), about 11.26 cases per GPU-hour.
- The 193 remaining cases project to about 17.1 GPU-hours at that rate, within one 24-hour job.

The allowance is 324.3 spent plus 17.1 projected plus one further full 24-hour attempt, since failed
jobs and retries count against it (AUTHORIZATION.md section 4): 365.4, rounded up to 370.
e2-analysis is a CPU stage and uses no GPU-hours.

## 3. What stays fixed

- The rule of section 4: if the next E2 submission would exceed 370 GPU-hours, nothing more is
  submitted for E2 and a BLOCKED item is raised with the numbers.
- Failed jobs and retries count against the allowance.
- No other experiment runs or changes. E5 and E6 stay skipped by gate G3 (GATE_DECISIONS/G3.md);
  their allowances of 800 and 300 are unspent. The study's spend stays far inside its total.
