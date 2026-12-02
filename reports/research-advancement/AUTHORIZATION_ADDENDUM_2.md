# AUTHORIZATION ADDENDUM 2 for study TII-CEE-1: E2's GPU allowance

Written December 2, 2026 by the executing agent from Daniel Escalante's instruction of the same
day, recorded verbatim in SIGNATURE.md. It authorizes nothing until SIGNATURE.md binds that
instruction to this file's SHA-256 and the commit that contains it, as AUTHORIZATION.md section 12
describes. Once hashed it is never edited; a change needs a new addendum.

## 1. What it changes

One row of AUTHORIZATION.md section 4: E2's allowance rises from 200 to 300 GPU-hours. E2's estimate
stays 90 as written; the bench replaced it with a projection of 257.1. Every other allowance, and
every other section, stays as written. AUTHORIZATION.md itself is not edited and keeps its own hash.

| Experiment | Estimate (GPU-hours) | Allowance before | Allowance now |
|---|---|---|---|
| E2 reader panel on twin text | 90 | 200 | 300 |
| Total of section 4 | 1,333 | 2,810 | 2,910 |

## 2. Why

The E2 bench (job 53713552, 0.492 GPU-hours) projects 257.1 GPU-hours: 194.5 for the logit readout
of models 1 to 9 and 62.7 for the verbalized readout of models 4 and 9. No model's tree scoring
conforms to its plain scoring within the card's tolerance, so every model is scored on the plain
path, which is the reference. The measurement is unchanged by this addendum. BLOCKED-003 records the
numbers and the two choices not taken.

## 3. What stays fixed

- The rule of section 4: if the next E2 submission would exceed 300 GPU-hours, nothing more is
  submitted for E2 and a BLOCKED item is raised with the numbers.
- Failed jobs and retries count against the allowance.
- Projected spend for the measurement tier, from the benches and E4's replays so far: E2 about 257,
  E4 about 175 to 211, E7 about 210 (card amendment A4). The study's spend stays within the
  original total of 2,810.
