# E2: the language-model reader panel on twin text

Collection, analysis, decision rules and pipeline stages for
`reports/research-advancement/EXPERIMENT_CARDS/E2.md`, which is frozen and authoritative, with its
amendments A1 (RESEARCH_LEDGER.md, "D-REGIME decisions") and A2 (the random selector's order is drawn
per patient). This file says how the code reads the card
where the card leaves a choice open. Nothing here changes a rule or a threshold of the card.

The twin is Edwin Salcedo's synthetic study (PR #1, commit df467ea), reached through `tiicee.twin`.
The readers are reached through `tiicee.lm`, which E7 shares.

## What runs where

| Step | On the cluster (`stages.py`) | Locally (`run.py`) | Needs |
|---|---|---|---|
| Patients and selector paths under W0 | `e2_paths` | `paths` | CPU |
| The panel's files at their pinned revisions | `e2_fetch` | | CPU, network |
| Bench: load, chat template, tree against plain, throughput | `e2_bench` | | GPU, at most 3 GPU-hours |
| One reader's exact enumeration | `e2_reader --reader m4` | `collect --reader m4` | GPU (a fake Scorer locally) |
| Each reader's record, the verdicts and the kill rule | `e2_analysis` | `analyze`, `rules` | CPU |
| Manifest | | `manifest` | CPU |

A reader key is `m<number>` for the primary (logit) readout of a panel model and `m<number>v` for
its secondary (verbalized) readout: `m1` to `m9`, `m4v`, `m9v`.

The graph is written by `graph.py` in two phases, because a stage's estimate is bound into its
manifest at first submission: `graph_e2_bench.json` (paths, fetch, bench) is installed first; the
main graph is then written from the bench's report, `python -m tiicee.experiments.e2.run graph
--bench bench.json --write graph.json`. `graph_e2.json` is the main graph with the card's estimate
shared out by parameter count and scaled for amendment A2's larger enumeration (185.2 GPU-hours in
all, bench included, against an allowance of 200); it shows the wiring and is not to be installed.

## Where each quantity is computed

| Quantity | Module | Exactness |
|---|---|---|
| Beliefs and W4 outcome distributions of a reader | `collect.py`, through `tiicee.lm` | The reader's own output, scored once per distinct history and rendering |
| True joint, W0's predictive, exact budget, R0's belief and reactions | `tiicee.experiments.e1.points` | Exact |
| tau_B, KL_inc, responsiveness, probes, identity terms, log-loss changes, one-step regrets | `measure.py`, with `tiicee.experiments.e1.batch` | Exact at each decision point, along the patients' paths |
| Replayed utilities of the regret section | `measure.py` | Monte Carlo over patients, labeled so |
| Intervals | `intervals.py`, from `tiicee.stats` | 95% percentile bootstrap, 10,000 resamples of patients |
| Regime calls, repair judgments, kill rule | `rules.py` | Decisions over intervals |

`tests/test_e2_analysis.py` sends the twin's Bayes reader and its simulated R4 readers through the
same collection and stored arrays as a language model, and holds what the analysis says about each
to what is known of it; it also holds decision-point quantities to `tiicee.cee`, one point at a time.

## Readings of the card

Scope
1. "Evaluation split" is the twin's `test` split. E1's cases were validation cases because E1 chose
   the track and the scale variant; E2 chooses nothing. With `validation`, E2's patients would be the
   first 1,000 of E1's seed-0 evaluation patients.
2. The random selector draws one random order of the tests per patient, from the behavior stream
   (amendment A2; `random_order = "patient"`, E1's selector "patient"). A patient's order does not
   depend on how many patients are drawn. Its first test differs by patient, so an interval over
   patients of a first-decision-point quantity has width. Greedy information gain is unchanged: it
   starts every patient with CT by construction, so its trajectories are one first decision point
   per rendering. The calls take both selectors together, and each record states this beside them
   (`first_points`) and gives each selector's own intervals (`first.by_selector`).
   `random_order = "seed"` is E1's S_rand, one order for every patient: every patient then starts
   with Complete Blood Count, and a reader is asked for 519,045 distinct beliefs instead of 1,083,699.
3. W4 is scored for every test not yet requested at every step, not only the requested one, since
   the one-step quantities need a world model for every candidate test. That is 173,133 outcome
   distributions per reader beside the 1,083,699 beliefs.
4. The secondary readout covers the same enumeration as the primary one, as its own reader stage.
   A model states a percentage per class; an answer that cannot be read counts as a uniform belief
   and the share of such answers is reported (`unread_share`): of the run's distinct stated answers,
   one per distinct history and rendering, those that could not be read. An answer several patients
   rest on counts once. The bench reports the share on its own sample, so a model whose answers the
   parser misses is seen before its reader stage runs. Its W4 is the same logit-scored distribution.
5. A stage argument `--patients N` reads only the first N patients; the record then says `units: N`.

Prompts (`prompts.py`; the file's SHA-256 is in every run's record)
6. The task comes first and the record last, so that one history's outcome variants share every
   token before their last lines. Class names are scored in lower case, as the twin spells them;
   UNAVAILABLE is scored as "unavailable".
7. A system message is always sent, so no chat template writes its own default (Granite's carries
   the date). It is the same for every model but Nemotron, whose reasoning mode is switched by its
   system message: model 5 is sent "detailed thinking off" and nothing else, as the trained policy
   on that backbone is (replication/shim.py). A template that prints a date is given a fixed one,
   and a reader stage refuses a prompt that still depends on the clock.
8. Re-exposure shows the last result a second time. The order sensitivity reverses the history.

Measurements (`measure.py`)
9. Layers are computed along each stored path, on both tracks; the stateful track carries its belief
   forward with the result the patient returned. CEE-Scale uses the E1-D variant with W0's exact
   budget under both world models.
10. Under W4 the weights of every projection are the reader's own outcome distribution, and R0 is
   read with those same weights. The budget stays W0's exact one.
11. Regret by component. The card asks for it "from one-step quantities and paired counterfactual
    replays", since exact enumeration over paths would need a reader call at every node. Two agents
    are replayed along each stored path: raw (the reader's belief, threshold commit at 0.8) and
    repaired (the E1-B track's belief, CEE-Commit). In the declared order selection, reading,
    commitment: selection is the sum of the agent's one-step regrets over the steps it takes;
    reading is the utility gained by swapping its beliefs for R0's; commitment is the further gain
    from swapping its commit rule for the one-step reference (stop when no test has positive true net
    value). The other order of reading and commitment is reported beside it. Shares are each
    component over their sum. The selector cannot be swapped in a replay, which is why selection is
    one-step.
12. The K-sample error is reported two ways at every decision point: the total variation between
    the K-draw distribution and W4's exact form, and the absolute error of KL_inc under the K-draw
    weights. The draws for K = 4, 8, 16 are the first of the 32.
13. Sensitivity to rendering is the mean total variation between two renderings' beliefs at the same
    history; the first-decision-point coordinates are also given per rendering. Sensitivity to order
    is the total variation between the belief and the belief at the reversed history.
14. Gate counts are the ungated shares of beneficial and harmful applications of the projection, by
    the sign of the exact gain. E2 declares no gate and fits no threshold.

Rules (`rules.py`; each function carries the card's sentence)
15. Every call is made per world model at the first decision points, pooling the two selectors and
    the three renderings, resampling patients. Under the random selector those points span the
    tests patients happen to start with; a scale call is "not identified" as soon as one search
    there ends clipped, so a weak first test can decide it. The shares of clipped searches are in
    `first.shares`.
16. Scale: as A1 writes it. The own-budget condition under W4 and the unresponsive call compare
    means over the first decision points.
17. Drift: the paired difference from R0 must lie above 1e-6 nats, the probability floor. The floor
    alone gives a coherent reader a KL_inc near 5e-8, so a smaller difference is not a measurement.
    If a projection at tau_B did not converge at a first decision point, the call is not identified.
18. Repairs: E1's "improves with the paired 95% interval excluding 0", on the E1-B track, with a
    change within 1e-9 nats (E1's no-harm limit) counted as none. CEE-Scale is present when it
    improves on both the raw read and projection alone.
19. Kill rule: a reader is distinguishable when any call holds under W0 or W4, and
    indistinguishable when every one of its calls was evaluated and none holds. Only the primary
    readout counts. The claim stands as soon as one present reader is distinguishable, and is
    killed only when the whole panel is present, every call was evaluated, and none holds. A call
    that is not identified (A1) was not made, so it cannot say a reader is like R0: with no reader
    distinguishable, a model blocked leaves the rule "incomplete" and a call not identified leaves
    it "not_identified".

## Scoring on the GPU

`tiicee.lm.hf` runs transformers on torch, both already in the cluster's GPU runtime, in bf16 at
the pinned revisions. One score call builds a token trie of its prompts and runs it in rows of at
most 4096 tokens, each token attending to its ancestors only (`tiicee.lm.trie`). The bench scores a
sample both ways on every model; a reader uses the trie only if it agrees with the plain pass.

A reader stage writes one file per patient and records the patient as done under its case number
and fingerprint. It reads the scheduler's stop flag between groups of patients and sizes a group
from the bench's rate, so that a group ends well inside the ten-minute warning; a stopped stage
continues in a new job at the first patient not yet done.

A part may also be killed with no warning. What every part of a run is held to (reader, model,
revision, mode, wording, paths, patients, chat template) is saved before the first patient is
scored, and a part that differs is refused; so is a part that finds patients recorded and no such
record. Which of a patient's answers could not be read is written in its own file, and the share
is found from the files at the end, so no stop, kill or split into parts changes it. The run's `beliefs`,
`distributions` and `seconds` are the reader calls made and the time spent over all parts, saved
after every group: a new part scores again the histories it shares with earlier ones, so they can
exceed `workload`, the distinct count, which `reader.json` states beside them. The command line's
`collect` keeps the same record in `readers/<key>/checkpoint.json`.

## Tests

    cd tii-cee && uv run pytest -q -W error tests/test_lm_*.py tests/test_e2_*.py

`tests/test_lm_hf.py` needs torch and transformers and is skipped without them.
