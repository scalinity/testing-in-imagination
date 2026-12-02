# E7: public complete-record datasets

Loaders, the empirical world model, the per-patient measurement, the analysis and the pipeline stages
for `reports/research-advancement/EXPERIMENT_CARDS/E7.md`, which is frozen and authoritative, with its
amendments A1 (three datasets), A2 (descriptive first-decision-point coordinates), A3 (the kill
rule, and unit costs) and A4 (DDXPlus: the first 200 of the 2,000 prepared patients are scored).
This file says how the code reads the card where the card leaves a choice open. Nothing here
changes a rule or a threshold of the card.

E1 decided two things E7 follows (`tii-cee/results/E1/verdicts.json`): CEE-Read runs on the stateful
track, and gate G2c is not met, so no CEE-Scale is applied. tau_B is still reported.

## Run order

On HiPerGator the steps are pipeline stages: `graph_e7_bench.json` (download, prepare, six benches),
then `graph_e7_main.json` (the same stages, one main stage per reader, the analysis). Neither file is
installed by this package. By hand, and for the tiny configuration:

    python -m tiicee.experiments.e7.run synthetic --data DIR                  # invented files, for --config tiny
    python -m tiicee.experiments.e7.run download  --data DIR                  # the official files; needs the network
    python -m tiicee.experiments.e7.run prepare   --data DIR --work DIR
    python -m tiicee.experiments.e7.run measure   --work DIR --reader R       # once per reader; resumable per patient
    python -m tiicee.experiments.e7.run analyze   --work DIR --out DIR
    python -m tiicee.experiments.e7.run manifest  --work DIR --out DIR

`--config tiny` is for tests and never produces a result. A reader is `m1`, `m2`, `m4`, `m6`, `m8` or
`m9` (the panel models of AUTHORIZATION.md section 5 that the card names, loaded by `tiicee.lm` at
their pinned revisions) or a name starting with `fake` (`tiicee.lm.fake.FakeScorer`).

## Where each quantity is computed

| Quantity | Module |
|---|---|
| Official file formats, the 70/30 split, the DDXPlus samples, bins, option lists, costs, orders, folds | `data.py` |
| Empirical world model, its class-conditional form and B-model | `empirical.py` |
| Prompts | `render.py` |
| Reads of a step, the stateful track, KL_inc, realized gain and its two terms, tau_B, the rollouts | `measure.py` |
| Cross-fitted terms, gate bounds, labeled temperature, baselines, intervals, the decision rule | `analysis.py`, with every interval from `tiicee.stats` |
| Download, prepare, bench, one main stage per reader, analysis | `stages.py` |

A main stage keeps one file per patient in its private folder. Only aggregates that pass the export
guard are approved: `E7/cells.json`, `E7/verdict.json`, `E7/manifest.json`, and the counts of the
earlier stages. The guard refuses keys that contain "patient", "row" or "prompt", so the tables say
`n_units`, `n_points` and `prefix_sharing`. It also refuses prose: the whole manifest, with the
quotation behind the unit costs and the sentence on what ACTMED's code holds, stays in the analysis
stage's folder, and its exported copy keeps the paper, the section, the repository, the commit that
was read and the fact that it was checked.

## Readings of the card

Data
1. Sources. CKD: the CSV UCI serves for dataset 336 (the donated file is a RAR archive of ARFF files,
   which Python cannot open; the ARFF format is read too, for a file extracted by hand). HCV:
   `hcvdat0.csv` inside UCI's zip for dataset 571. DDXPlus: figshare 20043374 version 15, the release
   DATA_USE_CHECK.md records; it carries French names, and the English text is the release's own
   (`question_en`, `value_meaning.en`, `cond-name-eng`). The validation split is not read. The
   patient files name a pathology in English, while `release_conditions.json` is keyed by the
   French `condition_name`: a patient's class is the condition whose `condition_name` or
   `cond-name-eng` the file gives, labelled by its `condition_name`. A name that is no
   condition's, or that two conditions answer to, is refused.
2. Classes are the source's own: `ckd` and `notckd`; the five categories of HCV, "suspect blood donor"
   included; the 49 pathologies of DDXPlus.
3. DDXPlus's age and sex are not evidence questions. They are context: known from the start, never a
   test, encoded like any feature. The release's `INITIAL_EVIDENCE` is not used: the card's random
   order decides what is asked.
4. A DDXPlus categorical question whose possible values are all numbers (a 0 to 10 scale) is numeric
   and is binned. A multi-choice question is one test whose outcome is the set of its values.
5. A test's option list is every outcome its training records show, UNAVAILABLE only if one of them
   lacks the value. A numeric bin holds the values above one quantile edge up to and including the
   next. An edge that would leave a bin without a training record is dropped, so every bin is an
   option, a held-out value always falls in one, and a value most records share (the 0 of a 0 to 10
   scale that few patients report) has a bin to itself. If nearly every record has the largest
   value, the one edge is the largest value below it.
6. DDXPlus's empirical model is fitted on 20,000 patients of the official training split, drawn by
   seed 0, not on all of it.
7. Costs are unit costs (amendment A3): ACTMED's paper says it uses uniform costs across tasks
   (section 4.2; the sentence is `data.COST_CITATION`, and a test holds it to the saved copy), and
   its code repository, read by the study lead at commit `e16a7b5`, has no per-feature cost: it
   selects the test of largest KL divergence, with no cost term. `data.COST_CITATION` carries the
   full commit and that finding. Costs are normalized so a dataset's tests sum to one, the twin's
   convention, which is what "lambda 1 on normalized cost" is taken on.

Pairings
8. A cell is a reader, a pairing and a dataset: KL_inc is a property of the pair, so the two pairings
   of a reader are two cells (36 on the card), as `tiicee.stats.cell_spearman_interval` documents.
9. "Exact where enumerable": a test with one column and at most K = 32 options is read at every
   option, and both pairings use their exact weights on the same reads. Any other test (on the card,
   DDXPlus's multi-choice questions) gets K = 32 draws from the fitted model, whose sets are not
   limited to a list. W4 is the reader's distribution over the option list, which holds the sets the
   training records show and nothing else: it is exact where that list has at most K sets, and K
   draws from it where it has more. The union of what the two pairings propose is read.
   `prepare.json` lists, for each multi-choice question, how many distinct sets its list holds
   (`set_tests`). The draws at a history come from a stream of the patient, the pairing and that
   history, so a state holds the same draws whichever rollout opens it.
10. The empirical model is a softmax regression of each column on the observed outcomes and the class,
    and one of the class on the observed outcomes (L2 0.01 on the mean log loss, 300 accelerated
    gradient steps), fitted on random prefixes of at most horizon - 1 tests. A multi-choice question is
    one yes/no column per value, independent given the class and the history.
11. The budget behind tau_B is the B-model of the empirical model in both pairings: it is the only
    budget source the card declares.

Measurement
12. Every row is on the stateful track: the proposals c_t x q_o / b_t are projected onto c_t. The
    realized gain compares the corrected with the uncorrected update at the patient's own outcome.
13. A row whose projection did not converge is left out of the gain means and counted (`converged`),
    as the audit card does; the raw update is carried there.
14. "Training folds": five folds of the prepared patients, stratified by class. A patient's secondary
    predicted gain, gate thresholds and labeled temperature come from the scored patients of the
    other four.
15. The labeled temperature is fitted per test on the one-step tempered posterior and applied along
    the order by accumulating tempered increments. Its grid runs from 1/8 to 16.
16. Content-free calibration divides the final raw belief by the reader's belief at the empty history.
    The uniform-weight projection is uniform over the outcomes the pairing proposed.
17. Tests used come from three rollouts per patient, each up to the horizon: the raw score with the
    0.8 confidence commit; CEE-Select with CEE-Commit; the prior-times-likelihood information gain
    with the 0.8 confidence commit. The first two run once per pairing.
18. Log loss of a tracked belief is taken on the belief as it stands, as E1 does; the raw reader's
    belief is floored at 1e-6 first.
19. Sensitivity to K at 8 and 16 (specification 6.2) is not computed: the card's measurement list
    does not include it.

Decision rule
20. The rule is evaluated on the primary predicted gain. Under amendment A3 the claim is killed when
    the interval does not lie wholly above 0, whether it includes 0 or lies wholly below it, or when
    sign agreement is below 50%. "Neither" is left for an interval above 0 with agreement from 50%
    to below 80%.
21. Either half of "killed" is enough, whether or not the other check could be made (A3): an
    interval not wholly above 0 kills when no cell's predicted-gain interval excludes 0, and
    agreement below 50% kills when a resample has no rank correlation. Where a check could not be
    made and the other does not kill, the verdict is unassessable: an untested 80% is not taken as
    met. `interval_above_zero` and `interval_includes_zero` say what the interval shows in every
    case; an interval wholly below 0 has both false.
22. The rank correlation is also reported for the secondary predicted gain and decides nothing. Each
    cell carries the secondary gain's own interval.
23. If a reader's records are incomplete its cells are left out, and the verdict says how many of the
    expected cells it rests on; with no cell at all it is unassessable. A cell none of whose
    projections converged has no predicted gain, and the analysis stops and names it.
24. `verdict.json` names every baseline as an approximation of the cited idea (`baselines`).

## Scored patients (amendment A4)

`e7-prepare` draws 2,000 patients of DDXPlus's official test split with seed 0 and lists them in
`patients.json` in ascending position in the official test file, each with its random order of the
tests and its fold. The first 200 of that list are scored, for the measurement and for the rollouts
(`config.n_scored`); the other 1,800 stay in the file and no reader sees them. CKD and HCV are
scored whole.

- `stages.load_prepared` makes the cut, so the main stages, the bench and the analysis see the same
  200 patients. `e7-prepare`, its files and the empirical model are as they were before A4.
- A kept patient keeps its place in the list, and with it its order, its fold and the streams its
  draws come from: its record is the one it would have had among the 2,000.
- The folds were dealt over the 2,000. Among the 200 they are no longer equal in size, and a fold
  can lack a class.
- `prepare.json` still says `n_scored` 2,000 for DDXPlus: there it counts the patients prepared. The
  manifest's own `n_scored` counts the patients scored, and a bench report's the patients its
  projection is for. A projection is proportional to that number, so a bench report written
  before A4 (`n_scored` 2,000) projects ten times what DDXPlus takes with 200.

## Cost

One decision state reads every option of every remaining test, and DDXPlus has 223 tests, 49 classes
and 200 scored patients over 8 steps (2,000 before amendment A4, which the benches' projection
led to; the card records it). Each bench stage runs the main stage's own code for about three
minutes per dataset (`--minutes 3` in the graph), DDXPlus first. Slurm warns a job ten minutes
before its limit, so a half-hour bench has twenty minutes: nine of scoring leave about ten to load
the model. It writes, for its reader and each dataset:

- the measurement along the order and the rollouts, timed and projected separately
  (`measurement`, `rollouts`, each with `projected_gpu_hours` and the `basis` of the projection),
  and the rollouts' share of the two (`rollout_share`), so that each piece can be decided on alone;
- how much of one state's prompts is shared (`prefix_sharing`): the length of the prefix common to
  every read, and to every sampler question, what differs after it, and the longest prompt, in the
  model's tokens. `tiicee.lm` scores one call's requests on a tree of shared prefixes and needs a
  prompt with its longest continuation to fit one row of 4,096 tokens. `sampler_continuations` is
  the length of every option the sampler scores at that state, which for a multi-choice question
  is its whole list of sets.

The main stages' estimates in `graph_e7_main.json` are placeholders until those reports replace
them. A rollout stops scoring as soon as its commit rule fires.

## Tests

    cd tii-cee && uv run pytest -q -W error tests/test_e7_*.py
