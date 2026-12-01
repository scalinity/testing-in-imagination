"""E2's configuration, prompts, selector paths and exact enumeration, against the card and the twin."""
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from test_e2_support import SMALL, Fixed, TwinReader, TwinWorld, collected, twin_reader
from tiicee.experiments.e2 import collect, config, paths, prompts
from tiicee.interfaces import UNAVAILABLE
from tiicee.lm import panel
from tiicee.lm.fake import FakeScorer
from tiicee.lm.reader import LMReader, LMWorldModel
from tiicee.twin import world_models
from tiicee.twin.env import TEMPLATES, stream

PACKAGE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def setting():
    found = paths.trajectories(SMALL)
    return paths.context(SMALL).twin("full"), found, paths.build(SMALL, found)


# ---------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------
def test_the_card_configuration_is_the_cards():
    cfg = config.card()
    assert (cfg.n_patients, cfg.seed, cfg.variant, cfg.horizon) == (1000, 0, "base", 8)
    assert cfg.templates == TEMPLATES and cfg.selectors == ("rand", "ig")
    assert cfg.readers == ("m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9", "m4v", "m9v")
    assert cfg.k_draws == (4, 8, 16, 32) and cfg.n_boot == 10_000 and (cfg.threshold, cfg.unresponsive, cfg.lam) == (0.8, 0.05, 1.0)
    assert cfg.band == math.log(1.01)
    assert config.primary(cfg) == tuple(f"m{n}" for n in range(1, 10))
    assert [config.reader(key) for key in ("m4", "m9v", "m12")] == [(4, "logit"), (9, "verbalized"), (12, "logit")]
    assert config.models(cfg) == tuple(range(1, 10)) and config.models(config.tiny()) == (1, 4)
    assert config.primary(config.tiny()) == ("m1", "m4")
    for bad in ("4", "model4", "mv", "m", "fake", ""):
        with pytest.raises(ValueError):
            config.reader(bad)


def test_the_layers_are_the_ones_e1_chose():
    verdicts = json.loads((PACKAGE / "results" / "E1" / "verdicts.json").read_text())
    cfg = config.card()
    assert cfg.track == verdicts["track_selection"]["verdict"] == verdicts["selected_layer"]["track"]
    assert cfg.scale_variant == verdicts["variant_selection"]["verdict"]


# ---------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("template", TEMPLATES)
def test_a_prompt_states_its_task_first_and_ends_with_the_record(setting, template):
    twin = setting[0]
    history = (("CT", "appendicitis"), ("MRI", UNAVAILABLE))
    for render in (prompts.belief(twin, template), prompts.stated(twin, template)):
        system, user = render(history)
        assert system == prompts.SYSTEM and user.endswith(twin.render(history, template))
        assert all(name in user.split("Record:")[0] for name in twin.model.classes)
    system, user = prompts.outcome(twin, template)(history, "Urinalysis")
    assert system == prompts.SYSTEM and user.endswith(twin.render(history, template) + "\n\nNext test requested: Urinalysis")
    assert "N%" in prompts.stated(twin, template)(())[1] and "unavailable" in user and "nonspecific" in user


@pytest.mark.parametrize("template", TEMPLATES)
def test_the_variants_of_a_history_share_everything_before_their_last_lines(setting, template):
    twin = setting[0]
    render, history = prompts.belief(twin, template), (("CT", "appendicitis"), ("MRI", UNAVAILABLE))
    here = render(history)[1]
    variants = [render(prompts.extend(history, "Urinalysis", outcome))[1] for outcome in twin.model.outcomes]
    for variant in variants:
        shared = len(os.path.commonprefix([here, variant]))
        assert shared >= len(here) - 1 and len(variant) > len(here)        # the whole record so far, but for its last character


def test_nemotron_is_sent_the_system_message_the_trained_policy_runs_with(setting):
    """Its reasoning mode is switched there. Every other model gets the study's own system message."""
    twin = setting[0]
    shim = (PACKAGE.parent / "replication-of-original" / "daniel-escalante" / "replication" / "shim.py").read_text()
    nemotron = panel.model(5).model_id
    assert f'APPROVED_MODEL = "{nemotron}"' in shim and 'SYSTEM_MESSAGE = "detailed thinking off"' in shim
    assert prompts.MODEL_SYSTEM == {nemotron: "detailed thinking off"}
    history = (("CT", "appendicitis"),)
    for make in (prompts.belief, prompts.stated):
        assert make(twin, "structured", nemotron)(history)[0] == "detailed thinking off"
        assert make(twin, "structured", nemotron)(history)[1] == make(twin, "structured")(history)[1]      # the same user turn
    assert prompts.outcome(twin, "clinical", nemotron)(history, "MRI")[0] == "detailed thinking off"
    for other in (m.model_id for m in panel.PANEL if m.number != 5):
        assert prompts.system(other) == prompts.SYSTEM == prompts.belief(twin, "narrative", other)(())[0]
    seen = []

    class Recording(FakeScorer):
        def score(self, requests):
            seen.extend(request.prompt for request in requests)
            return super().score(requests)

    readers, worlds = collect.readers_for(SMALL, twin, Recording(model_id=nemotron), "logit")
    readers["structured"].belief(history)
    worlds["structured"].outcomes(history, "MRI")
    assert len(seen) == 2 and all("detailed thinking off" in prompt and prompts.SYSTEM not in prompt for prompt in seen)


def test_the_options_of_w4_are_the_five_findings_and_unavailable(setting):
    twin = setting[0]
    found = prompts.options(twin)("CT")
    assert [outcome for outcome, _ in found] == list(twin.model.outcomes) and len(found) == 6
    assert dict(found)[UNAVAILABLE] == "unavailable" and all(text == outcome for outcome, text in found[:-1])
    history = (("CT", "nonspecific"),)
    assert prompts.extend(history, "MRI", UNAVAILABLE) == (("CT", "nonspecific"), ("MRI", UNAVAILABLE)) and len(history) == 1
    assert len(prompts.digest()) == 64


# ---------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------
def test_patients_are_the_generation_stream_of_the_configured_split(setting):
    twin, found, record = setting
    patients = twin.sample_patients(SMALL.n_patients, SMALL.seed, SMALL.split)
    assert record["fingerprints"] == [p.fingerprint for p in patients] and len(set(record["fingerprints"])) == SMALL.n_patients
    assert (record["split"], record["variant"], record["twin"]) == ("test", "base", "full/base")
    assert twin.model.variant == "base" and len(twin.model.tests) == 12
    assert paths.key(record, 3) == f"000003-{patients[3].fingerprint}"
    for selector in SMALL.selectors:
        for i, patient in enumerate(patients):
            path = paths.of_patient(record, i)[selector]
            assert len(path) == SMALL.horizon and len({test for test, _ in path}) == SMALL.horizon      # each test once
            assert all(outcome == twin.observe(patient, test) for test, outcome in path)


def test_the_random_selector_draws_one_order_per_patient_and_ig_is_greedy_under_w0(setting):
    """Amendment A2. The orders are E1's selector "patient": row i of one draw from the behavior stream."""
    twin, _, record = setting
    assert config.card().random_order == SMALL.random_order == record["random_order"] == "patient"
    orders = stream(SMALL.seed, "behavior", SMALL.split, 12, 1).permuted(np.tile(np.arange(12), (SMALL.n_patients, 1)), axis=1)
    for i in range(SMALL.n_patients):
        chosen = paths.of_patient(record, i)
        assert [test for test, _ in chosen["rand"]] == [twin.model.tests[t] for t in orders[i, :SMALL.horizon]]
        history = ()
        for test, outcome in chosen["ig"]:
            gain = {t: twin.true_information(history, t) for t in twin.eligible(history)}
            assert gain[test] == pytest.approx(max(gain.values()), abs=1e-12)
            history += ((test, outcome),)
    first = {selector: [paths.of_patient(record, i)[selector][0][0] for i in range(SMALL.n_patients)] for selector in SMALL.selectors}
    assert len(set(first["rand"])) > 1                      # patients start with different tests
    assert set(first["ig"]) == {"CT"}                       # greedy information gain starts everyone alike, by construction


def test_a_patients_order_does_not_depend_on_how_many_patients_are_drawn(setting):
    record = setting[2]
    few = paths.build(config.tiny(n_patients=5, horizon=3))
    assert few["fingerprints"] == record["fingerprints"][:5]
    assert all(few["selectors"][selector] == record["selectors"][selector][:5] for selector in SMALL.selectors)


def test_stored_paths_are_recomputed_before_use(setting):
    record = setting[2]
    assert paths.verified(record, SMALL) is record and len(paths.digest(record)) == 64
    changed = json.loads(json.dumps(record))
    changed["selectors"]["ig"][0][0][1] = "nonspecific" if changed["selectors"]["ig"][0][0][1] != "nonspecific" else UNAVAILABLE
    with pytest.raises(ValueError):
        paths.verified(changed, SMALL)
    with pytest.raises(ValueError):
        paths.verified(record, config.tiny(n_patients=8, horizon=3, split="validation"))


def test_one_order_for_every_patient_is_the_other_reading(setting):
    """E1's S_rand, kept as random_order "seed": the reading the card had before amendment A2."""
    twin = setting[0]
    cfg = config.tiny(n_patients=8, horizon=3, random_order="seed")
    record = paths.build(cfg)
    order = stream(cfg.seed, "behavior", cfg.split, 12).permutation(12)
    expected = [twin.model.tests[t] for t in order[:cfg.horizon]]
    assert all([test for test, _ in paths.of_patient(record, i)["rand"]] == expected for i in range(cfg.n_patients))
    assert expected[0] == "Complete Blood Count" and record["random_order"] == "seed"
    assert record["selectors"]["ig"] == paths.build(SMALL)["selectors"]["ig"]            # the greedy selector is the same either way
    with pytest.raises(ValueError):
        paths.trajectories(config.tiny(random_order="step"))


# ---------------------------------------------------------------------------------------------
# The enumeration
# ---------------------------------------------------------------------------------------------
def test_one_path_needs_the_cards_enumeration(setting):
    twin, _, record = setting
    path = paths.of_patient(record, 0)["ig"]
    histories, items = collect.needs(twin.model, path)
    per_step = [1 + 6 * (12 - t) for t in range(SMALL.horizon)]
    assert len(histories) == sum(per_step) + (SMALL.horizon - 1) + (SMALL.horizon - 2)     # and the two probes
    assert len(items) == sum(12 - t for t in range(SMALL.horizon)) and items[0] == ((), twin.model.tests[0])
    assert histories[0] == () and histories[1] == ((twin.model.tests[0], twin.model.outcomes[0]),)
    assert path[:1] + (path[0],) in histories and path[:2][::-1] in histories
    card = config.card()
    assert sum(1 + 6 * (12 - t) for t in range(card.horizon)) == 416                       # per patient, rendering and selector


def test_the_arrays_of_the_bayes_reader_are_the_twins_exact_quantities(setting):
    twin, _, record = setting
    reader, world = TwinReader(twin_reader(twin, "r0")), TwinWorld(world_models.w0(twin))
    arrays = collected(SMALL, reader, world)
    m = twin.model
    assert arrays["now"].shape == (8, 3, 2, 3, 4) and arrays["reads"].shape == (8, 3, 2, 3, 12, 6, 4)
    assert arrays["w4"].shape == (8, 3, 2, 3, 12, 6) and arrays["again"].shape == arrays["reversed"].shape == (8, 3, 2, 3, 4)
    for i in (0, 5):
        for s, selector in enumerate(SMALL.selectors):
            path = paths.of_patient(record, i)[selector]
            for t in range(SMALL.horizon):
                history, (test, outcome) = path[:t], path[t]
                a, o = m.tests.index(test), m.outcomes.index(outcome)
                assert np.allclose(arrays["now"][i, :, s, t], twin.true_posterior(history))
                assert np.allclose(arrays["reads"][i, 0, s, t, a, o], twin.true_posterior(path[:t + 1]))
                asked = [m.tests.index(done) for done, _ in history]
                assert np.isnan(arrays["reads"][i, :, s, t, asked]).all() and np.isnan(arrays["w4"][i, :, s, t, asked]).all()
                assert not np.isnan(np.delete(arrays["reads"][i, :, s, t], asked, axis=1)).any()
                predictive = twin.true_predictive(history, test)
                stored = arrays["w4"][i, 2, s, t, a]
                assert np.isclose(stored.sum(), 1.0)
                assert all(np.isclose(stored[m.outcomes.index(name)], w) for name, w in zip(predictive.outcomes, predictive.weights))
                if t + 1 < SMALL.horizon:
                    assert np.array_equal(arrays["reads"][i, 1, s, t, a, o], arrays["now"][i, 1, s, t + 1])     # one history, one score
    assert np.isnan(arrays["again"][:, :, :, 0]).all() and np.isnan(arrays["reversed"][:, :, :, :2]).all()
    assert np.allclose(arrays["again"][:, :, :, 1:], arrays["now"][:, :, :, 1:])           # the Bayes reader ignores a repeat
    assert np.allclose(arrays["reversed"][:, :, :, 2:], arrays["now"][:, :, :, 2:])        # and the order of its evidence
    assert np.array_equal(arrays["now"][:, 0], arrays["now"][:, 2])                        # and the rendering


def test_a_history_is_scored_once_per_rendering_whoever_reaches_it(setting):
    twin, _, record = setting
    reader, world = TwinReader(twin_reader(twin, "over")), TwinWorld(world_models.w0(twin))
    collector = collect.Collector(SMALL, twin.model, {t: reader for t in SMALL.templates}, {t: world for t in SMALL.templates})
    patients = [paths.of_patient(record, i) for i in range(SMALL.n_patients)]
    first = collector.run(patients[:4])
    assert len(reader.calls) == len(world.calls) == 3                                      # one call per rendering
    wanted = [collect.needs(twin.model, p[s]) for p in patients[:4] for s in SMALL.selectors]
    distinct = len({h for histories, _ in wanted for h in histories})
    start = 1 + 6 * 12                                                                     # the empty history and its 72 reads
    assert reader.calls == [distinct] * 3
    assert distinct <= sum(len(histories) for histories, _ in wanted) - (len(wanted) - 1) * start     # every path starts there
    assert collector.scored == {"beliefs": 3 * distinct, "distributions": 3 * len({i for _, items in wanted for i in items})}
    again = collector.run(patients[:4])
    assert reader.calls[3:] == [0, 0, 0] and world.calls[3:] == [0, 0, 0]                  # nothing is asked twice
    assert all(np.array_equal(a[f], b[f], equal_nan=True) for a, b in zip(first, again) for f in collect.FIELDS)
    collector.run(patients[4:])
    assert 0 < reader.calls[6] < distinct                                                   # later patients reuse the shared start


def test_language_model_readers_plug_into_the_collector(setting):
    twin, _, record = setting
    scorer = FakeScorer()
    readers = {t: LMReader(scorer, twin.model.classes, prompts.belief(twin, t), prompts.extend) for t in SMALL.templates}
    worlds = {t: LMWorldModel(scorer, prompts.outcome(twin, t), prompts.options(twin)) for t in SMALL.templates}
    collector = collect.Collector(SMALL, twin.model, readers, worlds)
    arrays = collector.run([paths.of_patient(record, 0)])[0]
    assert len(scorer.calls) == 6                                                           # beliefs and W4, per rendering
    assert np.allclose(np.nansum(arrays["now"], -1), 1.0) and np.allclose(arrays["w4"][0, 0, 0, 0].sum(-1), 1.0)
    assert not np.array_equal(arrays["now"][0], arrays["now"][1])                           # a rendering is a different prompt
    path = paths.of_patient(record, 0)["rand"]
    other = next(test for test in twin.model.tests if test != path[0][0])                   # a test not yet requested at step 1
    expected = readers["narrative"].read(path[:1], other, UNAVAILABLE)
    assert np.array_equal(arrays["reads"][1, 0, 1, twin.model.tests.index(other), 5], expected)


def test_an_answer_that_is_not_a_distribution_is_refused_at_once(setting):
    twin, _, record = setting
    world = TwinWorld(world_models.w0(twin))
    for bad in ([0.5, 0.5, 0.5, 0.5], [np.nan, 0.5, 0.25, 0.25], [1.0, 0.0, 0.0], [1.5, -0.5, 0.0, 0.0]):
        collector = collect.Collector(SMALL, twin.model, {t: Fixed(bad) for t in SMALL.templates}, {t: world for t in SMALL.templates})
        with pytest.raises(ValueError, match="probability vector"):
            collector.run([paths.of_patient(record, 0)])


def test_a_patients_arrays_survive_storage(tmp_path, setting):
    twin = setting[0]
    arrays = collected(SMALL, TwinReader(twin_reader(twin, "fixed")))
    for i in range(SMALL.n_patients):
        written = collect.save(tmp_path / "patients", i, {field: arrays[field][i] for field in collect.FIELDS})
        assert written.name == f"p{i:06d}.npz"
    assert sorted(p.name for p in (tmp_path / "patients").iterdir()) == [f"p{i:06d}.npz" for i in range(SMALL.n_patients)]
    back = collect.load(tmp_path / "patients", SMALL.n_patients)
    assert all(np.array_equal(back[field], arrays[field], equal_nan=True) and back[field].dtype == np.float64 for field in collect.FIELDS)


def test_a_part_continues_a_run_only_as_the_run_its_earlier_parts_were():
    identity = {"reader": "m4", "scoring": "tree", "units": 6}
    assert collect.continued(None, identity, False) == {"identity": identity, "seconds": 0, "beliefs": 0, "distributions": 0}
    earlier = {"identity": identity, "seconds": 3.0, "beliefs": 7, "distributions": 2}
    assert collect.continued(earlier, dict(identity), True) is earlier
    for changed in ({"scoring": "plain"}, {"units": 4}):                                    # another mode; other patients
        with pytest.raises(RuntimeError, match="earlier parts"):
            collect.continued(earlier, {**identity, **changed}, True)
    with pytest.raises(RuntimeError, match="cannot be checked"):                            # patients stored, and nothing that names their run
        collect.continued(None, identity, True)
