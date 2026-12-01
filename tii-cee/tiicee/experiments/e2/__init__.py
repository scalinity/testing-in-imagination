"""E2, the language-model reader panel on twin text, as frozen in reports/research-advancement/EXPERIMENT_CARDS/E2.md
and amended by A1 (RESEARCH_LEDGER.md, "D-REGIME decisions").

    config      every parameter of the run; card() is the card's configuration
    prompts     what a reader is shown and asked, per rendering
    paths       the patients and their two selector paths under W0, shared by every reader
    collect     the card's exact enumeration for one reader, scored once per distinct history, checkpointed per patient
    measure     every measurement of the card, from the stored reader outputs and the exact references
    intervals   every interval, from tiicee.stats, resampling patients
    rules       the regime calls of section 10.2 as amended, the repair judgments, the kill rule
    report      one reader's record, and the panel's verdicts
    stages      the pipeline stages; graph, the stage graph they run in
    manifest, run   provenance and the command line

README.md says how the code reads the card where the card leaves a choice open.
"""
