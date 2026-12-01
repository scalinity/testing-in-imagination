"""E4, clinical evidence replay, as frozen in reports/research-advancement/EXPERIMENT_CARDS/E4.md
(amendment A1 binding). Credentialed: every stage runs on HiPerGator, every per-admission output
stays in the stage's private directory, and only aggregates leave, through export.approve.

    config       the card's parameters; the thirteen policies and their cohorts
    cohorts      what a replay requires of a policy before any use; its logged trajectories
    fit          stage e4_fit (CPU): W3's retrieval index, R3 and the B-held-out table, per training split
    replay       stage e4_replay (GPU): W4's draws, then R1's readings, one admission at a time
    bench        stage e4_bench (GPU): the replay on a few admissions, timed, within 3 GPU-hours
    calibration  the five-parameter output calibration of R1, cross-fitted by admission
    layer        one admission's CEE quantities, track and arms, from its stored readings
    analysis     stage e4_analysis (CPU): cross-fitting, endpoints, intervals from tiicee.stats
    rules        the card's decision rules over the analysis
    export       the one way an E4 aggregate is approved; refuses any per-admission field
    graph_e4.json  the stages as a graph; written here, installed only by the lead session

Stage modules (graph "stage_modules"): tiicee.experiments.e4.fit, .replay, .bench, .analysis.
"""
