# Gate G2a: is the instrument validated and E1 answered?

Evaluated November 16, 2026, about 7:55 PM EST. Immutable once committed.

## Rule (specification 14.1)

Met if E0 passed, the twin repairs are verified, and E1 is completed and interpretable. If met, the
measurement tier runs: E2, E4, E7. If not, E0 or E1 is fixed and repeated, and nothing downstream
runs on an unvalidated instrument.

## Evidence

- E0: COMPLETED, PASS (RESEARCH_LEDGER.md section 4; run 2, 185 fixtures at 714feb2;
  tii-cee/results/E0/manifest.json, SHA-256 3c2fb3f8…37cb6aa).
- Twin repairs: REVIEW-002, -006 and -011 verified (GATE_DECISIONS/G1-twin.md).
- E1: every part is complete. Parts A, B and D ran at a4f34bd. Part C's interval (job 51313205,
  burst QOS cai6734-b, run from an exact export of a4f34bd) completed with exit 0 at 7:10 PM EST
  November 16 after 2 days 8 h 51 min. Its c_intervals.json was copied byte for byte (SHA-256
  20370081…eb948d4 on both ends). The rules and the manifest were then re-run:
  tii-cee/results/E1/verdicts.json (SHA-256 3b576700…401edd4) and manifest.json (SHA-256
  752804c6…d8bb8d158; pending list now empty).
- Against the previous verdicts.json, only these changed:
  - e1c_supported, which moved from incomplete to evaluated.
  - The status field the selected layer gained in c54cded. The layer's decision is unchanged.
  - The same status field in each other variant's selected layer.
- Every other verdict is unchanged, byte for byte. Five commits since a4f34bd touch E1 code, and
  the M2 code review records each as keeping the decisions (RESEARCH_LEDGER.md, review F001 to F005):
  - 99b6800, 315a468, c54cded and f21daa4 are fixes.
  - d12b2d7 changes documentation only.
- intervals.py and cells.py are unchanged since a4f34bd.

E1-C's result (EXPERIMENT_CARDS/E1.md part C). The bootstrap ran over patients within seeds, with
10,000 resamples, all valid:

| Quantity | Estimate | 95% interval | Card threshold | Met |
|---|---|---|---|---|
| Spearman(regret, \|E_W\|) − Spearman(regret, KL) | 0.188 (0.210 − 0.022) | [0.187, 0.189] | at least 0.20, interval excluding 0 | no |
| Matched pair, regret difference (responsive minus ignored member) | 0.00107 | [0.00104, 0.00110] | interval excluding 0 | yes |

The verdict is not supported, and the claim is not killed. The margin is missed by 0.012, and the
whole interval lies below 0.20, so the miss is not resampling noise. The matched pair does differ.
Rows: 35,840,000 for the correlation and 5,120,000 for the pair, over 40,000 units.

The verdicts that bear on the instrument hold:
- The sandbox cross-check agrees.
- Projection repair is present (G2b met).
- Negative controls are confirmed, with no harm to R0.

## Result

MET. "Interpretable" here means every pre-registered E1 rule returned an evaluated verdict on
complete tables. E1-C's verdict is a definite outcome on the card's own terms. It is not a defect of
the instrument, and no downstream card (E2, E4, E7) uses part C.

## Path taken

The measurement tier is released: E2, E4 and E7. Each still waits on its own dependencies:

- **E2:** its analysis code, which is not yet written. It covers the relative scale call, the W4
  rules, and the per-result-kind slopes of amendment A1.
- **E4:** probe conformance and data-use check F2, which passes.
- **E7:** dataset licenses, settled by amendment A1.

No E2, E4 or E7 code exists in tii-cee/tiicee/experiments yet, so no graph is installed. The
watcher's scrontab entry stays off until one is. The redundant E1-C backup, job 51586271, was
cancelled at 7:53 PM EST with nothing written. Paper framing: reader-weighted error ranks one-step
regret better than likelihood, by 0.19 in Spearman correlation, short of the pre-registered 0.20
margin. It is reported as found, not as support.
