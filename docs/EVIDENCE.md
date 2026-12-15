# Evidence map

File names below are relative to `results/frozen`. All vehicle data are simulated. The host measurements are real software event times. The C1, C2 and C3 prefixes refer to enclosure, identification and execution. R8 marks the earlier empirical-residual experiment. Unprefixed fleet and pair results use the analytical momentum bound.

| Object | Sources and computation |
|---|---|
| Fig. 1, Table I | `configs/protocol.json` and the equations implemented under `src`. See MODEL.md. |
| Fig. 2, Table II | `case107.npz` and `C1_CASES.csv`. The curve uses the node bound before the intersample allowance. Group 136 cases by method. |
| Table III, Fig. 6a | `R8_PHYSICAL_CASES.csv` and `physical.csv`. Files `pair_08.npz` and `pair_20.npz` hold the first reversal and first hidden-adhesion pair. Compare follower travel from the last net-prior node through 16 s with the storage budget. |
| Fig. 3, Table IV | `C2_Calibration_Measurements.csv`, `C2_Parameter_Consistency.csv`, `R8_CONDITIONING.csv` and `R8_CONDITIONING_HOLDOUT.csv`. Levels −1, 0, 1, 2 indicate prior, synchronous, moderate and larger uncertainty. `history.csv` and `history_example.npz` describe the separate wheel-impulse test. |
| Table V, Figs. 4–5 | `runs.csv`, `summary.csv`, `paired.csv`, `tracking.csv` and `fleet_example.npz`. First common seed, E, deadline. `entry_fault.csv` is follower 2 of a separate F delay test. `faults.csv` includes a silent violation. `one_plan.json` is the first acceptance in the E trace. |
| Fig. 6b–c | `measured.npz` stores 7200 serial path times per method in ms. `R8_HOST_EXECUTOR.csv` stores all 12 host trials in ns. Subtract the per-trial origin for every event. |
| Comparisons | `C3_RUNS.csv` includes aggregate attempts beyond the 1260 main records. `C3_PAIRED_EFFECTS.csv` uses the equal-case contrast for 30 seeds. `UNKNOWN_FAILURE_CASES.csv` retains negative decisions. `R8_SIL_RUNS.csv`, `R8_FULLSTEP_AUDIT.csv`, `R8_PAIRED_EFFECTS.csv` and `R9_R8_FAILURE_DIAGNOSIS.csv` cover the empirical cohort and failure peaks. |
| Timing | `entry_margins.csv`, `R8_TIMING_AUDIT.csv` and `R8_TIMING_AND_FAILURES.json`. Censored installations have no observed expiration with a matching new brake entry. |

`scripts/frozen.py` reads the observations. `scripts/analyze.py` is the analysis for fresh fleet output. Its history comparison after an injected fault extends to the next installation or observation end. An excess there may occur after withdrawal. Use the event stream to locate each loss of validity. The hidden adhesion fault is unobservable by design. No failure is dropped.

`docs/RAW_HASHES.csv` identifies the raw study files retained by the authors for additional checks. Matching SHA-256 values identify exact original files. Fresh run files include timings and will have different hashes.
