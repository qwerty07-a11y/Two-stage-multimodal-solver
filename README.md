Two-stage multimodal lexicographic evacuation solver (La Punta case study)
Reference implementation accompanying the manuscript under double-anonymized peer review ("Anonymized for review"). The repository will be de-anonymized and archived (Zenodo DOI) upon acceptance.

Overview
evac_solver_v15.py implements the complete computational pipeline of the study:

Level 1 — Intuitionistic Fuzzy TOPSIS (IF-TOPSIS) prioritization of the four hazard zones (A1–A4) from linguistic expert data: IFWA aggregation of expert ratings and criteria weights, IFWG weighting, FPIS/FNIS, separation measures and closeness coefficients, plus ranking-pattern checks (S4, S6, S7 variants). The full numerical chain is calibrated against Tables S3–S7 and reproduced as Tables S12–S19.
Level 2 — two-stage lexicographic maximum dynamic flow on a time-expanded network (t = 0…15 min):
Stage 1 (pedestrian segments): for each zone, in priority order, maximize the number of evacuees reaching a TEB shelter intake or a district exit before wave arrival (t ≤ 10).
Stage 2 (transport corridors): with frozen residual capacities, maximize total outflow through exits E1/E2 up to T = 15 (corridor multiplier kappa).
Extensions (isolated sweeps; each restores the baseline state afterwards):
Water mode (Scenario W): one pre-wave shuttle slot M → W1 (departure t = 4, arrival t = 10), capacity B × lambda × mu; WATER_B = 0 reproduces the water-free baseline exactly.
Scenario H: rescue-horizon extension T ∈ {15…25}; corridor activation analysis (kappa becomes active for T ≥ 17).
Model B: pre-positioned shuttle buses on the four corridor legs (per-slot capacity BUS_V0 × lambda × kappa); MODEL_B = False reproduces Model A exactly.
benchmark_truelex(): committed routing vs. fully adaptive rerouting (classical lexicographic dynamic flow) — Supplementary Table S20.
Requirements
Python ≥ 3.8 (standard library only; matplotlib required for the figures).
Run
python evac_solver_v15.py
All outputs are written to the working directory:

File	Content
calibration_report.txt	Level-1 calibration checks vs. Tables S3–S7; Level-2 sanity ceilings
Table4_recomputed.csv	Table 4: per-order, per-zone saved counts (three priority orders + simultaneous)
Table_S1_recomputed.csv	lambda capacity sensitivity, 0.6…1.4
Table_S2_new.csv	path decomposition for the Fuzzy-TOPSIS order
Table_Water_B.csv	water-shuttle fleet sweep B = 0…800
Table_water_mu_kappa_B.csv	mu × kappa matrix (pre-wave / T = 15 totals)
Table_S20.csv	committed vs. adaptive routing benchmark
Table_S12…S19_*.csv	full Level-1 processing chain (Supplementary Tables)
Fig_8.png	Fig. 8 (main text): water-free baseline network — no marina M and no landing W1
Fig_S1_water.png	Fig. S1 (Supplementary): water shuttle M → W1 shown in blue
Fig_kappa_activation.png	corridor activation panels (Scenario H; Model B)
Note: the water shuttle appears only in Fig. S1; the main-text Fig. 8 shows the water-free baseline network, so the marina node M, the landing node W1 and the blue shuttle arc are absent from it by construction.

Verification
All Level-1 quantities are checked against reference values with tolerance ≤ 0.006; any mismatch is reported as MISMATCH in calibration_report.txt.
Regression guarantees: WATER_B = 0 reproduces the water-free baseline; MODEL_B = False reproduces Model A; each sweep block saves/restores global state, so no parameter leaks between tables.
Table_S20 checks at every order × capacity combination that the aggregate of committed routing equals the fully adaptive (true lexicographic) flow (27 of 27 combinations in the reference run).
Baseline reproduced from the reference run: Table 4 — Fuzzy-TOPSIS 2,920 saved before the wave (71.2%), per-zone 100 / 1,100 / 560 / 1,160; Naive 2,850; Reverse 2,860; Simultaneous 3,020. Water flow saturates at 190 passengers for B ≥ 200 (Table_Water_B.csv).
