# JACS replication materials

This repository accompanies *Interlayer coupling and first entry reshape susceptibility rankings in multiplex networks*. It contains the normalized linear-threshold (LT) implementation, plotting code, and aggregate data for checking the principal numerical claims. All included networks are identified by dataset name only. Raw graphs, participant identities, individual scores, rosters, and manuscript files are excluded.

## Reproduce the aggregate checks

Use Python 3.11 in a clean environment. The checks require NumPy, pandas and SciPy. The archived computation environment is specified in requirements.txt. From the repository root run

```sh
python -m pip install -r requirements.txt
python -B check.py
python -B plot.py --out redraw
```

The first script verifies the checksums and recomputes the reported quantities from the tables without simulating cascades. The second recreates the response curves in Fig. 3 and the shortlist panels in Fig. S17. The scripts write no changes to the archived tables.

## What is measured

Risk is the probability of reaching an unseeded physical recipient. Each seed activates all its observed copies. A realization counts each eligible physical ancestor once. If K of M eligible seeds can reach a target, the uniform without-replacement probability of a hit from m seeds is 1 minus the ratio of the two binomial coefficients C(M-K,m) and C(M,m). The LT parameter grid uses the original normalization with zero added null weight. The continuous regularization and the two-cycle and four-cycle example are mathematical results.

At fixed transmission mass and seed budget, each coupling response is measured against zero coupling. The CKM sign change concerns the population mean. The individual sufficient condition yields a lower bound of 120 qualifying recipients out of 246. It does not locate their crossings or give an effect size. All reported uncertainty intervals for the grid are pointwise Monte Carlo intervals conditional on a fixed network.

## Files and units

| Files in tables/ | Interpretation |
| --- | --- |
| grid_batches.csv, grid_forward.csv | Eight batch means per network, input mass, coupling and budget, and two forward estimates per setting. Values are in percent. The five batch columns are zero coupling, full thinning, coupling, target-first thinning and upstream-first thinning. |
| scan.csv, counts.csv | Four networks, four input masses, seven weights including zero, and three budgets. G is the switching gain. T and L are losses at the target and upstream. Tr and Lr reverse the order of attribution. Net equals G minus both losses in percentage points. Empty conditional means denote empty groups. |
| seeds.csv, sensitivity.csv, reference_check.csv | Seed schedule, conditional replica shares and the two estimation approaches. Shared reverse seeds across coupling weights are intentional. Forward seeds are distinct. |
| magnitude_sums.csv, magnitude.csv | Fractional membership contributions and their weighted summaries for 15 datasets. For each scenario and budget, weight by the gain or loss of a slot divided by the shortlist size. Average waves and budgets within datasets before forming ratios over datasets. In the sums file the values are fractions. In the summary file mass is a fraction, down0 through down20 are percentages with declines above 0, 0.05, 0.10 or 0.20 percentage points, and net is in percentage points. The second reference shares the zero-coupling list. |
| coupled_detail.csv, coupled_runs.csv | Configuration and run metrics behind Table 2 and Table S11. Rank correlations are undefined when scores are constant. All 48 configurations per model enter shortlist means. J10 through J40 are Jaccard percentages. MAE_pp is in percentage points. |
| dataset_means.csv, LT_batches.csv, elapsed.csv | Dataset means across models, batch-level LT contributions in probability units, and matched-time performance. Timing errors are in percentage points. A single reverse pass serves three budgets. |
| screen.csv, screen_margins.csv | Counts of records excluded by the deterministic screen. The margins are in percentage points and both signs must exceed the margin. |
| two_site.csv, two_site_stability.csv | Paired outcomes on five fixed rosters and within-roster repeatability. Gains are in percentage points. Treat paired runs within a roster as repeated measurements. Average the two Kapferer waves before averaging four datasets. |
| defense_by_source.csv, contrasts.csv | Deployment means on sources and paired comparisons. Entry and blocking use loss reductions in percentage points. Detection is a percentage. This pooled contact benchmark has no layer-switching parameter. |
| ckm_coverage.json | Aggregate count of the sufficient path configurations from Theorem 2. |

## Using independently obtained network inputs

The aggregate checks do not need network files. To repeat the graph computations obtain the corresponding inputs under the terms of their providers. Graph processing retains observed endpoints of non-loop intralayer arcs and one inert state for a global isolate. Encode an undirected edge in both directions. Use zero-based state indices and consecutive physical indices. Save the following numeric arrays in data/ckm.npz, data/aarhus.npz, data/eu.npz and data/london.npz.

| Key | Meaning |
| --- | --- |
| o | Integer physical owner for each state. Each observed physical node and layer pair appears once. |
| u, v, w | Integer source and target state indices and positive raw weights for intralayer arcs only. |
| n | Scalar integer physical population size including isolates. |

The four indexed input sizes (physical nodes, states, directed arcs) are CKM (246, 679, 1551), CS-Aarhus (61, 224, 1240), EU air (450, 2067, 7176) and London (369, 399, 882). Array ordering affects a seeded replay. The files under tables/ support numerical verification without obtaining the exact input ordering.

```sh
python -B coverage_count.py data/ckm.npz
python -B scan.py --data data --out results/cells
python -B summarize_scan.py --cells results/cells --out results
```

The first command is a structural count. The last two commands require the independently obtained graphs and run or summarize the full simulation grid. Use a fresh output directory for a new campaign. The aggregate release supports verification of summary statistics. It does not include the individual data needed to regenerate initial membership assignments or the original training pipelines of external baselines.
