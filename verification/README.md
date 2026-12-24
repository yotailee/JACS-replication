# Reproducing the identification and decision analyses

Run the commands from the repository root. Use the main requirements file for numerical checks and CPU PyTorch 2.6.0 for neural inference or fitting. The study used Python 3.11.6 on Windows. Set the output arguments to fresh local directories. Code for generating new samples is separate from the default checks.

## Reproduction map

| Location | Inputs and command | What can be checked |
|---|---|---|
| Table 1 and Table S18 | [Input preparation](../preprocessing/README.md) | Ordered identification graphs and counts for the defense data. Some files must be obtained separately. |
| Table 2, Tables S3, S4, S10 and S11 | `python -B verification/metrics.py` and `python -B check.py` | Recompute means and strict wins from zero_detail.csv and the two coupled tables. For repeated methods average each metric within a configuration first. Correlations can be missing for constant rankings. |
| Figs. S1, S10 and S11 | `python -B verification/figures.py redraw` | Static comparison, paired differences and Jaccard plots under redraw/en. |
| Sections 5.1, 5.2 and S17–S18, Figs. 3 and S17 | `python -B verification/diagnostics.py` and [grid instructions](../README.md) | Check S27 margins and weighting, S28 ordering, CKM signs and the plots. The optional cell-based check below regenerates both new diagnostic tables. |
| Section 5.4 | tables/elapsed.csv | Reaggregate matched-time errors. Runtimes are measurements on the original machine. |
| Section 6.2 and Supplementary Section 13 | tables/two_site.csv, two_site_stability.csv and streams.csv | Check the 60 paired outcomes, or replay from prepared graphs. No individual rosters are distributed. |
| Sections 6.3–6.6 and Table 3 | tables/defense_by_source.csv, additional_sources.csv, tables/contrasts.csv | Reconstruct paired source contrasts and bootstrap intervals. This does not regenerate the contact simulations, temporal tests or optimization benchmarks. |

### Paired comparisons and diagnostic tables

The 12 common defense sources support all five methods. Twitter and WesternPower have four each, with no IRS. Within each source average the eligible configurations within scene and then average scenes. For each task and comparator take JACS minus comparator in sorted source order, drop missing pairs, restart NumPy default_rng(1201) and average 10,000 samples of N sources with replacement. Use percentiles 2.5 and 97.5. The tie tolerance is 1e-9. Monitoring is a percentage. Other benefits are percentage points of normalized loss reduction.

In gap_batches.csv each row contains signed contributions to the entering minus leaving gap in percentage points for m=2. T and L are positive for larger losses among departures. Tr and Lr reverse the attribution order. For each order, form entrance plus and minus each other contribution within each batch. Check all eight pointwise lower limits at fixed lists. The intervals do not control simultaneous errors. For CKM use the original direction for signs, and reverse arcs only for the structural test. ckm_signs.csv counts strict positive then negative point estimates and the subset agreeing in both forward series. Both diagnostics can be regenerated from completed grid cells, kept locally or regenerated with scan.py.

~~~sh
python -B verification/diagnostics.py --data data --cells results/cells
~~~

### Optional LT replay

First export all 16 graphs as described in [preprocessing](../preprocessing/README.md). If a provider connection fails, repeat the same command. Verified downloads are cached. For offline use supply the matching ZIPs via --raw. The first command below only constructs roles. The next two simulate propagation and check their own outputs against the archived aggregates.

~~~sh
python -B verification/lt_replay.py --data data
python -B verification/lt_replay.py --simulate two-site --out results/sites
python -B verification/lt_replay.py --simulate magnitude --out results/membership
~~~

- streams.csv specifies the zero-based scenario index j and random streams. Physical indices follow the input node table sorted by numeric ID, then text. Order observed states by physical index and layer string. Order arcs by source then destination. The two-site experiment retains up to 96 active nodes in decreasing incident arc count, counting both ends and breaking ties by physical index. Restart default_rng(1337) to permute this frame per scenario. Consecutive disjoint source and target blocks have sizes 12 and 18, or 9 and 13 on each Kapferer wave. Each eligible source has equal weight. Enumerate all on each graph. For repeat r=0,...,11 score with 640 graphs per law using seed 420000+1000j+r. Break ties by lower index. On 4,096 fresh coupled graphs at seed +400, compare no intervention and the two pairs. A protected site stops the reverse path. Within-roster repeats are dependent through the roster. Average the two Kapferer waves before averaging the four datasets.
- For each budget m=1,2,5 the original forward runs use reference_base+m for both zero and coupled primary references. The second coupled run adds 88888. Each uses max(32768,64N) trajectories. For each of eight 320-draw paired batches use 628000+100j+batch. These streams differ from the separate four-network grid. Round reference risks to 12 decimals, share ties at ceil(N/5), and compute positive membership differences separately for entries and exits. For shared membership use the smaller coupled membership for entries and the larger for exits. At a margin in percentage points test the net probability change against minus the margin divided by 100 with a 1e-12 boundary tolerance. Sum by membership and divide by list length. This yields the 288 rows in magnitude_sums.csv from 25,224 records. Normalize within datasets before taking the overall ratio. Pooled slots and the mean of within-dataset ratios are distinct checks.
- Forward reference arrays are saved locally for the optional scoring step below. Keep them outside the release. Small floating-point differences around ties can change exact replay on a different numerical stack.

## Matched LT baseline

[Ko et al.](https://doi.org/10.1007/s10618-025-01137-z) and the [authors' code](https://github.com/SojeongKim00/MONSTOR-plus) motivate this local multiplex adaptation. The two fitted parameter archives contain only numerical model tensors. They can be read with allow_pickle=False. No training inputs are needed for inference. Use the 16 test graphs above. The second command requires the local per-node reference arrays. It computes all 96 scores from saved predictions.

~~~sh
python -B verification/matched.py --data data --out results/predictions
python -B verification/metrics.py --predictions results/predictions --references results/membership/references
~~~

Training and testing both use total incoming mass 0.8 and raw interlayer weights 0 or 0.5. Omit cross-layer arcs at zero. Recompute weighted cycle features on each graph. Each network receives a model trained on the other fold. Both Kapferer waves stay together. Neither fold trained on humanHIV1, which uses the first eligible model (fold 0). For each scenario, restart the seed in streams.csv, draw 128 uniform subsets without replacement for each m in order, and use the same queries at both weights. Exclude queries seeding the recipient. The physical probability is interpolated by a learned sigmoid between the maximum of the previous physical probability and the largest predicted copy probability, and the maximum of this lower bound and the copy sum capped at one.

monstor_metrics.csv contains the 96 results for the two held-out models. The 48 configurations at each coupling weight share the seed-query schedule. The summary tables use these results for all MONSTOR+ comparisons.

### Optional refit

The 25 sources in the [catalog](../datasets/dataset_catalog.csv) cover identification and defense. The separate training inventory in training.json includes 14 of the 15 identification networks plus [Arabidopsis](https://github.com/CoMuNeLab/Arabidopsis-Multiplex) and [C. elegans](https://github.com/CoMuNeLab/C-elegans-Multiplex). Obtain those two genetic multiplexes from their providers according to their terms. Save the original ZIPs as data/extra/ARA.zip and data/extra/CEL.zip. The selection and ordering of tables are checked against SHA-256 digests of the study arrays. The zip_sha256 values identify historical standardized archives, not required provider ZIP hashes. Overrides for the other sources may be supplied as CODE.zip in the same directory. Source metadata and attribution for the 14 overlaps are in the catalog. Genetic networks are derived from BioGRID as described in the respective provider README files.

~~~sh
python -B verification/training_inputs.py --extra data/extra --out results/training
python -B verification/matched.py --train results/training --out results/models
python -B verification/matched.py --data data --models results/models --out results/refitted
~~~

Training keeps all historical layers of Kapferer together, retains observed endpoint states and uses numeric layer order. Test graphs use the study's wave splits, include inert states and use layer strings. Never substitute test arrays for training inputs. Each fold uses eight training networks, five historical budgets per network (listed individually), four seed queries per budget split evenly across couplings and 48 independent threshold vectors per query. Validation uses one separate seed set and 48 threshold vectors per budget, shared across the two weights. The training and validation horizons are 12 and 32 steps. Validate final physical probabilities outside the seed set at depths 4, 8, 12 and 16. Both folds selected 12. No held-out outcomes are used to select depth. Fold metadata record validation error, seeds and file digests. One CPU thread was used for training, two for inference. The original two-fold training schedule uses Adam at 0.002 with hidden width 16 for six epochs. CPU implementations and library versions may affect the fitted weights.

### Other baselines

baseline_versions.csv identifies the archived DeepIS training scripts and checkpoints, the two fitted MONSTOR+ parameter files and their evaluation scripts by SHA-256. DeepIS uses synthetic directed IC training graphs with 24–80 vertices, edge density sampled uniformly between 0.035 and 0.19, and transmission probabilities between 0.02 and 0.18. Seeds 51733 and 51734 control the two independent fits. Each used 48 training and 12 validation graphs, six seed queries per graph, 128 realizations per query and 24 epochs of Adam at 0.001. Test singletons cover every node. For m=2,5, eight circular permutations supply balanced seed blocks. For the coupled test, seed NumPy default_rng with the integer given by the first seven hexadecimal digits of SHA-256 of the UTF-8 concatenation of "coupled-DeepIS-", run number (1 or 2), dataset, wave and budget. The physical readout is one minus the product of copy escape probabilities. Synthetic-to-empirical transfer and this approximation remain limitations. Individual predictions, original DeepIS checkpoints, external training pipelines and private deployment logs are excluded. These methods can be checked at the aggregate level.
