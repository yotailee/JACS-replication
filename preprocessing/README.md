# Input reconstruction

Run commands from the project root with Python 3.11 and the packages in [requirements.txt](../requirements.txt). The scripts here only process network inputs. They do not simulate propagation or train models.

## Table 1 and the four-network LT scan

```sh
python -B preprocessing/export.py --bundled
python -B preprocessing/export.py --fetch
python -B preprocessing/export.py --all --fetch
```

These are independent options. The first processes ten bundled networks offline. The second builds CKM, CS-Aarhus, EU air and London. The third prepares all 16 scenarios. Before requesting external data, review the [provider terms](../datasets/LICENSES.md), including EU Air restrictions. The download option uses the pinned CoMuNeLab archives in [identification.csv](../datasets/identification.csv) and checks member hashes before saving missing ZIPs under `data/sources/`.

For a fully local run, place the ZIPs in one folder and use `python -B preprocessing/export.py --all --raw path/to/archives --out data`. The loader matches one archive per primary edge file and rejects ambiguous copies. Study ZIPs and pinned downloads are interchangeable when the primary table hashes agree. When no matching local ZIP exists, included sources use their bundled copies. Omit `--fetch` to prohibit network access.

The default output is `data/<scenario>.npz`. Identical files are accepted on repeat runs. Choose a new destination to preserve conflicting outputs. Use `--force` only when you intend to replace them.

### Ordering and checks

1. Read node and layer identifiers from the primary tables, keeping the two Kapferer waves separate. Sort node IDs numerically where possible. Remove loops and collapse exact duplicates within a layer. Keep the original positive weight. Add the reciprocal arc for an undirected edge.
2. Create observed endpoint states only. Give a globally isolated physical node one inert state. Order states by physical index, then by the original layer ID as a string. Sort arcs by source and destination state indices. Do not add replica arcs or normalize weights before the LT sampler runs.
3. Store the physical owner vector `o`, source and destination vectors `u` and `v` (little-endian int64), the raw weights `w` (float64) and the physical population `n` (scalar int32). The digest covers these five arrays in that order, including data types and shapes. See `graph_digest` in [network.py](network.py).
4. Compare the exported graph with [state_graphs.csv](../datasets/state_graphs.csv). The four scan graphs were checked array by array against the archived LT inputs. The remaining scenarios were checked against the original graph builder. The ordered array hash is independent of ZIP compression and timestamps.

## Table S18 inputs

The four overlapping defense sources use the corresponding Table 1 inputs. For the ten additional sources, obtain the files listed in [checksums.csv](../datasets/checksums.csv) following the [catalog](../datasets/dataset_catalog.csv) and provider terms. Reproduce the file paths under `data/defense/` or supply another root with `--raw`. For example, Copenhagen uses `Copenhagen/cns_calls.zip` and `Copenhagen/cns_sms.zip`. The three small social archives use the standard Netzschleuder CSV ZIP download. Check the upstream versions if any whole-file checksums differ.

```sh
python -B preprocessing/defense.py Copenhagen MathOverflow
python -B preprocessing/defense.py --raw data/defense
```

Select sources by their case-sensitive IDs, or omit them to check all ten. The script checks 15 external files and reports counts for 16 configurations. It compares the layer pairs, recomputes the three disjoint Twitter samples in their original order and verifies the six temporal windows with a 14-day history and 14-day test interval. It writes no individual identifiers or rosters. It does not implement the external baselines, assign intervention roles or estimate payoffs.
