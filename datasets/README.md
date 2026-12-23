# Network data

[Network catalog](dataset_catalog.csv) · [Input checksums](checksums.csv) · [Licenses and citations](LICENSES.md) · [Preprocessing](../preprocessing/README.md)

The catalog identifies **25 distinct sources**. Table 1 uses 15 networks in 16 scenarios. Table S18 uses 14 sources, four of which also occur in Table 1 (CKM, CS-Aarhus, Kapferer and Lazega). Repeated rows describe waves, time windows, layer pairs or disjoint subgraphs. Count unique `source_id` values when counting data sources. The two Kapferer waves share an archive. The cross-wave test uses the first for design and the second for evaluation.

## Data supplied with this release

The [raw](raw/) directory contains the original analysis tables for ten networks in compact ZIP packages. The packages preserve the primary tables and provider license notices. They exclude system metadata, unrelated files and alternative networks. Each package has its own source and citation information. Pierre Auger has no node key. The 514 anonymous IDs are reconstructed from the endpoints. The 325 Bos node IDs in the actual node table determine the population despite the historical file name.

The other five Table 1 networks come from fixed CoMuNeLab revisions. The export script can retrieve them after you review the [terms](LICENSES.md). For table verification, the 44 primary files in [members.csv](members.csv) have identical SHA-256 digests in the study inputs and the pinned upstream versions. A provider ZIP can have a different outer digest because of directory names, auxiliary files or timestamps. The exporter compares the contents it reads.

## Interpreting the files

| File | What it records |
| --- | --- |
| [dataset_catalog.csv](dataset_catalog.csv) | Source and scenario IDs, paper locations, references, provider links, terms, selected layers, windows and counts |
| [identification.csv](identification.csv) | Loader configuration for the 16 scenarios, including exact provider archives and expected network sizes |
| [members.csv](members.csv) | File names, sizes and hashes of the actual node, layer and edge tables |
| [state_graphs.csv](state_graphs.csv) | Physical population, number of layer states, intralayer arcs and ordered array digest for each export |
| [checksums.csv](checksums.csv) | SHA-256 digests for the 30 original input files and ten included packages. Original file names are retained for provenance. |
| [LICENSES.md](LICENSES.md) | Per-source attribution and redistribution information |

For Table 1, edge counts exclude loops and repeated relations and count undirected edges once per layer. Converted graphs encode each undirected edge as two arcs. Table S18 includes three single-archive social examples in which the first two layers are retained. For a static multilayer row, a plus sign separates counts by layer. For timed data it separates design and test event counts. Nodes span the whole window. All dated windows use UTC and exclude the upper endpoint. The Twitter input is a historical adjacency file. Its recorded address may no longer respond, so use the file digest to check provenance. Do not substitute another Twitter graph.

The additional defense sources are linked only. Use the paths in the `file` column of [checksums.csv](checksums.csv) relative to the folder passed to `defense.py --raw`. Keep all downloaded files and generated arrays outside this directory. Only derived, aggregate study results are stored in [tables](../tables/).
