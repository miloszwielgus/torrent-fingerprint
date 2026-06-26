# torrent-fingerprint (`torrent-fp`)

Static torrent uploader fingerprinting for DFIR triage.

`torrent-fp` identifies the packager of a `.torrent` file from its structure,
without downloading any content. A `.torrent` is metadata only: it describes a
payload but never contains it. The way that metadata is built (which software
generated it, how piece sizes and padding are chosen, how files are named and laid
out, which trackers are attached, the byte order of the bencode keys) is a
signature of the tooling and habits of whoever produced it. Two different packagers
usually leave two different signatures, and the same packager tends to leave the
same signature across many releases.

The tool turns those signatures into a similarity space so you can:

- **cluster** an unlabeled corpus into uploader signatures ("how many separate
  packagers are behind these 500 torrents?"),
- **attribute** a suspect torrent to a known reference uploader, with the shared
  features that drove the match,
- **triage** every torrent of a single work to find the candidate original
  packager among the re-posts.

## Scope and ethics

This identifies packagers, not downloaders and not real-world identities. The
output is an investigative lead ("these torrents were probably made by the same
toolchain or person"), not an identification. Only `.torrent` metadata is ever
fetched; payload content is never downloaded. It is meant for authorized DFIR and
security-research use on small, single-machine corpora.

## Install

Requires Python 3.11 or newer.

```bash
git clone https://github.com/miloszwielgus/torrent-fingerprint.git
cd torrent-fingerprint
python -m venv .venv && source .venv/bin/activate
pip install -e .          # add .[labels] for the archive.org fetcher
```

This installs the `torrent-fp` command.

## Quickstart

Build a labeled corpus (only `.torrent` metadata is fetched, never ISOs), extract
features, and recover the publishers with no labels:

```bash
# 1. fetch a labeled corpus from 7 Linux-distro projects (each project = one uploader)
torrent-fp fetch-distros --limit 15 --output demo/corpus --labels-out demo/labels.json

# 2. parse every .torrent and extract features
torrent-fp ingest demo/corpus --labels demo/labels.json -o demo/features.json

# 3. cluster into uploader signatures using no labels
torrent-fp cluster demo/features.json --min-cluster-size 3 --epsilon 0.40

# 4. score the clustering against the ground-truth labels
torrent-fp validate demo/features.json --labels demo/labels.json --min-cluster-size 3 --epsilon 0.40
```

On this corpus the blind clustering reaches ARI 0.965 / AMI 0.976, recovering 7
publishers out of 7. To attribute a suspect torrent to a known uploader:

```bash
torrent-fp attribute suspect.torrent -r demo/features.json
```

A timed walkthrough with every command explained is in
[`demo/DEMO.md`](demo/DEMO.md).

## The two zones of a `.torrent`

A `.torrent` has two parts with very different trust properties.

The **inner** part is the `info` dictionary: the file name, file list, piece
length, padding, `source`, `private` flag, and the order its keys are stored in.
The info-hash is `SHA1(info)`, so changing anything here changes the torrent's
identity. This is the original packager's work and cannot be altered without
producing a different torrent.

The **outer** part is everything else: `announce`/trackers, `created by`,
`creation date`, `comment`, `encoding`, and the outer key order. Any index can
rewrite it, and magnet links and DHT (BEP-9) never carry it at all.

That split is why attribution holds up on real-world data. The Pirate Bay is
magnet-only, so you get a genuine inner dict and no outer fields. Re-indexers like
nyaa.si rewrite the outer dict but keep the inner one. archive.org rebuilds the
whole info dict, so its fingerprint is synthetic and unusable for attribution. The
tool classifies each torrent's provenance (`original`, `reindexed`, `magnet`,
`rehost`) and only compares the feature zones that source preserved, so a match is
never driven by a site's rewritten fields.

## Features from the info dict

Because the inner zone is hash-protected, these are the forgery-resistant features.
They are the ones that survive on magnet and re-indexed sources.

**Toolchain** (`features/toolchain.py`)
- `info_key_order` — the order the bencode keys appear in the `info` dict. Set by
  the creation software and not normally touched afterwards, so it is the strongest
  toolchain tell.
- `has_source` — whether a `source` tag is present (often a private-tracker marker).
- `is_private` — the `private` flag.

**Pieces** (`features/pieces.py`)
- `piece_length`, `piece_length_log2`, `is_piece_length_pow2` — the chosen piece
  size and whether it is a power of two.
- `piece_count`, `total_size`, `piece_size_ratio` — piece size relative to the
  payload, reflecting how the tool picks piece length.

**Padding** (`features/padding.py`)
- `has_padding`, `has_v2_padding` — v1 `.pad/` directories vs. the v2 attribute flag.
- `padding_dir`, `padding_naming`, `padding_count`, `padding_ratio` — how padding
  files are named and how much padding is used.

**Naming and layout** (`features/naming.py`)
- `separator`, `case_style`, `tag_format` — dot vs. underscore vs. dash, casing,
  bracket vs. paren vs. dash-suffix tagging.
- `group_tag_style`, `has_crc_tag` — where the group tag sits (`[Group]` prefix vs.
  `-GROUP` suffix) and whether a CRC32 tag is present.
- `max_depth`, `depth_bucket`, `file_count_bucket`, `avg_name_length`,
  `primary_ext` — directory shape and content type.
- `has_sample_dir`, `has_subs_dir`, `codec_tags`, `quality_tags` — scene/fansub
  packaging habits.

Outer-zone features (created-by string, outer key order, trackers, timestamps) are
also extracted, but only used when the source preserved them. Content-correlated
features such as a full name skeleton or a piece-count bucket were tested and
dropped, because they split a single publisher who releases different kinds of
content.

## How it works

```
.torrent -> parse -> features -> IDF x prior -> weighted vectors -> cosine -> HDBSCAN -> clusters
                        |                                                       └-> attribute / triage
                        └-> provenance classification (gates which features are trusted)
```

1. **Parse** uses a custom bencode decoder rather than a third-party torrent
   library, because key insertion order is itself a feature and the info-hash must
   be taken over the exact original info bytes.
2. **Features** come from six extractors (toolchain, pieces, padding, announce,
   naming, timestamps).
3. **Weighting** gives each feature value a weight of `IDF(rarity) x category_prior`.
   IDF down-weights values every torrent shares; the prior encodes domain knowledge
   (`toolchain 3.0 > tracker 2.0 > habit/pieces/padding 1.5 > naming/content/timestamp 1.0 > structure 0.5`).
4. **Clustering** runs HDBSCAN on a precomputed cosine-distance matrix, with a
   custom `--epsilon` union-find post-merge step.
5. **Attribution** ranks a query against a labeled reference. A verdict requires at
   least 2 distinctive (rare, IDF >= log 4) shared features, so a single
   coincidental match does not produce an attribution; the tool abstains instead.
   `--calibrate` adds a fitted `P(same-uploader)` column.

## Validation

Clustering is scored against ground-truth labels with two standard metrics:

- **ARI** (Adjusted Rand Index): agreement between the clustering and the true
  grouping, corrected for chance. 1.0 is perfect, 0.0 is random.
- **AMI** (Adjusted Mutual Information): same idea from an information-theory angle.

On the distro corpus (7 publishers, full fingerprints): **ARI 0.965, AMI 0.976**.

Attribution is scored leave-one-out: each torrent is removed, then attributed
against the rest. Three numbers describe the result:

- **Top-1**: of the queries it answered, the share whose top candidate was the
  correct uploader.
- **Coverage**: the share of queries it gave any verdict on (rather than abstaining).
- **Precision**: of the verdicts it gave, the share that were correct.

| Corpus | Source quality | Top-1 | Coverage | Precision |
|--------|----------------|------:|---------:|----------:|
| distros, full fingerprint | original | 100% | 100% | 100% |
| distros, inner-only | simulated re-index / magnet | 75% | 12% | 100% |
| distros, toolchain collapsed | shared client | 94% | 23% | 100% |
| nyaa.si, 11 similar groups | re-indexed | 80% | 73% | 88% |

The pattern: with a full original source, attribution is near-perfect. As the
source degrades, coverage drops because the open-set guard abstains more, but
precision stays high (88–100%). For triage that is the right trade-off, since a
missed lead is cheaper than a false one. Note that even with all tracker features
removed, clustering still works on the bencode key-order signal alone, so it is
fingerprinting the toolchain rather than just grouping by tracker URL.

(The earlier archive.org ceiling of ARI ~0.53 turned out to be a property of the
data, not the tool: archive.org makes every torrent with identical software, so
there is no toolchain variance to find, and its "collections" are topical rather
than per-uploader.)

## CLI

| Command | Purpose |
|---------|---------|
| `ingest <dir>` | Parse a directory of `.torrent` files, extract features, write `features.json` (optionally `--labels`). |
| `cluster <features.json>` | HDBSCAN clustering into uploader signatures (`--min-cluster-size`, `--epsilon`, `--method`). |
| `compare <a> <b>` | Score similarity between two torrents with a feature breakdown. |
| `report <features.json>` | Per-cluster signatures and cross-cluster links; optional CSV export. |
| `attribute <query...> -r <ref.json>` | One-to-many attribution; provenance-aware; open-set guard; `--calibrate` adds `P(same)`. |
| `triage <features.json>` | Single-work triage: collapse re-posts, group signatures, flag candidate originals. |
| `validate <features.json> -l <labels>` | Score clustering against ground truth (ARI/AMI plus per-uploader purity). |
| `tune <features.json>` | Sweep `min_cluster_size` x `epsilon`, report the best ARI. |
| `fetch-distros` / `fetch-nyaa` / `fetch-labels` | Build labeled evaluation corpora. |

## Project layout

```
torrent_fp/
├── parser.py        bencode decode/encode, info-hash, TorrentRecord
├── features/        6 extractors (toolchain, pieces, padding, announce, naming, timestamps)
├── weighting.py     IDF x category-prior term weighting
├── similarity.py    feature matrix, pairwise/pair cosine, explainable diffs
├── clustering.py    HDBSCAN (precomputed cosine) + epsilon union-find post-merge
├── provenance.py    zone map + provenance classification + zone filtering
├── attribution.py   one-to-many ranking, open-set guard, logistic calibrator
├── reports.py       cluster/compare reports
├── labeling.py      corpus fetchers + label builder
└── cli.py           click command surface
```

## Testing

```bash
pip install pytest
pytest
```

## License

[MIT](LICENSE)
