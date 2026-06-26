# torrent-fingerprint (`torrent-fp`)

*Static torrent uploader fingerprinting for DFIR triage.*

`torrent-fp` fingerprints the **packager/uploader** of a `.torrent` file from its
structure alone — **without downloading any content**. A `.torrent` is just
metadata: it describes a payload but never contains it. *How* that metadata is
built — which software generated it, how piece sizes and padding are chosen, how
files are named and laid out, which trackers are attached, in what byte order the
bencode keys are written — forms a **signature of the tooling and habits of whoever
produced it**. Different packagers leave different signatures; the same packager
tends to leave the same one across many releases.

It turns those signatures into a similarity space so an investigator can:

- **cluster** an unlabeled corpus into distinct uploader signatures — *"how many
  separate packagers are behind these 500 torrents?"*
- **attribute** a suspect torrent to a known reference uploader, with a defensible,
  evidence-backed verdict;
- **triage** all torrents of a single work to find the candidate *original*
  packager among many re-posts.

> ### Scope & ethics
> The tool identifies **packagers/uploaders — not downloaders, and not real-world
> identities**. It produces an investigative *lead* ("these torrents were likely
> made by the same toolchain/person"), never an identity. Only `.torrent`
> **metadata** is ever fetched; payload content is never downloaded. It is built
> for authorized DFIR / security-research use on small, single-machine corpora.

---

## Install

Requires Python ≥ 3.11.

```bash
git clone https://github.com/miloszwielgus/torrent-fingerprint.git
cd torrent-fingerprint
python -m venv .venv && source .venv/bin/activate
pip install -e .          # add  .[labels]  for the archive.org fetcher
```

This exposes the `torrent-fp` console script.

## Quickstart

Build a labeled evaluation corpus (only `.torrent` metadata is fetched, never
ISOs), extract features, and see the tool recover the publishers with no labels:

```bash
# 1. fetch a labeled corpus from 7 Linux-distro projects (each project = one uploader)
torrent-fp fetch-distros --limit 15 --output demo/corpus --labels-out demo/labels.json

# 2. parse every .torrent and extract forensic features
torrent-fp ingest demo/corpus --labels demo/labels.json -o demo/features.json

# 3. cluster into uploader signatures using NO labels
torrent-fp cluster demo/features.json --min-cluster-size 3 --epsilon 0.40

# 4. score the clustering against ground truth (ARI / AMI)
torrent-fp validate demo/features.json --labels demo/labels.json --min-cluster-size 3 --epsilon 0.40
```

On this corpus the blind clustering reaches **ARI 0.965 / AMI 0.976** — 7
publishers recovered from 7. Attribute a suspect torrent to a known uploader:

```bash
torrent-fp attribute suspect.torrent -r demo/features.json
```

A full timed walkthrough (with explanations of every command) is in
[`demo/DEMO.md`](demo/DEMO.md).

---

## How it works

### Two hash-protected zones

The core insight is that a `.torrent` has two zones with very different trust
properties:

| Zone | Contents | Trust |
|------|----------|-------|
| **Inner** (`info` dict) | name, file list, piece length, padding, `source`, `private`, **info-dict key ordering** | **Hash-protected.** The info-hash is `SHA1(info)`, so any change alters the torrent's identity. This is the *original packager's* work and cannot be forged. |
| **Outer** dict | `announce`/trackers, `created by`, `creation date`, `comment`, `encoding`, outer key ordering | **Site-editable.** Any index can rewrite it, and magnet links + DHT (BEP-9) never transfer it at all. |

This is what makes attribution honest on real-world pirate data: The Pirate Bay is
magnet-only (genuine inner dict, no outer fields), re-indexers like nyaa.si rewrite
the outer dict but preserve the inner one, and archive.org rebuilds the whole info
dict (fully synthetic). The tool classifies each torrent's **provenance**
(`original` / `reindexed` / `magnet` / `rehost`) and restricts every comparison to
the feature zones that source actually preserved.

### Pipeline

```
.torrent ─parse─► features ─IDF×prior─► weighted vectors ─cosine─► HDBSCAN ─► clusters
                     │                                              └─► attribute / triage
                     └─► provenance classification (gates which features are trusted)
```

1. **Parse** — a custom bencode decoder (*not* a third-party torrent library)
   because key insertion order is itself a feature; the info-hash is computed over
   the exact original info bytes.
2. **Features** — six extractors (toolchain, pieces, padding, announce, naming,
   timestamps) emit a flat feature dict.
3. **Weighting** — each feature value's weight is `IDF(rarity) × category_prior`,
   where the prior encodes forensic domain knowledge
   (`toolchain 3.0 > tracker 2.0 > habit/pieces/padding 1.5 > naming/content/timestamp 1.0 > structure 0.5`).
4. **Clustering** — cosine distance → **HDBSCAN** (precomputed matrix) with a
   custom `--epsilon` union-find post-merge.
5. **Attribution** — one-to-many ranking with an **open-set guard**: a verdict
   requires ≥ 2 distinctive (rare, IDF ≥ log 4) shared features, so the tool
   *abstains* rather than falsely attributing an out-of-corpus query. Optional
   logistic calibration adds a `P(same-uploader)` column.

### Validation

Clustering is scored against ground-truth labels with **ARI / AMI**; attribution
with **leave-one-out** top-1 / coverage / precision (`validate` and `tune`).

| Corpus | What it tests | Result |
|--------|---------------|--------|
| Linux distros (7 publishers, full fingerprint) | Real toolchain variance, perfect labels | **ARI 0.965 / AMI 0.976**; LOO **100%** |
| distros, inner-only (sim. re-index/magnet) | Degraded source | LOO **75 / 12 / 100** |
| distros, toolchain collapsed | Hardest realistic loss | LOO **94 / 23 / 100** |
| nyaa.si (11 similar re-indexed groups) | Worst realistic case | LOO **80 / 73 / 88** |

As the source degrades, the open-set guard keeps **precision high (88–100%) by
abstaining when uncertain** — the correct forensic trade-off. Even with *all*
tracker features ablated, clustering still works via the bencode key-ordering
signal, so it genuinely fingerprints the toolchain rather than grouping by tracker.

---

## CLI

| Command | Purpose |
|---------|---------|
| `ingest <dir>` | Parse a directory of `.torrent` files, extract features, write `features.json` (optionally `--labels`). |
| `cluster <features.json>` | HDBSCAN clustering into uploader signatures (`--min-cluster-size`, `--epsilon`, `--method`). |
| `compare <a> <b>` | Score similarity between two torrents with an explainable breakdown. |
| `report <features.json>` | Per-cluster signatures + cross-cluster links; optional CSV export. |
| `attribute <query…> -r <ref.json>` | One-to-many attribution; provenance-aware; open-set guard; `--calibrate` adds `P(same)`. |
| `triage <features.json>` | Single-work triage: collapse re-posts, group signatures, flag candidate originals. |
| `validate <features.json> -l <labels>` | Score clustering vs ground truth (ARI/AMI + purity). |
| `tune <features.json>` | Sweep `min_cluster_size` × `epsilon`, report best ARI. |
| `fetch-distros` / `fetch-nyaa` / `fetch-labels` | Build labeled evaluation corpora. |

## Project layout

```
torrent_fp/
├── parser.py        bencode decode/encode, info-hash, TorrentRecord
├── features/        6 extractors (toolchain, pieces, padding, announce, naming, timestamps)
├── weighting.py     IDF × category-prior term weighting
├── similarity.py    feature matrix, pairwise/pair cosine, explainable diffs
├── clustering.py    HDBSCAN (precomputed cosine) + epsilon union-find post-merge
├── provenance.py    zone map + provenance classification + zone filtering
├── attribution.py   one-to-many ranking, open-set guard, logistic calibrator
├── reports.py       rich cluster/compare reports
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
