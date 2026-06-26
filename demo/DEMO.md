# torrent-fp — 5–10 minute demo plan

A timed walkthrough for presenting the tool live. Every command below has been
run end-to-end against the bundled `demo/` corpus and produces the output
described.

> The `demo/` data (corpus, labels, feature JSONs) is **fetched, regenerable
> data** and is git-ignored — only this `DEMO.md` is tracked. Rebuild it with the
> pre-flight commands below if it's missing.

```
demo/
├── corpus/                         # 77 .torrent files, one subdir per publisher (the unlabeled input)
├── labels.json                     # info_hash → publisher (ground truth, for scoring only)
├── features.json                   # extracted feature vectors for all 77 (the main artifact)
├── reference_heldout/              # corpus minus the suspect file
└── reference_heldout_features.json # features for the held-out reference (for honest attribution)
```

---

## Pre-flight (once, before presenting)

```bash
cd /Users/miloszw/Repos/dfir/torrent_projekt
source .venv/bin/activate     # puts `torrent-fp` on PATH so commands stay short on screen
```

Everything is already built. Only rebuild if `demo/` is missing:

```bash
torrent-fp fetch-distros --limit 15 --output demo/corpus --labels-out demo/labels.json
torrent-fp ingest demo/corpus --labels demo/labels.json -o demo/features.json
```

- `fetch-distros` — downloads `.torrent` metadata (never ISOs) from 7 Linux-distro projects; each project is a known-good "uploader" label.
- `ingest` — parses every `.torrent`, extracts the forensic features, writes one JSON with all vectors.

To rebuild the held-out reference used in beat 5:

```bash
cp -r demo/corpus demo/reference_heldout
rm -f demo/reference_heldout/kali/kali-linux-2026.2-vmware-amd64.7z.torrent
torrent-fp ingest demo/reference_heldout --labels demo/labels.json -o demo/reference_heldout_features.json
```

---

## The 5 beats (~8 min)

### 1 · The problem & the trick (90s — talk only)

- Investigator has the `.torrent` files of one pirated work. Who *packaged* it? A
  lead on the uploader — never a downloader, never a real identity. Metadata only,
  never content.
- The crux: the **info-hash protects the inner dict** (name/files/piece-length/
  padding/key-order) → that's the original packager's and **unforgeable**. The
  outer dict (trackers, created-by) is site-editable and absent from magnets.
  Provenance decides which features you're allowed to trust.

### 2 · One file → a fingerprint (60s)

```bash
torrent-fp ingest demo/corpus/kali --no-recursive -o /tmp/one.json
python -m json.tool /tmp/one.json | grep -A25 '"features"' | head -28
```

- `ingest … --no-recursive` — parses just the Kali folder (no subdirs) so you get one record to show.
- `python -m json.tool … | grep` — pretty-prints the JSON and shows the `features` block.

Point at `top_key_order`, `tracker_domains`, the naming pattern: "that key-ordering
is the toolchain signature — no torrent library exposes it, so we wrote our own
bencode parser to preserve it."

### 3 · The headline: blind clustering recovers the packagers (2 min)

```bash
torrent-fp cluster demo/features.json --min-cluster-size 3 --epsilon 0.40
torrent-fp validate demo/features.json --labels demo/labels.json --min-cluster-size 3 --epsilon 0.40
```

- `cluster` — runs HDBSCAN on the 77 feature vectors **using no labels**; groups
  them into uploader signatures purely from structure. `--min-cluster-size 3` =
  need ≥3 torrents to form a group; `--epsilon 0.40` = merge groups within 0.40
  cosine distance.
- `validate` — overlays the ground-truth `labels.json` and scores the clustering
  with ARI/AMI plus a per-publisher purity table.

**Money line:** `ARI 0.965 / AMI 0.976` — 7 publishers recovered from 7, 6/7 at
100% purity. Hard case: **almalinux vs rocky** (both RHEL clones) separate cleanly
because their *toolchains* differ (mktorrent vs torrenttools).

### 4 · It's not fragile (60s)

```bash
torrent-fp tune demo/features.json --labels demo/labels.json --min-cluster-sizes 3 --epsilons "0.0,0.2,0.4,0.6"
```

- `tune` — sweeps the listed hyperparameters, printing clusters/noise/ARI/AMI for
  each so you can see the stable region rather than one cherry-picked setting.

ARI holds **0.965 across ε 0.4–0.6** — a flat plateau. Matters because a real
unlabeled corpus can't be tuned against truth.

### 5 · Attribution + the open-set guard (2 min — the payoff)

```bash
torrent-fp attribute demo/corpus/kali/kali-linux-2026.2-vmware-amd64.7z.torrent -r demo/reference_heldout_features.json
```

- `attribute <suspect> -r <reference>` — ranks which known uploader the suspect file
  most resembles. We point it at `reference_heldout_features.json` (the suspect's
  own file removed), so this is an **honest, leave-one-out** test, not self-matching.

**Talk to the output:** kali → `strong` (5 distinctive shared features, matching a
*different* kali file); every other publisher → `none` with **0 distinctive
matches**. A verdict needs ≥2 rare corroborating features, so the tool **abstains
rather than false-attribute**. Close on the degradation map: full source ≈100%
precision, and even on hard re-indexed corpora it keeps ~88% precision *by
abstaining when unsure* — the right forensic trade-off.

---

## Closing line (optional)

"Static, interpretable, every verdict shows its evidence — and it knows when to say
'I don't know.' No prior work does structural `.torrent` clustering by packager;
it's a novel niche."
