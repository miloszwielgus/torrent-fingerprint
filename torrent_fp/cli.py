import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import click
import numpy as np
from rich.console import Console
from rich.progress import track
from rich.table import Table
from rich.panel import Panel
from rich import box

from .parser import parse_torrent, TorrentRecord
from .features import extract_all
from .weighting import compute_idf
from .similarity import build_matrix, pairwise_similarity, score_pair, explain_pair
from .clustering import cluster
from .reports import print_cluster_report, print_compare_report

console = Console()


def _load_features(path: str) -> tuple[list[dict], list[dict]]:
    """Returns (records_as_dicts, features_list)."""
    data = json.loads(Path(path).read_text())
    records = data['torrents']
    features = [r['features'] for r in records]
    return records, features


def _record_to_dict(record: TorrentRecord, features: dict, label: str | None = None) -> dict:
    d: dict = {
        'path': record.path,
        'info_hash': record.info_hash,
        'name': record.name,
        'features': features,
    }
    if label is not None:
        d['label'] = label
    return d


class _RecordView:
    """Lightweight view used by report functions."""
    def __init__(self, d: dict):
        self.path = d['path']
        self.name = d['name']
        self.info_hash = d['info_hash']
        self.label = d.get('label')


@click.group()
def main() -> None:
    """Torrent uploader fingerprinting toolkit."""


# ── ingest ────────────────────────────────────────────────────────────────────

@main.command()
@click.argument('directory', type=click.Path(exists=True, file_okay=False))
@click.option('--output', '-o', default='features.json', show_default=True)
@click.option('--recursive/--no-recursive', default=True, show_default=True)
@click.option('--labels', '-l', default=None, type=click.Path(exists=True),
              help='labels.json ({info_hash: uploader}) from fetch-labels.')
def ingest(directory: str, output: str, recursive: bool, labels: str | None) -> None:
    """Parse a directory of .torrent files and extract features."""
    pattern = '**/*.torrent' if recursive else '*.torrent'
    paths = list(Path(directory).glob(pattern))

    if not paths:
        console.print(f'[yellow]No .torrent files found in {directory}[/yellow]')
        sys.exit(1)

    label_map: dict[str, str] = {}
    if labels:
        label_map = json.loads(Path(labels).read_text())
        console.print(f'Loaded {len(label_map)} labels from {labels}')

    results: list[dict] = []
    errors = 0

    for p in track(paths, description='Ingesting…'):
        try:
            record = parse_torrent(p)
            features = extract_all(record)
            lbl = label_map.get(record.info_hash)
            results.append(_record_to_dict(record, features, label=lbl))
        except Exception as exc:
            console.print(f'[red]Skip {p.name}: {exc}[/red]')
            errors += 1

    labeled_count = sum(1 for r in results if r.get('label'))
    payload: dict[str, Any] = {
        'version': '0.1.0',
        'count': len(results),
        'labeled': labeled_count,
        'torrents': results,
    }
    Path(output).write_text(json.dumps(payload, indent=2))
    label_note = f', {labeled_count} labeled' if labeled_count else ''
    console.print(f'[green]Ingested {len(results)} torrents[/green]{label_note} → {output}  ({errors} errors)')


# ── cluster ───────────────────────────────────────────────────────────────────

@main.command('cluster')
@click.argument('features_file', type=click.Path(exists=True))
@click.option('--min-cluster-size', default=2, show_default=True,
              help='Min points to form a cluster.')
@click.option('--min-samples', default=None, type=int,
              help='Conservatism; defaults to min-cluster-size. Higher = more noise.')
@click.option('--epsilon', default=0.0, show_default=True, type=float,
              help='Merge clusters within this cosine distance. 0=strict, 0.5=loose.')
@click.option('--method', default='eom', show_default=True,
              type=click.Choice(['eom', 'leaf']),
              help='eom=variable-density (default), leaf=smallest stable clusters.')
@click.option('--output', '-o', default=None, help='Save cluster labels to JSON.')
def cluster_cmd(
    features_file: str,
    min_cluster_size: int,
    min_samples: int | None,
    epsilon: float,
    method: str,
    output: str | None,
) -> None:
    """Cluster the corpus into uploader signatures."""
    records, features_list = _load_features(features_file)

    if len(records) < 2:
        console.print('[red]Need at least 2 torrents to cluster.[/red]')
        sys.exit(1)

    console.print('Computing IDF weights…')
    idf = compute_idf(features_list)

    console.print('Building feature matrix…')
    matrix, _ = build_matrix(features_list, idf)

    console.print('Running HDBSCAN…')
    result = cluster(matrix, min_cluster_size=min_cluster_size,
                     min_samples=min_samples, epsilon=epsilon, method=method)

    rec_objs = [_RecordView(r) for r in records]
    print_cluster_report(rec_objs, result.labels, features_list, idf, result.n_clusters, result.n_noise)

    if output:
        groups: dict = defaultdict(list)
        for r, label in zip(records, result.labels):
            groups[int(label)].append(r['info_hash'])
        Path(output).write_text(json.dumps({'clusters': dict(groups)}, indent=2))
        console.print(f'\nCluster labels saved → {output}')


# ── compare ───────────────────────────────────────────────────────────────────

@main.command()
@click.argument('torrent_a', type=click.Path(exists=True))
@click.argument('torrent_b', type=click.Path(exists=True))
@click.option('--features', '-f', default=None, type=click.Path(exists=True),
              help='features.json for corpus IDF weights.')
def compare(torrent_a: str, torrent_b: str, features: str | None) -> None:
    """Score similarity between two individual .torrent files."""
    rec_a = parse_torrent(torrent_a)
    rec_b = parse_torrent(torrent_b)
    feat_a = extract_all(rec_a)
    feat_b = extract_all(rec_b)

    if features:
        _, corpus_features = _load_features(features)
        idf = compute_idf(corpus_features)
    else:
        idf = compute_idf([feat_a, feat_b])
        console.print('[dim]No corpus provided — using unweighted comparison.[/dim]')

    score = score_pair(feat_a, feat_b, idf)
    explanation = explain_pair(feat_a, feat_b, idf)
    print_compare_report(rec_a.name, rec_b.name, score, explanation)


# ── report ────────────────────────────────────────────────────────────────────

@main.command()
@click.argument('features_file', type=click.Path(exists=True))
@click.option('--top', default=5, show_default=True, help='Top signals per cluster.')
@click.option('--csv-dir', default=None, help='Directory to write per-cluster CSV files.')
def report(features_file: str, top: int, csv_dir: str | None) -> None:
    """Full corpus report: cluster signatures and cross-cluster links."""
    records, features_list = _load_features(features_file)
    idf = compute_idf(features_list)
    matrix, _ = build_matrix(features_list, idf)
    result = cluster(matrix)
    sim_matrix = pairwise_similarity(matrix)

    rec_objs = [_RecordView(r) for r in records]
    print_cluster_report(rec_objs, result.labels, features_list, idf, result.n_clusters, result.n_noise)
    _print_cross_cluster_links(records, result.labels, sim_matrix)

    if csv_dir:
        _write_csv_files(records, result.labels, features_list, csv_dir)
        console.print(f'\nCSVs written to {csv_dir}/')


# ── fetch-labels ──────────────────────────────────────────────────────────────

@main.command('fetch-labels')
@click.option('--uploaders', default=None,
              help='Comma-separated uploader names. Omit to auto-discover.')
@click.option('--query', default='format:"Archive BitTorrent" mediatype:texts',
              show_default=True, help='Search query for auto-discovery.')
@click.option('--min-items', default=5, show_default=True,
              help='Min items per uploader when auto-discovering.')
@click.option('--scan-limit', default=500, show_default=True,
              help='Items to scan when auto-discovering uploaders.')
@click.option('--limit', default=20, show_default=True,
              help='Max torrents to fetch per uploader.')
@click.option('--output', '-o', default='labeled_torrents', show_default=True,
              help='Directory to save torrents into <output>/<uploader>/')
@click.option('--labels-out', default='labels.json', show_default=True,
              help='Path for the output labels JSON.')
def fetch_labels(
    uploaders: str | None,
    query: str,
    min_items: int,
    scan_limit: int,
    limit: int,
    output: str,
    labels_out: str,
) -> None:
    """Download labeled .torrent files from Internet Archive.

    Torrents are saved to <output>/<uploader>/ and a labels.json mapping
    info_hash → uploader is written for use with 'ingest --labels'.

    \b
    Note: archive.org generates all its torrents with the same software,
    so 'created_by' features will be identical across uploaders. Discriminating
    signal comes primarily from naming patterns and content type.

    \b
    Example — fetch 30 torrents each from two known uploaders:
      torrent-fp fetch-labels --uploaders "user1,user2" --limit 30

    \b
    Example — auto-discover uploaders from texts category:
      torrent-fp fetch-labels --min-items 10 --limit 20
    """
    try:
        from .labeling import discover_uploaders, fetch_uploader_torrents, build_labels
    except ImportError as exc:
        console.print(f'[red]{exc}[/red]')
        sys.exit(1)

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if uploaders:
        target_uploaders = [u.strip() for u in uploaders.split(',') if u.strip()]
    else:
        console.print(f'Auto-discovering uploaders (scanning up to {scan_limit} items)…')
        found = discover_uploaders(query=query, min_items=min_items, scan_limit=scan_limit)
        if not found:
            console.print('[yellow]No uploaders found with enough items. Try lowering --min-items.[/yellow]')
            sys.exit(1)
        target_uploaders = [u for u, _ in found]
        console.print(f'Found {len(target_uploaders)} uploaders: {", ".join(target_uploaders[:8])}'
                      + ('…' if len(target_uploaders) > 8 else ''))

    console.print(f'\nFetching up to {limit} torrents each from {len(target_uploaders)} uploaders…')
    total = 0
    for uploader in track(target_uploaders, description='Downloading…'):
        paths = fetch_uploader_torrents(uploader, out_dir, limit=limit)
        console.print(f'  {uploader}: {len(paths)} torrents')
        total += len(paths)

    console.print('\nBuilding labels index…')
    labels = build_labels(out_dir)
    Path(labels_out).write_text(json.dumps(labels, indent=2))

    console.print(f'\n[green]Done.[/green] {total} torrents, {len(labels)} labeled entries → {labels_out}')
    console.print('\n[bold]Next steps:[/bold]')
    console.print(f'  torrent-fp ingest {output} --labels {labels_out}')
    console.print(f'  torrent-fp validate features.json --labels {labels_out}')


# ── triage ────────────────────────────────────────────────────────────────────

@main.command()
@click.argument('features_file', type=click.Path(exists=True))
@click.option('--min-cluster-size', default=2, show_default=True)
@click.option('--epsilon', default=0.4, show_default=True, type=float,
              help='Merge packaging signatures within this cosine distance.')
def triage(features_file: str, min_cluster_size: int, epsilon: float) -> None:
    """First-pass triage of a single-content corpus (all torrents of one work).

    Collapses byte-identical re-posts, then groups the rest into distinct
    packaging signatures so an investigator can see how many separate packagers
    are actually behind the torrents and which are the candidate originals.
    """
    from collections import Counter
    from .provenance import classify_provenance, apply_provenance_filter, reliability_note
    from .reports import _top_signals

    records, features_list = _load_features(features_file)

    # 1. collapse byte-identical torrents (same info-hash re-posted everywhere)
    seen: dict[str, list] = {}
    dup_total = 0
    for r, f in zip(records, features_list):
        h = r['info_hash']
        if h in seen:
            seen[h][2] += 1
            dup_total += 1
        else:
            seen[h] = [r, f, 1]
    drecs = [v[0] for v in seen.values()]
    dfeats = [v[1] for v in seen.values()]
    dcopies = [v[2] for v in seen.values()]

    provs = [classify_provenance(f) for f in dfeats]
    prov_counts = Counter(provs)

    console.print(Panel(
        f'[bold]{len(records)}[/bold] torrents  →  '
        f'[bold]{len(drecs)}[/bold] distinct info-hashes  '
        f'([dim]{dup_total} byte-identical re-posts collapsed[/dim])',
        title='Triage', box=box.ROUNDED))

    # provenance reliability summary
    prov_str = '  '.join(f'{k}:{v}' for k, v in prov_counts.most_common())
    console.print(f'  provenance: {prov_str}')
    usable = sum(v for k, v in prov_counts.items() if k != 'rehost')
    if prov_counts.get('rehost'):
        console.print(f'  [yellow]⚠ {prov_counts["rehost"]} content-rehosted — no original-packager signal; excluded from grouping.[/yellow]')
    if usable < 2:
        console.print('\n[red]Too few torrents carry a usable fingerprint to group.[/red]')
        return

    # 2. group the rest by packaging signature (provenance-aware features)
    keep = [i for i, p in enumerate(provs) if p != 'rehost']
    kfeats = [dfeats[i] for i in keep]
    filtered = apply_provenance_filter(kfeats)
    idf = compute_idf(filtered)
    matrix, _ = build_matrix(filtered, idf)
    result = cluster(matrix, min_cluster_size=min_cluster_size, epsilon=epsilon)
    labels = result.labels

    groups: dict[int, list[int]] = defaultdict(list)
    for local_i, lab in enumerate(labels):
        groups[int(lab)].append(keep[local_i])

    # each cluster is one signature; each noise point is its own unique signature
    n_signatures = result.n_clusters + result.n_noise
    console.print(f'\n[bold]{n_signatures} distinct packaging signatures[/bold] '
                  f'({result.n_clusters} shared, {result.n_noise} unique/singleton)\n')

    def _sig_rows(idxs: list[int]):
        feats_sub = [dfeats[i] for i in idxs]
        sigs = _top_signals(apply_provenance_filter(feats_sub), idf, top_n=4)
        return ', '.join(f'{s["feature"]}={s["value"]}' for s in sigs if s['weight'] > 0)

    t = Table(box=box.SIMPLE, show_header=True, header_style='bold')
    t.add_column('Signature'); t.add_column('Torrents', justify='right')
    t.add_column('Re-posts', justify='right'); t.add_column('Provenance', style='dim')
    t.add_column('Distinctive features', style='dim'); t.add_column('Sample', style='dim')

    sig_id = 0
    ordered = sorted((g for g in groups if g != -1), key=lambda g: -len(groups[g]))
    singletons = groups.get(-1, [])
    for g in ordered:
        idxs = groups[g]
        reposts = sum(dcopies[i] for i in idxs) - len(idxs)
        pv = '/'.join(sorted({provs[i] for i in idxs}))
        t.add_row(f'#{sig_id}', str(len(idxs)), str(reposts), pv,
                  _sig_rows(idxs)[:46], drecs[idxs[0]]['name'][:30])
        sig_id += 1
    for i in singletons:
        reposts = dcopies[i] - 1
        t.add_row(f'#{sig_id} [yellow]·[/yellow]', '1', str(reposts), provs[i],
                  _sig_rows([i])[:46], drecs[i]['name'][:30])
        sig_id += 1
    console.print(t)
    if singletons:
        console.print('\n  [dim]· singleton = unique fingerprint = candidate original packager (prioritize).[/dim]')


# ── attribute ─────────────────────────────────────────────────────────────────

@main.command()
@click.argument('queries', nargs=-1, required=True, type=click.Path(exists=True))
@click.option('--reference', '-r', required=True, type=click.Path(exists=True),
              help='Ingested features.json of LABELED reference torrents (ingest --labels).')
@click.option('--top', default=5, show_default=True, help='Candidate uploaders to show.')
@click.option('--calibrate', is_flag=True, default=False,
              help='Fit a same-uploader probability to the reference corpus and show it.')
def attribute(queries: tuple[str, ...], reference: str, top: int, calibrate: bool) -> None:
    """Rank which known uploader each query .torrent most likely came from.

    The reference corpus must be a features.json produced by `ingest --labels`.
    Matching is provenance-aware: a query obtained from a re-indexing site or a
    magnet link is compared on info-dict features only, and the reliability of
    the result is reported.

    \b
    Example:
      torrent-fp attribute suspect.torrent -r reference_features.json
    """
    from .attribution import attribute as run_attribute, fit_calibrator

    records, features_list = _load_features(reference)
    ref = [(f, r['label'], r['name']) for r, f in zip(records, features_list) if r.get('label')]
    if len(ref) < 2:
        console.print('[red]Reference corpus has fewer than 2 labeled torrents.[/red]')
        sys.exit(1)
    ref_features = [f for f, _, _ in ref]
    ref_labels = [l for _, l, _ in ref]
    ref_names = [n for _, _, n in ref]
    n_uploaders = len(set(ref_labels))
    console.print(f'Reference: {len(ref)} torrents, {n_uploaders} known uploaders\n')

    calibrator = None
    if calibrate:
        calibrator = fit_calibrator(ref_features, ref_labels)
        if calibrator is None:
            console.print('[yellow]Could not calibrate (insufficient signal); showing scores only.[/yellow]')

    _verdict_colour = {'strong': 'green', 'possible': 'yellow', 'weak': 'red', 'none': 'dim'}

    for q in queries:
        rec = parse_torrent(q)
        feats = extract_all(rec)
        res = run_attribute(feats, ref_features, ref_labels, ref_names, top_n=top, calibrator=calibrator)

        console.print(f'[bold]{rec.name}[/bold]')
        prov_colour = 'green' if res['provenance'] == 'original' else (
            'red' if res['provenance'] == 'rehost' else 'yellow')
        console.print(f'  provenance: [{prov_colour}]{res["provenance"]}[/{prov_colour}]'
                      f'  — {res["reliability"]}')
        if not res['candidates']:
            console.print('  [red]No usable fingerprint — cannot attribute.[/red]\n')
            continue
        console.print(f'  [dim]zones compared: {", ".join(res["zones_used"])}[/dim]')

        t = Table(box=box.SIMPLE, show_header=True, header_style='bold')
        t.add_column('Uploader'); t.add_column('Score', justify='right')
        t.add_column('Distinctive', justify='right')
        if calibrator is not None:
            t.add_column('P(same)', justify='right')
        t.add_column('Verdict'); t.add_column('Nearest reference', style='dim')
        for c in res['candidates']:
            col = _verdict_colour.get(c['verdict'], 'white')
            row = [c['uploader'], f'{c["score"]:.3f}', str(c['distinctive_matches'])]
            if calibrator is not None:
                row.append(f'{c.get("probability", 0):.2f}')
            row += [f'[{col}]{c["verdict"]}[/{col}]', (c['nearest'] or '')[:40]]
            t.add_row(*row)
        console.print(t)

        top_c = res['candidates'][0]
        if top_c['shared'] and top_c['verdict'] != 'none':
            shared = ', '.join(f'{s["feature"]}={s["value"]}' for s in top_c['shared'][:4])
            console.print(f'  [dim]shared with {top_c["uploader"]}: {shared}[/dim]')
        console.print()


# ── fetch-distros ───────────────────────────────────────────────────────────

@main.command('fetch-distros')
@click.option('--projects', default=None,
              help='Comma-separated distro names. Omit for all built-in (debian,ubuntu,kali,fedora).')
@click.option('--limit', default=15, show_default=True,
              help='Max torrents to fetch per project.')
@click.option('--output', '-o', default='distros', show_default=True,
              help='Directory to save torrents into <output>/<project>/')
@click.option('--labels-out', default='labels.json', show_default=True,
              help='Path for the output labels JSON.')
def fetch_distros(projects: str | None, limit: int, output: str, labels_out: str) -> None:
    """Download labeled .torrent files from Linux-distro projects.

    A real-world corpus with genuine toolchain variance: each distribution
    generates torrents with its own software, key ordering, trackers and
    naming. The project name is a perfect ground-truth uploader label. Only
    metadata (.torrent) is fetched — never the ISO payloads.

    \b
    Example:
      torrent-fp fetch-distros --limit 12
      torrent-fp ingest distros --labels labels.json
      torrent-fp validate features.json --labels labels.json
    """
    from .labeling import DISTRO_LISTINGS, fetch_distro_torrents, build_labels

    if projects:
        wanted = [p.strip().lower() for p in projects.split(',') if p.strip()]
        unknown = [p for p in wanted if p not in DISTRO_LISTINGS]
        if unknown:
            console.print(f'[red]Unknown projects: {", ".join(unknown)}. '
                          f'Known: {", ".join(DISTRO_LISTINGS)}[/red]')
            sys.exit(1)
    else:
        wanted = list(DISTRO_LISTINGS)

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    console.print(f'Fetching up to {limit} torrents each from {len(wanted)} projects…')
    total = 0
    for project in track(wanted, description='Downloading…'):
        paths = fetch_distro_torrents(project, DISTRO_LISTINGS[project], out_dir, limit=limit)
        console.print(f'  {project}: {len(paths)} torrents')
        total += len(paths)

    if total == 0:
        console.print('[red]No torrents downloaded — check network reachability.[/red]')
        sys.exit(1)

    console.print('\nBuilding labels index…')
    labels = build_labels(out_dir)
    Path(labels_out).write_text(json.dumps(labels, indent=2))

    console.print(f'\n[green]Done.[/green] {total} torrents, {len(labels)} labeled entries → {labels_out}')
    console.print('\n[bold]Next steps:[/bold]')
    console.print(f'  torrent-fp ingest {output} --labels {labels_out}')
    console.print(f'  torrent-fp validate features.json --labels {labels_out}')


# ── fetch-nyaa ──────────────────────────────────────────────────────────────

@main.command('fetch-nyaa')
@click.option('--groups', default=None,
              help='Comma-separated nyaa submitter names. Omit for built-in set.')
@click.option('--limit', default=15, show_default=True,
              help='Max torrents to fetch per group.')
@click.option('--output', '-o', default='nyaa', show_default=True,
              help='Directory to save torrents into <output>/<group>/')
@click.option('--labels-out', default='labels.json', show_default=True,
              help='Path for the output labels JSON.')
def fetch_nyaa(groups: str | None, limit: int, output: str, labels_out: str) -> None:
    """Download labeled .torrent files from nyaa.si release groups.

    A real-world corpus with full .torrent metadata (created-by, trackers, key
    ordering) and a meaningful packager label: each submitter is a distinct
    release group with its own toolchain. The submitter name is the ground-truth
    uploader label. Only .torrent metadata is fetched — never media payloads.

    \b
    Example:
      torrent-fp fetch-nyaa --limit 15
      torrent-fp ingest nyaa --labels labels.json
      torrent-fp validate features.json --labels labels.json
    """
    from .labeling import NYAA_GROUPS, fetch_nyaa_torrents, build_labels

    wanted = [g.strip() for g in groups.split(',') if g.strip()] if groups else list(NYAA_GROUPS)

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    console.print(f'Fetching up to {limit} torrents each from {len(wanted)} groups…')
    total = 0
    for group in track(wanted, description='Downloading…'):
        paths = fetch_nyaa_torrents(group, out_dir, limit=limit)
        console.print(f'  {group}: {len(paths)} torrents')
        total += len(paths)

    if total == 0:
        console.print('[red]No torrents downloaded — check network reachability.[/red]')
        sys.exit(1)

    console.print('\nBuilding labels index…')
    labels = build_labels(out_dir)
    Path(labels_out).write_text(json.dumps(labels, indent=2))

    console.print(f'\n[green]Done.[/green] {total} torrents, {len(labels)} labeled entries → {labels_out}')
    console.print('\n[bold]Next steps:[/bold]')
    console.print(f'  torrent-fp ingest {output} --labels {labels_out}')
    console.print(f'  torrent-fp validate features.json --labels {labels_out}')


# ── validate ──────────────────────────────────────────────────────────────────

@main.command()
@click.argument('features_file', type=click.Path(exists=True))
@click.option('--labels', '-l', required=True, type=click.Path(exists=True),
              help='labels.json ({info_hash: uploader}) from fetch-labels.')
@click.option('--min-cluster-size', default=2, show_default=True)
@click.option('--min-samples', default=None, type=int)
@click.option('--epsilon', default=0.0, show_default=True, type=float)
@click.option('--method', default='eom', show_default=True,
              type=click.Choice(['eom', 'leaf']))
def validate(
    features_file: str,
    labels: str,
    min_cluster_size: int,
    min_samples: int | None,
    epsilon: float,
    method: str,
) -> None:
    """Compare cluster assignments against ground-truth uploader labels (ARI / AMI)."""
    from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

    records, features_list = _load_features(features_file)
    label_map: dict[str, str] = json.loads(Path(labels).read_text())

    labeled_pairs = [
        (r, f) for r, f in zip(records, features_list)
        if r['info_hash'] in label_map
    ]

    if len(labeled_pairs) < 4:
        console.print(f'[red]Only {len(labeled_pairs)} labeled records — need at least 4.[/red]')
        sys.exit(1)

    labeled_records = [r for r, _ in labeled_pairs]
    labeled_features = [f for _, f in labeled_pairs]
    true_labels_str = [label_map[r['info_hash']] for r in labeled_records]

    unique_uploaders = sorted(set(true_labels_str))
    label_to_int = {lbl: i for i, lbl in enumerate(unique_uploaders)}
    true_int = [label_to_int[l] for l in true_labels_str]

    idf = compute_idf(labeled_features)
    matrix, _ = build_matrix(labeled_features, idf)
    result = cluster(matrix, min_cluster_size=min_cluster_size,
                     min_samples=min_samples, epsilon=epsilon, method=method)
    pred_int = result.labels.tolist()

    ari = adjusted_rand_score(true_int, pred_int)
    ami = adjusted_mutual_info_score(true_int, pred_int)

    console.print('\n[bold]Validation Results[/bold]')
    console.print(f'  Labeled torrents:   {len(labeled_pairs)}')
    console.print(f'  True uploaders:     {len(unique_uploaders)}')
    console.print(f'  Predicted clusters: {result.n_clusters}  (+{result.n_noise} noise)\n')
    console.print(f'  [bold]Adjusted Rand Index:[/bold]   {ari:+.3f}  (1.0 = perfect, 0.0 = random)')
    console.print(f'  [bold]Adjusted Mutual Info:[/bold]  {ami:+.3f}  (1.0 = perfect, 0.0 = random)\n')

    # per-uploader breakdown
    t = Table(title='Per-uploader cluster distribution', box=box.SIMPLE, show_header=True, header_style='bold')
    t.add_column('Uploader', style='dim')
    t.add_column('Count', justify='right')
    t.add_column('Dominant cluster', justify='right')
    t.add_column('Purity', justify='right')

    uploader_indices: dict[str, list[int]] = defaultdict(list)
    for i, lbl in enumerate(true_labels_str):
        uploader_indices[lbl].append(i)

    for uploader in unique_uploaders:
        idxs = uploader_indices[uploader]
        pred_for_uploader = [pred_int[i] for i in idxs]
        counts: dict[int, int] = defaultdict(int)
        for p in pred_for_uploader:
            counts[p] += 1
        dominant = max(counts, key=counts.get)
        purity = counts[dominant] / len(idxs)
        dom_label = 'noise' if dominant == -1 else str(dominant)
        t.add_row(uploader, str(len(idxs)), dom_label, f'{purity:.0%}')

    console.print(t)


# ── tune ──────────────────────────────────────────────────────────────────────

@main.command()
@click.argument('features_file', type=click.Path(exists=True))
@click.option('--labels', '-l', default=None, type=click.Path(exists=True),
              help='labels.json for ARI/AMI scoring. Without it, shows cluster counts only.')
@click.option('--min-cluster-sizes', default='2,3,5', show_default=True,
              help='Comma-separated values to sweep.')
@click.option('--epsilons', default='0.0,0.1,0.2,0.3,0.4,0.5', show_default=True,
              help='Comma-separated epsilon values to sweep.')
@click.option('--method', default='eom', show_default=True,
              type=click.Choice(['eom', 'leaf']))
def tune(
    features_file: str,
    labels: str | None,
    min_cluster_sizes: str,
    epsilons: str,
    method: str,
) -> None:
    """Sweep hyperparameters and show cluster count (+ ARI if labels provided).

    \b
    Example:
      torrent-fp tune features.json --labels labels.json
      torrent-fp tune features.json --epsilons "0.0,0.2,0.4,0.6,0.8"
    """
    from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

    records, features_list = _load_features(features_file)
    idf = compute_idf(features_list)
    matrix, _ = build_matrix(features_list, idf)

    label_map: dict[str, str] = {}
    true_int: list[int] = []
    labeled_idx: list[int] = []
    labeled_matrix = matrix

    if labels:
        label_map = json.loads(Path(labels).read_text())
        labeled_pairs = [(i, r) for i, r in enumerate(records) if r['info_hash'] in label_map]
        if len(labeled_pairs) < 4:
            console.print('[red]Not enough labeled records for scoring.[/red]')
            sys.exit(1)
        labeled_idx = [i for i, _ in labeled_pairs]
        labeled_matrix = matrix[labeled_idx]
        true_strs = [label_map[records[i]['info_hash']] for i in labeled_idx]
        unique = sorted(set(true_strs))
        lmap = {l: j for j, l in enumerate(unique)}
        true_int = [lmap[s] for s in true_strs]
        console.print(f'Scoring against {len(unique)} true groups, {len(labeled_idx)} labeled torrents\n')

    mcs_vals = [int(x.strip()) for x in min_cluster_sizes.split(',')]
    eps_vals  = [float(x.strip()) for x in epsilons.split(',')]

    has_labels = bool(label_map)
    t = Table(box=box.SIMPLE, show_header=True, header_style='bold')
    t.add_column('min_cluster_size', justify='right')
    t.add_column('epsilon', justify='right')
    t.add_column('clusters', justify='right')
    t.add_column('noise', justify='right')
    if has_labels:
        t.add_column('ARI', justify='right')
        t.add_column('AMI', justify='right')

    best_ari, best_row = -1.0, None

    for mcs in mcs_vals:
        for eps in eps_vals:
            r = cluster(labeled_matrix if has_labels else matrix,
                        min_cluster_size=mcs, epsilon=eps, method=method)
            row = [str(mcs), f'{eps:.2f}', str(r.n_clusters), str(r.n_noise)]

            if has_labels:
                ari = adjusted_rand_score(true_int, r.labels.tolist())
                ami = adjusted_mutual_info_score(true_int, r.labels.tolist())
                row += [f'{ari:+.3f}', f'{ami:+.3f}']
                if ari > best_ari:
                    best_ari = ari
                    best_row = (mcs, eps, r.n_clusters, r.n_noise, ari, ami)

            t.add_row(*row)

    console.print(t)

    if best_row:
        mcs, eps, nc, nn, ari, ami = best_row
        console.print(
            f'\n[bold green]Best ARI {ari:+.3f}[/bold green]  '
            f'→  --min-cluster-size {mcs} --epsilon {eps:.2f}  '
            f'({nc} clusters, {nn} noise)'
        )
        console.print(
            f'\n  torrent-fp cluster {features_file} '
            f'--min-cluster-size {mcs} --epsilon {eps:.2f}'
        )


# ── helpers ───────────────────────────────────────────────────────────────────

def _print_cross_cluster_links(records: list[dict], labels: np.ndarray, sim: np.ndarray) -> None:
    cluster_ids = sorted(set(labels) - {-1})
    if len(cluster_ids) < 2:
        return

    members: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        if label != -1:
            members[int(label)].append(i)

    console.print('\n[bold]Cross-cluster links (avg similarity ≥ 0.4)[/bold]')
    pairs = []
    for i, ca in enumerate(cluster_ids):
        for cb in cluster_ids[i + 1:]:
            ia_idx, ib_idx = members[ca], members[cb]
            scores = [sim[a, b] for a in ia_idx for b in ib_idx]
            avg = float(np.mean(scores)) if scores else 0.0
            if avg >= 0.4:
                pairs.append((ca, cb, avg))

    pairs.sort(key=lambda x: -x[2])
    if not pairs:
        console.print('  [dim]None above threshold.[/dim]')
        return
    for ca, cb, avg in pairs[:10]:
        bar = '█' * int(avg * 20)
        console.print(f'  Cluster {ca} ↔ Cluster {cb}  {avg:.3f}  {bar}')


def _write_csv_files(records: list[dict], labels: np.ndarray, features_list: list[dict], csv_dir: str) -> None:
    import csv

    Path(csv_dir).mkdir(parents=True, exist_ok=True)
    groups: dict = defaultdict(list)
    for r, label, feat in zip(records, labels, features_list):
        groups[int(label)].append((r, feat))

    for label, items in groups.items():
        name = 'noise' if label == -1 else f'cluster_{label}'
        out = Path(csv_dir) / f'{name}.csv'
        rows = [{'path': r['path'], 'info_hash': r['info_hash'], 'name': r['name'],
                 'label': r.get('label', ''), **f} for r, f in items]
        if not rows:
            continue
        with open(out, 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
