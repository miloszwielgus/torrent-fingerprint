import json
import sys
from pathlib import Path
from typing import Any

import click
import numpy as np
from rich.console import Console
from rich.progress import track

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


def _record_to_dict(record: TorrentRecord, features: dict) -> dict:
    return {
        'path': record.path,
        'info_hash': record.info_hash,
        'name': record.name,
        'features': features,
    }


@click.group()
def main() -> None:
    """Torrent uploader fingerprinting toolkit."""


@main.command()
@click.argument('directory', type=click.Path(exists=True, file_okay=False))
@click.option('--output', '-o', default='features.json', show_default=True, help='Output file.')
@click.option('--recursive/--no-recursive', default=True, show_default=True)
def ingest(directory: str, output: str, recursive: bool) -> None:
    """Parse a directory of .torrent files and extract features."""
    pattern = '**/*.torrent' if recursive else '*.torrent'
    paths = list(Path(directory).glob(pattern))

    if not paths:
        console.print(f'[yellow]No .torrent files found in {directory}[/yellow]')
        sys.exit(1)

    results: list[dict] = []
    errors = 0

    for p in track(paths, description='Ingesting…'):
        try:
            record = parse_torrent(p)
            features = extract_all(record)
            results.append(_record_to_dict(record, features))
        except Exception as exc:
            console.print(f'[red]Skip {p.name}: {exc}[/red]')
            errors += 1

    payload: dict[str, Any] = {
        'version': '0.1.0',
        'count': len(results),
        'torrents': results,
    }
    Path(output).write_text(json.dumps(payload, indent=2))
    console.print(f'[green]Ingested {len(results)} torrents[/green] → {output}  ({errors} errors)')


@main.command()
@click.argument('features_file', type=click.Path(exists=True))
@click.option('--min-cluster-size', default=2, show_default=True)
@click.option('--min-samples', default=None, type=int)
@click.option('--output', '-o', default=None, help='Save cluster labels to JSON.')
def cluster_cmd(features_file: str, min_cluster_size: int, min_samples: int | None, output: str | None) -> None:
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
    result = cluster(matrix, min_cluster_size=min_cluster_size, min_samples=min_samples)

    # attach labels back to records for reporting
    class _R:
        def __init__(self, d: dict):
            self.path = d['path']
            self.name = d['name']
            self.info_hash = d['info_hash']

    rec_objs = [_R(r) for r in records]
    print_cluster_report(rec_objs, result.labels, features_list, idf, result.n_clusters, result.n_noise)

    if output:
        from collections import defaultdict
        clusters: dict = defaultdict(list)
        for r, label in zip(records, result.labels):
            clusters[int(label)].append(r['info_hash'])
        Path(output).write_text(json.dumps({'clusters': dict(clusters)}, indent=2))
        console.print(f'\nCluster labels saved → {output}')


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
        # degenerate IDF from the pair alone — weights are uniform, still shows match/mismatch
        idf = compute_idf([feat_a, feat_b])
        console.print('[dim]No corpus provided — using unweighted comparison.[/dim]')

    score = score_pair(feat_a, feat_b, idf)
    explanation = explain_pair(feat_a, feat_b, idf)
    print_compare_report(rec_a.name, rec_b.name, score, explanation)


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

    class _R:
        def __init__(self, d: dict):
            self.path = d['path']
            self.name = d['name']
            self.info_hash = d['info_hash']

    rec_objs = [_R(r) for r in records]
    print_cluster_report(rec_objs, result.labels, features_list, idf, result.n_clusters, result.n_noise, )

    _print_cross_cluster_links(records, result.labels, sim_matrix)

    if csv_dir:
        _write_csv_files(records, result.labels, features_list, csv_dir)
        console.print(f'\nCSVs written to {csv_dir}/')


def _print_cross_cluster_links(records: list[dict], labels: np.ndarray, sim: np.ndarray) -> None:
    from collections import defaultdict
    import numpy as np

    cluster_ids = sorted(set(labels) - {-1})
    if len(cluster_ids) < 2:
        return

    # map cluster → member indices
    members: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        if label != -1:
            members[int(label)].append(i)

    console.print('\n[bold]Cross-cluster links (avg similarity)[/bold]')
    pairs = []
    for i, ca in enumerate(cluster_ids):
        for cb in cluster_ids[i + 1:]:
            ia, ib = members[ca], members[cb]
            scores = [sim[a, b] for a in ia for b in ib]
            avg = float(np.mean(scores)) if scores else 0.0
            if avg >= 0.4:
                pairs.append((ca, cb, avg))

    pairs.sort(key=lambda x: -x[2])
    for ca, cb, avg in pairs[:10]:
        bar = '█' * int(avg * 20)
        console.print(f'  Cluster {ca} ↔ Cluster {cb}  {avg:.3f}  {bar}')


def _write_csv_files(records: list[dict], labels, features_list: list[dict], csv_dir: str) -> None:
    import csv
    from collections import defaultdict

    Path(csv_dir).mkdir(parents=True, exist_ok=True)
    groups: dict = defaultdict(list)
    for r, label, feat in zip(records, labels, features_list):
        groups[int(label)].append((r, feat))

    for label, items in groups.items():
        name = 'noise' if label == -1 else f'cluster_{label}'
        out = Path(csv_dir) / f'{name}.csv'
        rows = [{'path': r['path'], 'info_hash': r['info_hash'], 'name': r['name'], **f}
                for r, f in items]
        if not rows:
            continue
        with open(out, 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
