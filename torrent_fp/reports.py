from collections import defaultdict
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

from .weighting import IdfMap, featurize, term_weight

console = Console()


def _top_signals(features_list: list[dict], idf: IdfMap, top_n: int = 5) -> list[dict]:
    n = len(features_list)
    term_count: dict[tuple[str, str], int] = {}
    for feat in features_list:
        for term in featurize(feat, idf):
            term_count[term] = term_count.get(term, 0) + 1

    signals = []
    for term, count in term_count.items():
        coverage = count / n
        if coverage >= 0.5:
            w = term_weight(term, idf)
            signals.append({
                'feature': term[0],
                'value': term[1],
                'weight': round(w, 3),
                'coverage': round(coverage, 2),
                'score': round(w * coverage, 3),
            })
    signals.sort(key=lambda x: -x['score'])
    return signals[:top_n]


def print_cluster_report(
    records: list[Any],
    labels: np.ndarray,
    features_list: list[dict],
    idf: IdfMap,
    n_clusters: int,
    n_noise: int,
) -> None:
    clusters: dict[int, list[tuple]] = defaultdict(list)
    for i, (record, label) in enumerate(zip(records, labels)):
        clusters[int(label)].append((record, features_list[i]))

    console.print(
        Panel(
            f"[bold]Corpus:[/bold] {len(records)} torrents  "
            f"[bold]Clusters:[/bold] {n_clusters}  "
            f"[bold]Noise:[/bold] {n_noise}",
            title="Fingerprinting Summary",
            box=box.ROUNDED,
        )
    )

    for label in sorted(clusters):
        items = clusters[label]
        feat_list = [f for _, f in items]
        tag = f"[bold red]Noise[/bold red]" if label == -1 else f"[bold cyan]Cluster {label}[/bold cyan]"

        signals = _top_signals(feat_list, idf) if label != -1 else []

        table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
        table.add_column("Feature", style="dim")
        table.add_column("Value")
        table.add_column("Weight", justify="right")
        table.add_column("Coverage", justify="right")

        for s in signals:
            table.add_row(s['feature'], s['value'], str(s['weight']), f"{int(s['coverage']*100)}%")

        names = [r.name for r, _ in items[:5]]
        sample = ', '.join(names) + ('…' if len(items) > 5 else '')

        console.print(f"\n{tag}  ({len(items)} torrents)")
        if signals:
            console.print(table)
        console.print(f"  [dim]Sample: {sample}[/dim]")


def print_compare_report(
    name_a: str,
    name_b: str,
    score: float,
    explanation: list[dict],
) -> None:
    colour = 'green' if score >= 0.7 else ('yellow' if score >= 0.4 else 'red')
    label = 'high' if score >= 0.7 else ('medium' if score >= 0.4 else 'low')
    console.print(f"\n[bold]Similarity:[/bold] [{colour}]{score:.3f}  ({label})[/{colour}]")
    console.print(f"  [dim]{name_a}[/dim]  ↔  [dim]{name_b}[/dim]\n")

    matches = [e for e in explanation if e['match']]
    diverging = [e for e in explanation if not e['match']]

    if matches:
        t = Table(title="Matching features", box=box.SIMPLE, show_header=True, header_style="bold green")
        t.add_column("Feature", style="dim")
        t.add_column("Value")
        t.add_column("Weight", justify="right")
        for e in matches[:10]:
            t.add_row(e['feature'], e['value'], str(e['weight']))
        console.print(t)

    if diverging:
        t = Table(title="Diverging features", box=box.SIMPLE, show_header=True, header_style="bold red")
        t.add_column("Feature", style="dim")
        t.add_column("Value A")
        t.add_column("Value B")
        t.add_column("Weight", justify="right")

        # group diverging by feature name so A/B are on the same row
        seen: set[str] = set()
        feat_vals_a = {e['feature']: e['value'] for e in explanation if e['in_a']}
        feat_vals_b = {e['feature']: e['value'] for e in explanation if e['in_b']}
        feat_weights = {e['feature']: e['weight'] for e in explanation}

        for e in diverging[:10]:
            fn = e['feature']
            if fn in seen:
                continue
            seen.add(fn)
            t.add_row(fn, feat_vals_a.get(fn, '—'), feat_vals_b.get(fn, '—'), str(feat_weights[fn]))
        console.print(t)
