"""Deterministic, global speaker/group splits using only dataset identities.

Whole groups are assigned together while approximating requested per-language
clip fractions. Ratios are targets, not guarantees: a large speaker or linked
group cannot be divided merely to make the percentages exact.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import math
import random


SPLITS = ("train", "val", "test")


def _validate_rows(rows: list[dict], group_col: str) -> None:
    if not rows:
        raise ValueError("Cannot split or report an empty dataset.")
    ids = set()
    for row in rows:
        for field in {"clip_id", "lang", "speaker_id", group_col}:
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Every row needs a nonempty string {field}.")
        if row["clip_id"] in ids:
            raise ValueError("Duplicate clip_id values are not allowed.")
        ids.add(row["clip_id"])


def _ratios(values) -> tuple[float, float, float]:
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError):
        raise ValueError("Ratios must contain three finite positive numbers summing to one.") from None
    if (len(result) != 3 or any(not math.isfinite(value) or value <= 0 for value in result)
            or not math.isclose(sum(result), 1.0, abs_tol=1e-9, rel_tol=0)):
        raise ValueError("Ratios must contain three finite positive numbers summing to one.")
    return result


def assign_splits(rows: list[dict], ratios=(0.8, 0.1, 0.1), seed: int = 0,
                  group_col: str = "speaker_id") -> dict[str, str]:
    """Return ``group -> split`` assignments without changing input rows.

    Assignment is global, including groups represented in several languages.
    An optional group column can represent connected speakers/duplicate audio.
    A speaker must occur in only one such group. Seeded largest-group-first
    candidates minimize normalized per-language clip imbalance, followed by
    improving whole-group moves that preserve language coverage. The result is
    deterministic for fixed rows/configuration and independent of row order.
    This heuristic does not claim a globally optimal partition.
    """
    _validate_rows(rows, group_col)
    ratios = _ratios(ratios)
    if not isinstance(seed, int):
        raise ValueError("The split seed must be an integer.")
    speakers = {}
    grouped = defaultdict(Counter)
    totals = Counter()
    for row in rows:
        speaker, group, lang = row["speaker_id"], row[group_col], row["lang"]
        if speaker in speakers and speakers[speaker] != group:
            raise ValueError("One speaker occurs in multiple split groups; merge those groups first.")
        speakers[speaker] = group
        grouped[group][lang] += 1
        totals[lang] += 1
    # Fix arithmetic traversal order as well as group traversal order so even
    # multilingual groups are insensitive to the order of incoming rows.
    grouped = {group: Counter({lang: counts[lang] for lang in sorted(counts)})
               for group, counts in grouped.items()}
    languages = sorted(totals)
    available = {lang: sum(lang in counts for counts in grouped.values()) for lang in languages}
    insufficient = [lang for lang, count in available.items() if count < len(SPLITS)]
    if insufficient:
        raise ValueError("Every language needs at least three independent groups for train/val/test; "
                         "insufficient groups: " + ", ".join(insufficient) + ".")

    def objective(counts):
        return sum((counts[split][lang] / totals[lang] - ratios[split]) ** 2 / ratios[split]
                   for split in range(3) for lang in languages)

    def addition_delta(counts, split, contribution):
        return sum(((counts[split][lang] + amount) / totals[lang] - ratios[split]) ** 2 / ratios[split]
                   - (counts[split][lang] / totals[lang] - ratios[split]) ** 2 / ratios[split]
                   for lang, amount in contribution.items())

    best_assignment, best_score = None, math.inf
    groups = sorted(grouped)
    for attempt in range(12):
        rng = random.Random(seed + attempt * 1_000_003)
        tie_breaks = {group: rng.random() for group in groups}
        order = sorted(groups, key=lambda group: (
            -max(amount / totals[lang] for lang, amount in grouped[group].items()), tie_breaks[group], group
        ))
        counts = [Counter() for _ in SPLITS]
        group_counts = [Counter() for _ in SPLITS]
        remaining = available.copy()
        assignment = {}
        for group in order:
            contribution = grouped[group]
            allowed = set(range(3))
            for lang in contribution:
                empty = {split for split in range(3) if group_counts[split][lang] == 0}
                # All remaining groups are needed to fill these empty partitions.
                if remaining[lang] == len(empty):
                    allowed &= empty
            if not allowed:
                break
            split_ties = {split: rng.random() for split in sorted(allowed)}
            selected = min(allowed, key=lambda split: (
                addition_delta(counts, split, contribution), split_ties[split], split
            ))
            assignment[group] = selected
            counts[selected].update(contribution)
            for lang in contribution:
                group_counts[selected][lang] += 1
                remaining[lang] -= 1
        if len(assignment) != len(groups):
            continue

        # Improve balance while keeping at least one independent group per
        # language in each partition. Large indivisible groups remain intact.
        for _ in range(8):
            improved = False
            for group in order:
                source = assignment[group]
                contribution = grouped[group]
                if any(group_counts[source][lang] <= 1 for lang in contribution):
                    continue
                removal = {lang: -amount for lang, amount in contribution.items()}
                source_delta = addition_delta(counts, source, removal)
                destination = min(
                    (split for split in range(3) if split != source),
                    key=lambda split: (source_delta + addition_delta(counts, split, contribution), split),
                )
                delta = source_delta + addition_delta(counts, destination, contribution)
                if delta < -1e-12:
                    counts[source].subtract(contribution)
                    counts[destination].update(contribution)
                    for lang in contribution:
                        group_counts[source][lang] -= 1
                        group_counts[destination][lang] += 1
                    assignment[group] = destination
                    improved = True
            if not improved:
                break
        score = objective(counts)
        if score < best_score - 1e-15:
            best_score, best_assignment = score, assignment
    if best_assignment is None:
        raise ValueError("Could not construct train/val/test language coverage with the global group constraints. "
                         "Inspect linked groups or try another seed; groups were not divided.")
    result = {group: SPLITS[best_assignment[group]] for group in groups}
    assigned_rows = [dict(row, split=result[row[group_col]]) for row in rows]
    validate_splits(assigned_rows, group_col=group_col)
    return result


def split_report(rows: list[dict], group_col: str = "speaker_id") -> dict:
    """Report aggregate counts and overlap without exposing speaker identities."""
    _validate_rows(rows, group_col)
    for row in rows:
        if row.get("split") not in SPLITS:
            raise ValueError("Every row must have a train, val, or test split.")

    def counts(selected):
        return {"clips": len(selected), "speakers": len({row["speaker_id"] for row in selected}),
                "groups": len({row[group_col] for row in selected})}

    by_split = {split: [row for row in rows if row["split"] == split] for split in SPLITS}
    per_split = {split: counts(selected) for split, selected in by_split.items()}
    speaker_sets = {split: {row["speaker_id"] for row in selected} for split, selected in by_split.items()}
    group_sets = {split: {row[group_col] for row in selected} for split, selected in by_split.items()}
    per_language = {}
    for lang in sorted({row["lang"] for row in rows}):
        selected = [row for row in rows if row["lang"] == lang]
        splits = {}
        for split in SPLITS:
            subset = [row for row in selected if row["split"] == split]
            splits[split] = {**counts(subset), "clip_fraction": len(subset) / len(selected)}
        per_language[lang] = {**counts(selected), "splits": splits}
    return {
        "total_clips": len(rows), "total_speakers": len({row["speaker_id"] for row in rows}),
        "total_groups": len({row[group_col] for row in rows}), "per_split": per_split,
        "per_language": per_language,
        "speaker_overlap": {f"{left}_{right}": len(speaker_sets[left] & speaker_sets[right])
                            for left, right in combinations(SPLITS, 2)},
        "group_overlap": {f"{left}_{right}": len(group_sets[left] & group_sets[right])
                          for left, right in combinations(SPLITS, 2)},
        "all_languages_in_all_splits": all(
            values["splits"][split]["clips"] > 0 for values in per_language.values() for split in SPLITS
        ),
    }


def validate_splits(rows: list[dict], group_col: str = "speaker_id") -> None:
    """Reject leakage, invalid labels, empty partitions, or missing languages."""
    report = split_report(rows, group_col=group_col)
    if any(report["speaker_overlap"].values()):
        raise ValueError("A speaker occurs in more than one partition.")
    if any(report["group_overlap"].values()):
        raise ValueError("A split group occurs in more than one partition.")
    if not report["all_languages_in_all_splits"]:
        raise ValueError("Every language must have clips in train, val, and test.")
