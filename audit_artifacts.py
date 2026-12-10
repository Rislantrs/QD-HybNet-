"""Audit dataset archives, fixed file splits, and saved hold-out predictions."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _csv_members(archive: zipfile.ZipFile) -> list[str]:
    return sorted(
        name for name in archive.namelist()
        if name.lower().endswith(".csv")
        and not Path(name).name.startswith("._")
        and "__MACOSX" not in name
    )


def inspect_archive(path: Path, require_labels: bool) -> dict[str, Any]:
    files: dict[str, int] = {}
    total_rows = 0
    total_segments = 0
    minimum_segment = None
    misaligned_boundaries = 0
    unaligned_segment_lengths = 0
    file_lengths_not_multiple_100 = []
    segment_length_counts: Counter[int] = Counter()
    segment_lengths_by_label: dict[str, Counter[int]] = defaultdict(Counter)
    labels = Counter()
    with zipfile.ZipFile(path) as archive:
        for member in _csv_members(archive):
            name = Path(member).stem
            if name in files:
                raise ValueError(f"duplicate CSV basename in {path.name}: {name}")
            row_count = 0
            segment_count = 0
            current_label = None
            current_segment_length = 0
            with archive.open(member) as binary:
                text = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
                reader = csv.DictReader(text)
                if not reader.fieldnames or (require_labels and "label" not in reader.fieldnames):
                    raise ValueError(f"missing required label column: {member}")
                for row in reader:
                    row_count += 1
                    if require_labels:
                        label = int(row["label"])
                        labels[label] += 1
                        if current_label is None:
                            current_label = label
                            current_segment_length = 1
                        elif label == current_label:
                            current_segment_length += 1
                        else:
                            if (row_count - 1) % 100 != 0:
                                misaligned_boundaries += 1
                            total_segments += 1
                            segment_count += 1
                            segment_length_counts[current_segment_length] += 1
                            segment_lengths_by_label[str(current_label)][current_segment_length] += 1
                            unaligned_segment_lengths += current_segment_length % 100 != 0
                            minimum_segment = (
                                current_segment_length if minimum_segment is None
                                else min(minimum_segment, current_segment_length)
                            )
                            current_label = label
                            current_segment_length = 1
                if require_labels and row_count:
                    total_segments += 1
                    segment_count += 1
                    segment_length_counts[current_segment_length] += 1
                    segment_lengths_by_label[str(current_label)][current_segment_length] += 1
                    unaligned_segment_lengths += current_segment_length % 100 != 0
                    minimum_segment = (
                        current_segment_length if minimum_segment is None
                        else min(minimum_segment, current_segment_length)
                    )
            files[name] = row_count
            total_rows += row_count
            if require_labels and row_count % 100 != 0:
                file_lengths_not_multiple_100.append(name)

    return {
        "archive": str(path),
        "file_count": len(files),
        "total_rows": total_rows,
        "rows_by_file": files,
        "segment_count": total_segments,
        "minimum_segment_length": minimum_segment,
        "mean_segment_length": (
            total_rows / total_segments if require_labels and total_segments else None
        ),
        "misaligned_transition_boundaries_mod_100": misaligned_boundaries,
        "segment_lengths_not_multiple_100": unaligned_segment_lengths,
        "file_lengths_not_multiple_100": file_lengths_not_multiple_100,
        "segment_length_counts": dict(sorted(segment_length_counts.items())),
        "segment_length_counts_by_label": {
            label: dict(sorted(counts.items()))
            for label, counts in sorted(segment_lengths_by_label.items())
        },
        "label_counts": dict(sorted(labels.items())),
    }


def make_split_manifest(
    file_names: list[str], seed: int = 42, rows_by_file: dict[str, int] | None = None
) -> dict[str, Any]:
    """Mirror the notebook's seeded shuffle and 80/20, then 56/6/10 split."""
    shuffled = sorted(file_names)
    random.Random(seed).shuffle(shuffled)
    split_index = max(2, int(len(shuffled) * 0.8))
    train_pool = sorted(shuffled[:split_index])
    outer_pool = sorted(shuffled[split_index:])
    validation = train_pool[-6:] if len(train_pool) > 10 else train_pool[-1:]
    train = train_pool[:-6] if len(train_pool) > 10 else train_pool[:-1]
    holdout = outer_pool[:10]
    unused = outer_pool[10:]
    manifest = {
        "seed": seed,
        "input_file_count": len(file_names),
        "train_files": train,
        "validation_files": validation,
        "holdout_files": holdout,
        "unused_outer_pool_files": unused,
    }
    if rows_by_file is not None:
        for split_name in (
            "train_files", "validation_files", "holdout_files", "unused_outer_pool_files"
        ):
            manifest[split_name.replace("_files", "_rows")] = sum(
                rows_by_file[name] for name in manifest[split_name]
            )
    return manifest


def inspect_predictions(
    path: Path, source_rows: dict[str, int], expected_holdout: list[str]
) -> dict[str, Any]:
    required = {"file", "time", "true_label", "predicted_label"}
    row_counts: Counter[str] = Counter()
    unique_records: dict[tuple[str, int], tuple[int, int]] = {}
    times_by_file: dict[str, set[int]] = defaultdict(set)
    duplicate_rows = 0
    inconsistent_duplicates = 0
    invalid_label_rows = 0
    raw_correct = 0
    raw_rows = 0
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain columns {sorted(required)}")
        for row in reader:
            name = Path(row["file"]).stem
            time_index = int(row["time"])
            true_label = int(row["true_label"])
            predicted_label = int(row["predicted_label"])
            invalid_label_rows += not (0 <= true_label < 12 and 0 <= predicted_label < 12)
            key = (name, time_index)
            times_by_file[name].add(time_index)
            raw_rows += 1
            row_counts[name] += 1
            raw_correct += true_label == predicted_label
            if key in unique_records:
                duplicate_rows += 1
                if unique_records[key] != (true_label, predicted_label):
                    inconsistent_duplicates += 1
            else:
                unique_records[key] = (true_label, predicted_label)

    file_values: dict[str, dict[str, int | float]] = {}
    for name in sorted({key[0] for key in unique_records}):
        records = [
            (true, pred) for (file_name, _), (true, pred) in unique_records.items()
            if file_name == name
        ]
        correct = sum(true == pred for true, pred in records)
        file_values[name] = {
            "unique_rows": len(records),
            "accuracy": correct / len(records),
        }

    actual_files = set(row_counts)
    expected_files = set(expected_holdout)
    mismatched_source_lengths = {
        name: {"predicted_rows": row_counts[name], "source_rows": source_rows.get(name)}
        for name in sorted(actual_files)
        if source_rows.get(name) != row_counts[name]
    }
    time_coverage_errors = {}
    for name in sorted(actual_files & set(source_rows)):
        expected_count = source_rows[name]
        times = times_by_file[name]
        missing_times = expected_count - sum(0 <= value < expected_count for value in times)
        out_of_range_times = sum(not 0 <= value < expected_count for value in times)
        if missing_times or out_of_range_times:
            time_coverage_errors[name] = {
                "missing_times": missing_times,
                "out_of_range_times": out_of_range_times,
            }
    return {
        "path": str(path),
        "raw_rows": raw_rows,
        "unique_file_count": len(actual_files),
        "files": sorted(actual_files),
        "expected_holdout_files": expected_holdout,
        "missing_expected_files": sorted(expected_files - actual_files),
        "unexpected_files": sorted(actual_files - expected_files),
        "duplicate_file_time_rows": duplicate_rows,
        "inconsistent_duplicate_values": inconsistent_duplicates,
        "invalid_label_rows": invalid_label_rows,
        "raw_row_accuracy": raw_correct / raw_rows if raw_rows else None,
        "unique_row_accuracy": (
            sum(record[0] == record[1] for record in unique_records.values())
            / len(unique_records) if unique_records else None
        ),
        "file_level_unique_accuracy": file_values,
        "mismatched_source_row_counts": mismatched_source_lengths,
        "time_coverage_errors": time_coverage_errors,
        "artifact_consistent": (
            actual_files == expected_files
            and duplicate_rows == 0
            and not mismatched_source_lengths
            and not time_coverage_errors
            and invalid_label_rows == 0
        ),
    }


def build_audit(train_zip: Path, test_zip: Path, predictions: Path, seed: int) -> dict[str, Any]:
    train = inspect_archive(train_zip, require_labels=True)
    test = inspect_archive(test_zip, require_labels=False)
    manifest = make_split_manifest(list(train["rows_by_file"]), seed, train["rows_by_file"])
    prediction_audit = inspect_predictions(
        predictions, train["rows_by_file"], manifest["holdout_files"]
    )
    return {
        "train": train,
        "test": test,
        "split_manifest": manifest,
        "holdout_predictions": prediction_audit,
        "checks": {
            "training_rows_are_9658000": train["total_rows"] == 9_658_000,
            "training_transition_boundaries_align_to_100": (
                train["misaligned_transition_boundaries_mod_100"] == 0
            ),
            "training_segment_lengths_align_to_100": train["segment_lengths_not_multiple_100"] == 0,
            "holdout_prediction_artifact_is_consistent": prediction_audit["artifact_consistent"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-zip", type=Path, required=True)
    parser.add_argument("--test-zip", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_audit(args.train_zip, args.test_zip, args.predictions, args.seed)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
