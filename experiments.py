"""Name experiment runs and preserve their settings alongside measurements."""

import csv
import hashlib
import io
import json
import os
import platform
import re
import tempfile
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

EXPERIMENT_TYPES = ("benchmark", "message_size", "rank_count")
CSV_FIELDS = ("algorithm", "ranks", "input_bytes_per_rank", "trial", "elapsed_seconds")


def append_rows(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    """Append rows without merging the last row or duplicating the header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", newline="", encoding="utf-8") as stream:
        stream.seek(0)
        contents = stream.read()
        header = next(csv.reader(io.StringIO(contents)), None)
        if header is not None and header != list(CSV_FIELDS):
            raise ValueError(f"CSV header in {path} does not match {CSV_FIELDS}.")
        stream.seek(0, 2)
        if contents and not contents.endswith(("\n", "\r")):
            stream.write("\n")
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        if header is None:
            writer.writeheader()
        writer.writerows(rows)


def experiment_path(name: str, experiment_type: str, started: datetime) -> Path:
    """Separate algorithms, experiment types, and UTC-dated runs."""
    algorithm = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    timestamp = started.strftime("%Y-%m-%d_%H-%M-%S_%f_UTC")
    return Path("results") / algorithm / experiment_type / timestamp / "measurements.csv"


def metadata_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(".metadata.json")


def build_metadata(
    csv_path: Path, name: str, experiment_type: str, run: dict[str, Any]
) -> dict[str, Any]:
    """Keep earlier run records when an explicit CSV path is reused."""
    path = metadata_path(csv_path)
    collective = run.get("collective", "allgather")
    if path.exists():
        document = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(document, dict)
            or document.get("algorithm") != name
            or document.get("experiment_type") != experiment_type
            or not isinstance(document.get("runs"), list)
            or document.get("collective", "allgather") != collective
            or document.get("csv_file") != csv_path.name
        ):
            raise ValueError("Existing results belong to a different algorithm or experiment type.")
    else:
        document = {
            "algorithm": name,
            "experiment_type": experiment_type,
            "collective": collective,
            "csv_file": csv_path.name,
            "created_at_utc": run["started_at_utc"] or run["finished_at_utc"],
            "time_unit": "seconds",
            "input_size_unit": "bytes per rank"
            if collective == "allgather"
            else "root message bytes",
            "completion_time": "maximum elapsed algorithm-call time across ranks",
            "runs": [],
        }
        if csv_path.exists() and csv_path.stat().st_size:
            document["history_note"] = (
                "CSV predates metadata tracking; earlier runs may be unrecorded."
            )
    for previous in document["runs"]:
        if (
            not isinstance(previous, dict)
            or not isinstance(previous.get("row_count"), int)
            or previous["row_count"] < 0
            or not isinstance(previous.get("ranks"), int)
            or previous["ranks"] <= 0
            or not isinstance(previous.get("input_bytes_per_rank"), list)
        ):
            raise ValueError("Invalid run history in experiment metadata.")
        if experiment_type == "message_size" and previous["ranks"] != run["ranks"]:
            raise ValueError("A message-size experiment must keep rank count fixed.")
        if experiment_type == "rank_count" and set(previous["input_bytes_per_rank"]) != set(
            run["input_bytes_per_rank"]
        ):
            raise ValueError("A rank-count experiment must keep input size fixed.")
    document["collective"] = collective
    document["runs"].append(run)
    document["updated_at_utc"] = run["finished_at_utc"]
    return document


def save_results(
    csv_path: Path,
    rows: list[dict[str, str | int | float]],
    name: str,
    experiment_type: str,
    run: dict[str, Any],
) -> None:
    """Stage both files and restore the prior CSV if the metadata commit fails."""
    previous_csv = csv_path.read_bytes() if csv_path.exists() else None
    old_rows = list(csv.DictReader(io.StringIO((previous_csv or b"").decode("utf-8"))))
    had_metadata = metadata_path(csv_path).exists()
    document = build_metadata(csv_path, name, experiment_type, run)
    if not had_metadata and old_rows:
        document["untracked_row_count"] = len(old_rows)
    recorded = sum(item["row_count"] for item in document["runs"][:-1])
    untracked = document.get("untracked_row_count", 0)
    if not isinstance(untracked, int) or untracked < 0:
        raise ValueError("Invalid untracked row count in experiment metadata.")
    recorded += untracked
    if recorded != len(old_rows):
        raise ValueError("CSV row count and metadata history disagree; results were not changed.")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".experiment-", dir=csv_path.parent) as directory:
        staging = Path(directory)
        staged_csv = staging / "measurements.csv"
        if previous_csv is not None:
            staged_csv.write_bytes(previous_csv)
            (staging / "previous.csv").write_bytes(previous_csv)
        append_rows(staged_csv, rows)
        document["csv_sha256"] = hashlib.sha256(staged_csv.read_bytes()).hexdigest()
        staged_metadata = staging / "metadata.json"
        staged_metadata.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        staged_csv.replace(csv_path)
        try:
            staged_metadata.replace(metadata_path(csv_path))
        except OSError:
            if previous_csv is None:
                csv_path.unlink()
            else:
                (staging / "previous.csv").replace(csv_path)
            raise


def system_info() -> dict[str, Any]:
    """Return a small, human-readable description of the experiment host."""
    operating_system = platform.system()
    if operating_system == "Linux":
        with suppress(OSError):
            operating_system = platform.freedesktop_os_release().get(
                "PRETTY_NAME", operating_system
            )
        if "wsl2" in platform.release().lower():
            operating_system += " (WSL2)"
    elif operating_system in {"Windows", "Darwin"}:
        operating_system += f" {platform.release()}"

    try:
        memory_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        memory_gib = round(memory_bytes / 1024**3, 1)
    except (AttributeError, OSError, ValueError):
        memory_gib = None
    return {"os": operating_system, "logical_cpus": os.cpu_count(), "memory_gib": memory_gib}


def environment_info() -> dict[str, Any]:
    return {
        **system_info(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "threads_per_rank": torch.get_num_threads(),
        "backend": "gloo",
        "device": "cpu",
    }


def write_metadata(csv_path: Path, document: dict[str, Any]) -> None:
    """Replace a metadata file only after the complete JSON has been written."""
    path = metadata_path(csv_path)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
