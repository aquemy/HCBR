"""Fetch the datasets listed in ``data/manifest.toml`` and read them as tables.

The datasets are not kept in the tree. Each file is downloaded from the address the manifest
gives and is kept only if it has the size and the SHA-256 the manifest gives.

    python tools/fetch_data.py                # every dataset
    python tools/fetch_data.py adult skin     # some
    python tools/fetch_data.py --check        # verify what is there, download nothing

As a module, :func:`load` reads a fetched dataset as a table of text cells and 0/1 labels.
Only the standard library is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tomllib
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.toml"
FORMATS = ("ids", "svmlight", "csv")


@dataclass(frozen=True)
class Table:
    """A dataset as a table: one row per case, one text cell per column, one label per case."""

    columns: list[str]
    #: ``rows[i][j]`` is the value of column ``j`` in case ``i``, or None where it has none.
    rows: list[list[str | None]]
    #: 1 for the positive class of the manifest, 0 for the other.
    labels: list[int]


class DataError(Exception):
    """A file is missing, damaged or not what the manifest describes."""


def read_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    """Return the manifest, after checking that every dataset is fully described."""
    with path.open("rb") as stream:
        manifest = tomllib.load(stream)
    if "{file}" not in manifest.get("source", {}).get("url", ""):
        raise DataError(f"{path}: [source] url must contain {{file}}")
    for name, entry in manifest.get("datasets", {}).items():
        for key in ("file", "sha256", "bytes", "cases", "format", "positive", "negative"):
            if key not in entry:
                raise DataError(f"{path}: dataset {name!r} has no {key!r}")
        if entry["format"] not in FORMATS:
            raise DataError(f"{path}: dataset {name!r} has unknown format {entry['format']!r}")
        if entry["format"] == "csv" and "label_column" not in entry:
            raise DataError(f"{path}: dataset {name!r} is csv and has no 'label_column'")
    return manifest


def _entry(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    datasets: dict[str, dict[str, Any]] = manifest["datasets"]
    if name not in datasets:
        known = ", ".join(sorted(datasets))
        raise DataError(f"unknown dataset {name!r}; the manifest has: {known}")
    return datasets[name]


def verify(content: bytes, entry: dict[str, Any], what: str) -> None:
    """Raise unless ``content`` has the size and the SHA-256 of the manifest entry."""
    if len(content) != entry["bytes"]:
        raise DataError(f"{what}: {len(content)} bytes, the manifest says {entry['bytes']}")
    digest = hashlib.sha256(content).hexdigest()
    if digest != entry["sha256"]:
        raise DataError(f"{what}: SHA-256 {digest}, the manifest says {entry['sha256']}")


def _download(url: str) -> bytes:
    if not url.startswith("https://"):
        raise DataError(f"refusing to download from {url!r}: not an https address")
    with urllib.request.urlopen(url, timeout=120) as response:
        content: bytes = response.read()
    return content


def fetch(
    names: Iterable[str] | None = None,
    directory: Path | None = None,
    *,
    check_only: bool = False,
    download: Callable[[str], bytes] = _download,
    manifest: dict[str, Any] | None = None,
) -> list[Path]:
    """Make the named datasets (default: all) available in ``directory`` and return their paths.

    A file already there is verified and kept. A file that is missing is downloaded, unless
    ``check_only``, and written only once verified. Raises :class:`DataError` otherwise.
    """
    manifest = read_manifest() if manifest is None else manifest
    directory = MANIFEST.parent if directory is None else directory
    paths = []
    for name in sorted(manifest["datasets"]) if names is None else names:
        entry = _entry(manifest, name)
        path = directory / entry["file"]
        if path.exists():
            verify(path.read_bytes(), entry, str(path))
        elif check_only:
            raise DataError(f"{path}: not there; run tools/fetch_data.py {name}")
        else:
            url = manifest["source"]["url"].format(file=entry["file"])
            content = download(url)
            verify(content, entry, url)
            directory.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".part")
            partial.write_bytes(content)
            partial.replace(path)
        paths.append(path)
    return paths


def _label(text: str, entry: dict[str, Any], where: str) -> int:
    if text == entry["positive"]:
        return 1
    if text == entry["negative"]:
        return 0
    raise DataError(
        f"{where}: label {text!r} is neither {entry['positive']!r} nor {entry['negative']!r}"
    )


def parse(text: str, entry: dict[str, Any], source: str = "<text>") -> Table:
    """Read the content of a dataset file the way its manifest entry describes."""
    labels: list[int] = []
    sparse: list[dict[int, str]] = []  # per case: column number -> cell
    for number, line in enumerate(text.splitlines(), start=1):
        where = f"{source}:{number}"
        if not line.strip():
            continue
        cells: dict[int, str] = {}
        if entry["format"] == "csv":
            fields = [field.strip() for field in line.split(",")]
            label_column = entry["label_column"]
            if label_column >= len(fields):
                raise DataError(f"{where}: {len(fields)} cells, the label is in {label_column}")
            labels.append(_label(fields[label_column], entry, where))
            skipped = {label_column, *entry.get("drop_columns", [])}
            cells = {
                column: field
                for column, field in enumerate(fields)
                if column not in skipped and field != entry.get("missing")
            }
        else:
            tokens = line.split()
            labels.append(_label(tokens[0], entry, where))
            for token in tokens[1:]:
                column_text, _, value = token.partition(":")
                if not column_text.isdigit() or (entry["format"] == "svmlight") != bool(value):
                    raise DataError(f"{where}: cannot read {token!r} as {entry['format']}")
                if int(column_text) in cells:
                    raise DataError(f"{where}: column {column_text} is given twice")
                cells[int(column_text)] = value or "1"
        sparse.append(cells)

    numbers = sorted({column for cells in sparse for column in cells})
    position = {column: j for j, column in enumerate(numbers)}
    rows: list[list[str | None]] = []
    for cells in sparse:
        row: list[str | None] = [None] * len(numbers)
        for column, value in cells.items():
            row[position[column]] = value
        rows.append(row)
    return Table(columns=[str(column) for column in numbers], rows=rows, labels=labels)


def load(
    name: str, directory: Path | None = None, *, manifest: dict[str, Any] | None = None
) -> Table:
    """Read a fetched dataset, after verifying the file.

    Raises :class:`DataError` if the file is not there or is not the one of the manifest.
    """
    manifest = read_manifest() if manifest is None else manifest
    entry = _entry(manifest, name)
    (path,) = fetch([name], directory, check_only=True, manifest=manifest)
    table = parse(path.read_text(encoding="utf-8"), entry, str(path))
    if len(table.rows) != entry["cases"]:
        raise DataError(f"{path}: {len(table.rows)} cases, the manifest says {entry['cases']}")
    return table


def main(arguments: list[str] | None = None) -> int:
    """Run the command line. Returns the exit code."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("names", nargs="*", help="datasets to fetch (default: all)")
    parser.add_argument(
        "--check", action="store_true", help="verify the files present, download nothing"
    )
    parser.add_argument(
        "--directory", type=Path, default=None, help="where the files go (default: data/)"
    )
    options = parser.parse_args(arguments)
    try:
        manifest = read_manifest()
        for name in options.names or sorted(manifest["datasets"]):
            (path,) = fetch([name], options.directory, check_only=options.check, manifest=manifest)
            entry = manifest["datasets"][name]
            print(f"{name:<10} {entry['cases']:>7} cases  {entry['bytes']:>8} bytes  {path}")
    except (DataError, OSError) as error:
        print(f"fetch_data: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
