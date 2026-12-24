"""The tool that fetches the datasets and reads them as tables. Nothing here uses the network."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import fetch_data


def entry_for(content: bytes, **fields: Any) -> dict[str, Any]:
    return {
        "file": "toy.txt",
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "cases": content.count(b"\n"),
        "positive": "1",
        "negative": "0",
        **fields,
    }


def manifest_for(entry: dict[str, Any]) -> dict[str, Any]:
    return {"source": {"url": "https://example.invalid/{file}"}, "datasets": {"toy": entry}}


def test_the_manifest_of_the_repository_is_complete() -> None:
    manifest = fetch_data.read_manifest()
    assert manifest["source"]["url"].startswith("https://")
    assert sorted(manifest["datasets"]) == [
        "adult",
        "breast",
        "heart",
        "mushrooms",
        "phishing",
        "skin",
        "splice",
    ]
    for entry in manifest["datasets"].values():
        assert len(entry["sha256"]) == 64
        assert int(entry["sha256"], 16) >= 0
        assert entry["licence"]
        assert entry["origin"]
        assert entry["reference"]


def test_ids_format() -> None:
    entry = entry_for(b"", format="ids", positive="+1", negative="-1")
    table = fetch_data.parse("+1 3 7\n-1 7\n\n-1\n", entry)
    assert table.columns == ["3", "7"]
    assert table.rows == [["1", "1"], [None, "1"], [None, None]]
    assert table.labels == [1, 0, 0]


def test_svmlight_format() -> None:
    entry = entry_for(b"", format="svmlight", positive="1", negative="2")
    table = fetch_data.parse("1 1:59 3:82\n2 2:0.5 3:82 \n", entry)
    assert table.columns == ["1", "2", "3"]
    # Values are kept as written: they are categories, not numbers.
    assert table.rows == [["59", None, "82"], [None, "0.5", "82"]]
    assert table.labels == [1, 0]


def test_csv_format() -> None:
    entry = entry_for(
        b"", format="csv", label_column=3, drop_columns=[0], missing="?", positive="4", negative="2"
    )
    table = fetch_data.parse("1001,5,?,2\n1002, 3 ,1,4\n", entry)
    assert table.columns == ["1", "2"]
    assert table.rows == [["5", None], ["3", "1"]]
    assert table.labels == [0, 1]


@pytest.mark.parametrize(
    ("format_", "text", "message"),
    [
        ("ids", "+1 3\n0 4\n", "<text>:2: label '0' is neither"),
        ("ids", "+1 3:1\n", "cannot read '3:1' as ids"),
        ("svmlight", "+1 3\n", "cannot read '3' as svmlight"),
        ("svmlight", "+1 x:1\n", "cannot read 'x:1' as svmlight"),
        ("svmlight", "+1 2:1 2:5\n", "column 2 is given twice"),
    ],
)
def test_lines_that_are_not_in_the_format_are_refused(
    format_: str, text: str, message: str
) -> None:
    entry = entry_for(b"", format=format_, positive="+1", negative="-1")
    with pytest.raises(fetch_data.DataError, match=message):
        fetch_data.parse(text, entry)


def test_a_file_is_kept_only_if_it_is_the_one_of_the_manifest(tmp_path: Path) -> None:
    content = b"1 1:5\n0 1:6\n"
    manifest = manifest_for(entry_for(content, format="svmlight"))
    asked: list[str] = []

    def download(url: str) -> bytes:
        asked.append(url)
        return content

    (path,) = fetch_data.fetch(["toy"], tmp_path, download=download, manifest=manifest)
    assert asked == ["https://example.invalid/toy.txt"]
    assert path.read_bytes() == content
    assert fetch_data.load("toy", tmp_path, manifest=manifest).labels == [1, 0]

    # Already there and intact: verified, not downloaded again.
    fetch_data.fetch(["toy"], tmp_path, download=download, manifest=manifest)
    assert len(asked) == 1

    # Changed on disk: refused, whether fetching or loading.
    path.write_bytes(b"1 1:5\n0 1:7\n")
    with pytest.raises(fetch_data.DataError, match="SHA-256"):
        fetch_data.fetch(["toy"], tmp_path, download=download, manifest=manifest)
    with pytest.raises(fetch_data.DataError, match="SHA-256"):
        fetch_data.load("toy", tmp_path, manifest=manifest)


@pytest.mark.parametrize("served", [b"1 1:5\n0 1:7\n", b"1 1:5\n", b""])
def test_a_download_that_does_not_match_is_not_written(tmp_path: Path, served: bytes) -> None:
    manifest = manifest_for(entry_for(b"1 1:5\n0 1:6\n", format="svmlight"))
    with pytest.raises(fetch_data.DataError, match="the manifest says"):
        fetch_data.fetch(["toy"], tmp_path, download=lambda _: served, manifest=manifest)
    assert list(tmp_path.iterdir()) == []


def test_nothing_is_downloaded_when_only_checking(tmp_path: Path) -> None:
    manifest = manifest_for(entry_for(b"1 1:5\n", format="svmlight"))

    def download(url: str) -> bytes:
        raise AssertionError(f"downloaded {url}")

    with pytest.raises(fetch_data.DataError, match="not there"):
        fetch_data.fetch(["toy"], tmp_path, check_only=True, download=download, manifest=manifest)
    with pytest.raises(fetch_data.DataError, match="unknown dataset 'other'"):
        fetch_data.fetch(["other"], tmp_path, download=download, manifest=manifest)


def test_only_https_addresses_are_downloaded() -> None:
    with pytest.raises(fetch_data.DataError, match="not an https address"):
        fetch_data._download("file:///etc/hosts")


def test_the_number_of_cases_is_checked(tmp_path: Path) -> None:
    content = b"1 1:5\n0 1:6\n"
    manifest = manifest_for(entry_for(content, format="svmlight") | {"cases": 3})
    fetch_data.fetch(["toy"], tmp_path, download=lambda _: content, manifest=manifest)
    with pytest.raises(fetch_data.DataError, match="2 cases, the manifest says 3"):
        fetch_data.load("toy", tmp_path, manifest=manifest)
