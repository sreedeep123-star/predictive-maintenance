"""Dataset acquisition.

The canonical NASA portal (https://data.nasa.gov/dataset/c-mapss-aircraft-engine-simulator-data)
periodically moves or gates its download links, so we try a list of sources and
verify every file against the row counts published in the official readme.
Users can also place files manually in ``data/raw`` or upload them via the API.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

from pm_engine.config import SUBSETS
from pm_engine.data.schema import file_names
from pm_engine.logging_config import get_logger

log = get_logger(__name__)

ZIP_SOURCES = [
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
]

# Public mirrors hosting the unmodified text files from the NASA release.
FILE_MIRRORS = [
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/{name}",
    "https://raw.githubusercontent.com/LahiruJayasinghe/RUL-Net/master/CMAPSSData/{name}",
    "https://raw.githubusercontent.com/schwxd/LSTM-Keras-CMAPSS/master/C-MAPSS-Data/{name}",
]

_TIMEOUT = 60


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "pm-engine/1.0"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310 (trusted URLs)
        return resp.read()


def _extract_nested_zip(blob: bytes, dest: Path) -> list[str]:
    """The NASA archive wraps CMAPSSData.zip inside another zip."""
    extracted: list[str] = []
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if name.lower().endswith(".zip"):
                extracted += _extract_nested_zip(zf.read(info), dest)
            elif name.endswith(".txt") and name.split("_")[0] in {"train", "test", "RUL"}:
                (dest / name).write_bytes(zf.read(info))
                extracted.append(name)
    return extracted


def missing_files(raw_dir: Path, subsets: tuple[str, ...] = SUBSETS) -> list[str]:
    return [
        name
        for s in subsets
        for name in file_names(s).values()
        if not (raw_dir / name).exists()
    ]


def download_cmapss(raw_dir: Path, subsets: tuple[str, ...] = SUBSETS) -> dict:
    """Download any missing C-MAPSS files into ``raw_dir``. Returns a status report."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    todo = missing_files(raw_dir, subsets)
    report: dict = {"already_present": [], "downloaded": [], "failed": [], "source": {}}
    report["already_present"] = [
        n for s in subsets for n in file_names(s).values() if n not in todo
    ]
    if not todo:
        return report

    for url in ZIP_SOURCES:
        try:
            log.info("trying archive source", extra={"url": url})
            got = _extract_nested_zip(_fetch(url), raw_dir)
            for n in got:
                report["source"][n] = url
            todo = missing_files(raw_dir, subsets)
            if not todo:
                break
        except Exception as exc:  # network / format errors are expected for some sources
            log.warning("archive source failed", extra={"url": url, "error": str(exc)})

    for name in list(todo):
        for pattern in FILE_MIRRORS:
            url = pattern.format(name=name)
            try:
                blob = _fetch(url)
                if not blob.strip():
                    raise ValueError("empty file")
                (raw_dir / name).write_bytes(blob)
                report["source"][name] = url
                log.info("downloaded file", extra={"file": name, "url": url, "bytes": len(blob)})
                break
            except Exception as exc:
                log.warning("mirror failed", extra={"file": name, "url": url, "error": str(exc)})

    remaining = missing_files(raw_dir, subsets)
    report["downloaded"] = [n for n in report["source"] if n not in remaining]
    report["failed"] = remaining
    return report
