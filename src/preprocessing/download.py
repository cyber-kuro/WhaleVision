"""Download the right whale archive from Zenodo and verify its checksum.

Usage: python -m src.preprocessing.download
"""

from __future__ import annotations

import hashlib
import ssl
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/18776518/files/Sythentic_SRW_Data.zip/content"
MD5 = "6009106c7a5bf6ee3ca10d270498dc25"
RAW_DIR = Path("data/raw/zenodo_18776518")


def extract(archive: Path, destination: Path) -> int:
    """Extract image and label files, refusing paths outside destination."""
    destination = destination.resolve()
    count = 0
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            if info.is_dir() or info.filename.startswith("__MACOSX"):
                continue
            if not info.filename.lower().endswith((".tif", ".txt")):
                continue
            target = (destination / info.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe path in archive: {info.filename}")
            bundle.extract(info, destination)
            count += 1
    return count


def fetch(url: str, target: Path) -> None:
    """Download url to target with certificate checks on.

    Some python.org installs on macOS ship without root certificates, so the
    certifi bundle is used when it is installed.
    """
    try:
        import certifi

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()

    partial = target.with_suffix(".part")
    try:
        with urllib.request.urlopen(url, context=context, timeout=60) as response:
            partial.write_bytes(response.read())
    except urllib.error.URLError as error:
        raise SystemExit(
            f"Download failed: {error.reason}\n"
            f"Try 'pip install certifi', or download {url} in a browser "
            f"and save it as {target}."
        ) from error
    partial.replace(target)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / "Sythentic_SRW_Data.zip"
    if not archive.exists():
        print(f"Downloading {URL}")
        fetch(URL, archive)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != MD5:
        raise SystemExit(f"Checksum mismatch for {archive}: {digest}")
    print(f"Checksum OK. Extracted {extract(archive, RAW_DIR)} files to {RAW_DIR}")


if __name__ == "__main__":
    main()
