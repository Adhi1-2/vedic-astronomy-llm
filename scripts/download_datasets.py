"""Download approved open/public-domain Vedic astronomy resources with caching & integrity checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import load_yaml
from src.utils.tracking import sha256_file


def _resolve_archive_org_txt(identifier: str, timeout: int = 20) -> list[str]:
    """Query Archive.org metadata API to discover public-domain djvu.txt/txt download URLs."""
    meta_url = f"https://archive.org/metadata/{identifier}"
    resp = requests.get(meta_url, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    urls: list[str] = []
    for f in data.get("files", []):
        name = str(f.get("name", ""))
        if name.endswith("_djvu.txt") or (name.endswith(".txt") and "meta" not in name.lower()):
            urls.append(f"https://archive.org/download/{identifier}/{name}")
    return urls


def _download_file(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 15):
                if chunk:
                    fh.write(chunk)
    return dest


def download_approved_sources(
    catalog_path: str | Path = "datasets/dataset_catalog.yaml",
    raw_dir: str | Path = "data/raw",
    include_review_required: bool = False,
) -> dict[str, Any]:
    catalog = load_yaml(catalog_path)
    out_root = Path(raw_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    provenance: list[dict[str, Any]] = []
    for src in catalog.get("sources", []):
        src_id = src["id"]
        status = src.get("status", "review_required")
        url = str(src.get("url", ""))

        if url.startswith("local://"):
            provenance.append({"id": src_id, "status": "local_seed", "downloaded": False})
            continue
        if status != "approved" and not include_review_required:
            provenance.append({"id": src_id, "status": f"skipped_{status}", "downloaded": False})
            continue
        if src.get("type") in ("code_reference", "hf_dataset"):
            provenance.append({"id": src_id, "status": f"manual_step_{src['type']}", "url": url, "downloaded": False})
            continue

        dest_dir = out_root / src_id
        cached = list(dest_dir.glob("*.txt")) if dest_dir.exists() else []
        if cached:
            print(f"[CACHE] {src_id}: found {len(cached)} cached file(s) in {dest_dir}")
            provenance.append(
                {
                    "id": src_id,
                    "status": "cached",
                    "downloaded": False,
                    "files": [{"path": str(p), "sha256": sha256_file(p)} for p in cached],
                }
            )
            continue

        candidate_urls = list(src.get("download_urls", []) or [])
        if not candidate_urls and "archive.org/details/" in url:
            identifier = url.rstrip("/").split("/")[-1]
            try:
                candidate_urls = _resolve_archive_org_txt(identifier)
            except Exception as exc:
                print(f"[WARN] Could not query Archive.org metadata for {src_id}: {exc}")

        if not candidate_urls:
            print(f"[SKIP] {src_id}: no direct downloadable text URL discovered automatically ({url})")
            provenance.append({"id": src_id, "status": "no_direct_url", "url": url, "downloaded": False})
            continue

        saved_files = []
        for dl_url in candidate_urls[:2]:
            fname = dl_url.split("/")[-1]
            dest = dest_dir / fname
            try:
                print(f"[DOWNLOAD] {src_id} <- {dl_url}")
                _download_file(dl_url, dest)
                saved_files.append({"path": str(dest), "url": dl_url, "sha256": sha256_file(dest)})
            except Exception as exc:
                print(f"[ERROR] Failed {dl_url}: {exc}")

        provenance.append(
            {
                "id": src_id,
                "license": src.get("license"),
                "source_url": url,
                "status": "downloaded" if saved_files else "failed",
                "downloaded": bool(saved_files),
                "files": saved_files,
            }
        )

    prov_path = out_root / "download_provenance.json"
    with prov_path.open("w", encoding="utf-8") as fh:
        json.dump(provenance, fh, indent=2, ensure_ascii=False)
    print(f"[DONE] Provenance written to {prov_path}")
    return {"provenance_path": str(prov_path), "items": provenance}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download approved Vedic astronomy sources.")
    parser.add_argument("--catalog", default="datasets/dataset_catalog.yaml")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--include-review-required", action="store_true")
    args = parser.parse_args()
    download_approved_sources(args.catalog, args.raw_dir, args.include_review_required)


if __name__ == "__main__":
    main()
