#!/usr/bin/env python3
"""Fetch selected licensed MOT language archives and convert article paragraphs to UTF-8 files.

Raw archives, extracted corpora, and provenance manifests are written locally and should
never be committed to Git. The script does not download all 5.6 GB of MOT by default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Iterable

RELEASE_API = "https://api.github.com/repos/bltlab/mot/releases"
USER_AGENT = "ClusterAI-MOT-importer/0.1"
LANGUAGE_CODE = re.compile(r"^[a-z]{3}$")
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 200_000
MAX_TOTAL_JSON_BYTES = 2 * 1024 * 1024 * 1024


def request_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def safe_member_name(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and all(part not in ("..", "") for part in path.parts)


def article_paragraphs(document: object) -> Iterable[str]:
    if not isinstance(document, dict):
        return
    paragraphs = document.get("paragraphs")
    if isinstance(paragraphs, list):
        for paragraph in paragraphs:
            if isinstance(paragraph, str):
                cleaned = paragraph.strip()
                if cleaned:
                    yield cleaned


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                digest.update(chunk)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def convert_archive(archive_path: Path, language: str, output_path: Path) -> tuple[int, int]:
    paragraph_count = 0
    byte_count = 0
    json_bytes = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".part")
    try:
        with tarfile.open(archive_path, "r:gz") as archive, temporary.open("w", encoding="utf-8", newline="\n") as output:
            members = archive.getmembers()
            if len(members) > MAX_ARCHIVE_MEMBERS:
                raise ValueError(f"{archive_path.name}: archive contains too many entries")
            for member in members:
                if not safe_member_name(member.name):
                    raise ValueError(f"{archive_path.name}: unsafe archive path: {member.name}")
                if not member.isfile() or not member.name.lower().endswith(".json"):
                    continue
                # MOT groups documents by content type. Use article text only.
                if "article" not in PurePosixPath(member.name).parts:
                    continue
                if member.size > MAX_JSON_BYTES:
                    continue
                json_bytes += member.size
                if json_bytes > MAX_TOTAL_JSON_BYTES:
                    raise ValueError(f"{archive_path.name}: JSON extraction limit exceeded")
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                with stream:
                    document = json.loads(stream.read().decode("utf-8"))
                for paragraph in article_paragraphs(document):
                    output.write(paragraph + "\n\n")
                    paragraph_count += 1
                    byte_count += len(paragraph.encode("utf-8"))
        temporary.replace(output_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return paragraph_count, byte_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Download selected MOT language archives and prepare article text.")
    parser.add_argument("--languages", required=True, help="Comma-separated ISO 639-3 codes, e.g. ben,urd")
    parser.add_argument("--output-dir", type=Path, default=Path("language_data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/mot"))
    parser.add_argument("--release-tag", help="MOT release tag; defaults to the latest published release")
    parser.add_argument("--max-archive-mb", type=int, default=350, help="Skip larger archives (default: 350 MB)")
    args = parser.parse_args()

    languages = sorted({item.strip().lower() for item in args.languages.split(",") if item.strip()})
    invalid = [code for code in languages if not LANGUAGE_CODE.fullmatch(code)]
    if not languages or invalid:
        parser.error("languages must be comma-separated three-letter ISO 639-3 codes")

    endpoint = RELEASE_API + (f"/tags/{args.release_tag}" if args.release_tag else "/latest")
    release = request_json(endpoint)
    release_tag = release["tag_name"]
    max_bytes = args.max_archive_mb * 1024 * 1024
    assets = release.get("assets", [])
    manifest = {
        "dataset": "Multilingual Open Text (MOT)",
        "release": release_tag,
        "release_url": release.get("html_url"),
        "collection_license": "CC BY 4.0 (verify the exact release terms and provide attribution)",
        "paper": "Palen-Michel, Kim, and Lignos (LREC 2022), https://aclanthology.org/2022.lrec-1.224/",
        "archives": [],
        "outputs": {},
    }

    for language in languages:
        matches = [asset for asset in assets if asset["name"].startswith(language + "_") and asset["name"].endswith(".tgz")]
        if not matches:
            print(f"SKIP {language}: no archive found in MOT {release_tag}")
            continue
        accepted = [asset for asset in matches if asset.get("size", 0) <= max_bytes]
        skipped = [asset for asset in matches if asset.get("size", 0) > max_bytes]
        for asset in skipped:
            print(f"SKIP {asset['name']}: {asset['size'] / (1024 * 1024):.1f} MB exceeds limit; raise --max-archive-mb to include it")
        part_paths = []
        total_paragraphs = 0
        total_bytes = 0
        for asset in accepted:
            archive_path = args.cache_dir / release_tag / asset["name"]
            if archive_path.exists() and archive_path.stat().st_size == asset["size"]:
                digest = sha256_file(archive_path)
                print(f"CACHED {asset['name']}")
            else:
                print(f"Downloading {asset['name']} ({asset['size'] / (1024 * 1024):.1f} MB)...")
                digest = download_file(asset["browser_download_url"], archive_path)
            part_path = args.output_dir / ".mot_parts" / release_tag / f"{asset['name']}.txt"
            count, size = convert_archive(archive_path, language, part_path)
            part_paths.append(part_path)
            total_paragraphs += count
            total_bytes += size
            manifest["archives"].append({
                "name": asset["name"],
                "url": asset["browser_download_url"],
                "size_bytes": asset["size"],
                "sha256": digest,
                "language": language,
            })
            print(f"Parsed {language}: {count} paragraphs from {asset['name']}")

        if part_paths:
            output_path = args.output_dir / f"{language}.txt"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8", newline="\\n") as combined:
                for part_path in part_paths:
                    with part_path.open("r", encoding="utf-8") as part:
                        combined.write(part.read())
            manifest["outputs"][language] = {
                "paragraphs": total_paragraphs,
                "utf8_bytes": total_bytes,
                "file": str(output_path),
            }
            print(f"Prepared {language}: {total_paragraphs} total paragraphs")

    manifest_path = args.output_dir / "mot_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest: {manifest_path}")
    print("Review attribution, language quality, and data audit warnings before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
