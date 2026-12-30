#!/usr/bin/env python3
"""Download the latest successful native Cluster Flash SFT checkpoint."""
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request
from urllib.request import HTTPRedirectHandler
import zipfile
import io

OWNER = "NodescaleAi"
REPO = "Cluster-ai"
WORKFLOW = "native-training.yml"
ARTIFACT_NAME = "cluster-ai-native-training"
DEST = Path.home() / ".clusterai" / "cluster_ai.pt"
API = f"https://api.github.com/repos/{OWNER}/{REPO}"

def request(url):
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ClusterAI-Termux-Checkpoint-Installer",
    }
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        return response.read()

def download_archive(url):
    """Fetch the authenticated GitHub artifact redirect, then its signed URL anonymously."""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ClusterAI-Termux-Checkpoint-Installer",
    }
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    class StopRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, response_headers, new_url):
            return None

    request_obj = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(StopRedirect)
    try:
        with opener.open(request_obj, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            detail = exc.read(500).decode("utf-8", errors="replace")
            raise RuntimeError(f"Artifact API returned HTTP {exc.code}: {detail}") from exc
        signed_url = exc.headers.get("Location")
        if not signed_url:
            raise RuntimeError("Artifact API redirect did not include a download URL.") from exc
        # GitHub's redirect URL is short-lived and self-authenticating. Do not forward
        # the GitHub bearer token to the external artifact-storage host.
        clean_request = urllib.request.Request(
            signed_url,
            headers={"User-Agent": "ClusterAI-Termux-Checkpoint-Installer"},
        )
        with urllib.request.urlopen(clean_request, timeout=120) as response:
            return response.read()


def main():
    try:
        public_url = f"https://github.com/{OWNER}/{REPO}/releases/download/termux-v0.1.0/cluster_ai.pt"
        try:
            public_request = urllib.request.Request(public_url, headers={"User-Agent": "ClusterAI-Termux-Checkpoint-Installer"})
            DEST.parent.mkdir(parents=True, exist_ok=True)
            temp = DEST.with_suffix(".pt.download")
            print("Downloading public Cluster AI checkpoint...")
            with urllib.request.urlopen(public_request, timeout=120) as source, temp.open("wb") as target:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
            if temp.stat().st_size < 1024:
                temp.unlink(missing_ok=True)
                raise RuntimeError("Downloaded checkpoint is unexpectedly small.")
            temp.replace(DEST)
            print(f"Checkpoint installed: {DEST}")
            return
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
        workflow = json.loads(request(f"{API}/actions/workflows/{WORKFLOW}"))
        runs_url = f"{API}/actions/workflows/{workflow['id']}/runs?status=success&per_page=30"
        runs = json.loads(request(runs_url)).get("workflow_runs", [])
        selected = None
        for run in runs:
            artifacts = json.loads(request(f"{API}/actions/runs/{run['id']}/artifacts"))
            for artifact in artifacts.get("artifacts", []):
                if artifact.get("name") == ARTIFACT_NAME and not artifact.get("expired"):
                    selected = (run, artifact)
                    break
            if selected:
                break
        if not selected:
            raise RuntimeError(
                "No unexpired successful training artifact was found. "
                "A new successful Native-only Cluster AI training run must finish first."
            )
        run, artifact = selected
        print(f"Downloading checkpoint from successful training run #{run['run_number']}...")
        archive = download_archive(artifact["archive_download_url"])
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            names = zf.namelist()
            candidates = [
                name for name in names
                if name.endswith("/cluster_ai_sft_best.pt")
            ]
            if not candidates:
                candidates = [
                    name for name in names
                    if name.endswith("/cluster_ai_sft.pt")
                ]
            if not candidates:
                raise RuntimeError(
                    "Artifact downloaded, but it contains no SFT checkpoint "
                    "(cluster_ai_sft_best.pt or cluster_ai_sft.pt)."
                )
            member = candidates[0]
            DEST.parent.mkdir(parents=True, exist_ok=True)
            temp = DEST.with_suffix(".pt.download")
            with zf.open(member) as source, temp.open("wb") as target:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
            if temp.stat().st_size < 1024:
                temp.unlink(missing_ok=True)
                raise RuntimeError("Downloaded checkpoint is unexpectedly small.")
            temp.replace(DEST)
        print(f"Checkpoint installed: {DEST}")
        print("Start Cluster Flash with: clusterai --cpu")
        print("This is the experimental SFT checkpoint; answer quality is not guaranteed.")
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            print(
                "GitHub denied artifact access. For a private/restricted artifact, "
                "set GH_TOKEN to a GitHub token with Actions: read permission, then retry.",
                file=sys.stderr,
            )
        else:
            print(f"GitHub request failed: HTTP {exc.code}: {exc.reason}", file=sys.stderr)
        sys.exit(1)
    except (urllib.error.URLError, zipfile.BadZipFile, KeyError, ValueError, RuntimeError) as exc:
        print(f"Checkpoint download failed: {exc}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
