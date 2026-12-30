"""HuggingFace Storage Bucket I/O helpers for binesh/tbucket (Colab-friendly).

Never logs or prints HF_TOKEN values. Supports both the huggingface_hub >= 1.5
Python Bucket API and the `hf buckets` CLI as a fallback.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

DEFAULT_BUCKET = "binesh/tbucket"
DEFAULT_OUT_PREFIX = "fliplens_icml27"


def resolve_hf_token() -> str | None:
    """Resolve HF token from env or Colab Secrets without printing it."""
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    try:
        from google.colab import userdata  # type: ignore

        tok = userdata.get("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok
            return tok
    except Exception:
        pass
    return None


def _bucket_uri(bucket: str, remote_path: str) -> str:
    clean = remote_path.strip("/")
    return f"hf://buckets/{bucket}/{clean}" if clean else f"hf://buckets/{bucket}"


def _run_cli(args: list[str], token: str | None) -> None:
    hf_bin = shutil.which("hf")
    if not hf_bin:
        raise RuntimeError(
            "Neither huggingface_hub bucket API nor `hf` CLI is available. "
            "Install `huggingface_hub>=1.5.0`."
        )
    env = os.environ.copy()
    if token:
        env["HF_TOKEN"] = token
    res = subprocess.run([hf_bin, *args], env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(args)}")


def list_prefix(remote_prefix: str = "", bucket: str = DEFAULT_BUCKET, recursive: bool = True) -> list[dict]:
    """List files under a bucket prefix."""
    token = resolve_hf_token()
    try:
        from huggingface_hub import list_bucket_tree  # type: ignore

        items = list_bucket_tree(
            bucket,
            prefix=remote_prefix.strip("/") or None,
            recursive=recursive,
            token=token,
        )
        return [
            {
                "path": getattr(it, "path", it["path"] if isinstance(it, dict) else str(it)),
                "type": getattr(it, "type", it.get("type") if isinstance(it, dict) else "file"),
                "size": getattr(it, "size", it.get("size", 0) if isinstance(it, dict) else 0),
            }
            for it in items
        ]
    except ImportError:
        import json
        import urllib.request

        prefix = remote_prefix.strip("/")
        rec = "true" if recursive else "false"
        base = f"https://huggingface.co/api/buckets/{bucket}/tree"
        url = f"{base}/{prefix}?recursive={rec}" if prefix else f"{base}?recursive={rec}"
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))


def cp_from_bucket(remote_path: str, local_path: str | Path, bucket: str = DEFAULT_BUCKET) -> Path:
    """Download a single file from a HuggingFace bucket to local_path."""
    token = resolve_hf_token()
    local = Path(local_path)
    local.parent.mkdir(parents=True, exist_ok=True)
    remote = remote_path.strip("/")
    try:
        from huggingface_hub import download_bucket_files  # type: ignore

        download_bucket_files(bucket, files=[(remote, str(local))], token=token)
        return local
    except Exception:
        _run_cli(["buckets", "cp", _bucket_uri(bucket, remote), str(local)], token)
        return local


def cp_to_bucket(local_path: str | Path, remote_path: str, bucket: str = DEFAULT_BUCKET) -> str:
    """Upload a single local file to a HuggingFace bucket."""
    token = resolve_hf_token()
    local = Path(local_path)
    remote = remote_path.strip("/")
    try:
        from huggingface_hub import batch_bucket_files  # type: ignore

        batch_bucket_files(bucket, add=[(str(local), remote)], token=token)
        return _bucket_uri(bucket, remote)
    except Exception:
        _run_cli(["buckets", "cp", str(local), _bucket_uri(bucket, remote)], token)
        return _bucket_uri(bucket, remote)


def sync_from_bucket(
    remote_prefix: str,
    local_dir: str | Path,
    bucket: str = DEFAULT_BUCKET,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> Path:
    """Sync a bucket directory prefix down to local_dir."""
    token = resolve_hf_token()
    local = Path(local_dir)
    local.mkdir(parents=True, exist_ok=True)
    uri = _bucket_uri(bucket, remote_prefix)
    try:
        from huggingface_hub import sync_bucket  # type: ignore

        kwargs = {"token": token}
        if include:
            kwargs["include"] = include
        if exclude:
            kwargs["exclude"] = exclude
        sync_bucket(uri, str(local), **kwargs)
        return local
    except Exception:
        cmd = ["buckets", "sync", uri, str(local)]
        for pat in include or []:
            cmd.extend(["--include", pat])
        for pat in exclude or []:
            cmd.extend(["--exclude", pat])
        _run_cli(cmd, token)
        return local


def sync_to_bucket(
    local_dir: str | Path,
    remote_prefix: str,
    bucket: str = DEFAULT_BUCKET,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> str:
    """Sync a local directory up to a bucket prefix."""
    token = resolve_hf_token()
    local = Path(local_dir)
    uri = _bucket_uri(bucket, remote_prefix)
    try:
        from huggingface_hub import sync_bucket  # type: ignore

        kwargs = {"token": token}
        if include:
            kwargs["include"] = include
        if exclude:
            kwargs["exclude"] = exclude
        sync_bucket(str(local), uri, **kwargs)
        return uri
    except Exception:
        cmd = ["buckets", "sync", str(local), uri]
        for pat in include or []:
            cmd.extend(["--include", pat])
        for pat in exclude or []:
            cmd.extend(["--exclude", pat])
        _run_cli(cmd, token)
        return uri
