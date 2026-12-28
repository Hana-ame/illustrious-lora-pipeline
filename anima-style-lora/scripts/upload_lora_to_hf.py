#!/usr/bin/env python3
"""Upload one trained LoRA checkpoint to HuggingFace Hub (resume-safe, size-verified).

Token is read from the runtime environment/storage only (never stored in this repo):
  HF_TOKEN / HUGGINGFACE_HUB_TOKEN / HUGGING_FACE_HUB_TOKEN
  HF_TOKEN_FILE (explicit token file), then $HF_HOME/token, ~/.cache/huggingface/token,
  ~/.huggingface/token.

Remote filename layout:
  outputs/rank_sweep/rank_<n>/lora/<file> -> rank_<n>/<file>
  any other local path                     -> loras/<file>

Exit codes: 0 ok/already uploaded, 2 config/token error, 3 local file error, 4 hub error.
"""
import argparse
import os
import sys
from pathlib import Path


def resolve_token() -> str:
    for env_name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(env_name, "").strip()
        if value:
            return value

    token_file_env = os.environ.get("HF_TOKEN_FILE", "").strip()
    candidates = []
    if token_file_env:
        explicit = Path(token_file_env).expanduser()
        if not explicit.is_file():
            raise SystemExit(f"[hf] ERROR: HF_TOKEN_FILE not found: {explicit}")
        candidates.append(explicit)
    else:
        hf_home = os.environ.get("HF_HOME", "").strip()
        if hf_home:
            candidates.append(Path(hf_home).expanduser() / "token")
        home = Path.home()
        candidates.extend([
            home / ".cache" / "huggingface" / "token",
            home / ".huggingface" / "token",
        ])
    for path in candidates:
        try:
            if path.is_file():
                token = path.read_text(encoding="utf-8").strip()
                if token:
                    return token
        except OSError:
            continue
    raise SystemExit(
        "[hf] ERROR: no HuggingFace token found. Set HF_TOKEN, HF_TOKEN_FILE, "
        "or log in with `hf auth login` (token is never written to the repo)."
    )


def infer_remote_path(local_path: Path) -> str:
    parts = local_path.resolve().parts
    for i, part in enumerate(parts):
        if (
            part == "rank_sweep"
            and i + 3 < len(parts)
            and parts[i + 2] == "lora"
        ):
            rel_parts = [parts[i + 1], *parts[i + 3:]]
            return "/".join(rel_parts)
    return f"loras/{local_path.name}"


def validate_remote_path(remote_path: str) -> str:
    p = remote_path.strip().lstrip("/")
    parts = [s for s in p.split("/") if s]
    if not parts or any(s in (".", "..") for s in parts):
        raise SystemExit(f"[hf] ERROR: invalid remote path: {remote_path!r}")
    return "/".join(parts)


def item_size(item):
    size = getattr(item, "size", None)
    if size is not None:
        try:
            return int(size)
        except (TypeError, ValueError):
            pass
    lfs = getattr(item, "lfs", None)
    if isinstance(lfs, dict) and lfs.get("size") is not None:
        return int(lfs["size"])
    if isinstance(item, dict):
        if item.get("size") is not None:
            return int(item["size"])
        lfs = item.get("lfs")
        if isinstance(lfs, dict) and lfs.get("size") is not None:
            return int(lfs["size"])
    return None


def remote_size(api, repo_id: str, remote_path: str, repo_type: str):
    """Return remote file size in bytes, or None if missing/unavailable."""
    try:
        entries = api.get_paths_info(
            repo_id=repo_id, paths=[remote_path], repo_type=repo_type
        )
    except Exception:
        return None
    for item in entries or []:
        path = item.get("path") if isinstance(item, dict) else getattr(item, "path", None)
        if path in (None, remote_path):
            return item_size(item)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("local_file", nargs="?", help="local LoRA .safetensors file")
    ap.add_argument("--repo", default=os.environ.get("HF_LORA_REPO", "Hana-ame/anima-tsukiyo-lora"))
    ap.add_argument("--repo-type", default=os.environ.get("HF_LORA_REPO_TYPE", "model"),
                    choices=("model", "dataset"))
    ap.add_argument("--private", default=os.environ.get("HF_LORA_PRIVATE", "1"),
                    choices=("0", "1"), help="1 = create repo as private (default)")
    ap.add_argument("--remote-path", default=None)
    ap.add_argument("--skip-existing", default=os.environ.get("HF_UPLOAD_SKIP_EXISTING", "1"),
                    choices=("0", "1"))
    ap.add_argument("--check", action="store_true",
                    help="validate token and ensure repo exists, without uploading")
    args = ap.parse_args()

    if not args.repo or "/" not in args.repo:
        print(f"[hf] ERROR: invalid HF_LORA_REPO: {args.repo!r}", file=sys.stderr)
        return 2
    try:
        token = resolve_token()
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        print(f"[hf] ERROR: huggingface_hub is not installed: {exc}", file=sys.stderr)
        return 2

    api = HfApi(token=token)
    private = args.private == "1"
    try:
        api.create_repo(
            repo_id=args.repo,
            repo_type=args.repo_type,
            private=private,
            exist_ok=True,
        )
    except Exception as exc:
        print(f"[hf] ERROR: cannot access/create repo {args.repo}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

    if args.check:
        token_source = "HF_TOKEN/HF_TOKEN_FILE/HF_HOME" if not os.environ.get("HF_TOKEN_FILE") else "HF_TOKEN_FILE"
        print(f"[hf] check OK: repo={args.repo} repo_type={args.repo_type} private={private} token_source={token_source}", flush=True)
        return 0

    if not args.local_file:
        print("[hf] ERROR: local_file is required unless --check is used", file=sys.stderr)
        return 2
    local_path = Path(args.local_file)
    if not local_path.is_file():
        print(f"[hf] ERROR: local file not found: {local_path}", file=sys.stderr)
        return 3
    local_size = local_path.stat().st_size
    if local_size <= 0:
        print(f"[hf] ERROR: local file is empty: {local_path}", file=sys.stderr)
        return 3

    remote_path = validate_remote_path(args.remote_path or infer_remote_path(local_path))

    if args.skip_existing == "1":
        existing = remote_size(api, args.repo, remote_path, args.repo_type)
        if existing == local_size:
            print(
                f"[hf] already uploaded (size match): repo={args.repo} remote={remote_path} size={local_size}",
                flush=True,
            )
            return 0

    print(
        f"[hf] uploading: local={local_path} size={local_size} -> repo={args.repo} "
        f"remote={remote_path} ({args.repo_type}, private={private})",
        flush=True,
    )
    try:
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=args.repo,
            repo_type=args.repo_type,
            commit_message=f"Upload {remote_path} ({local_size} bytes)",
        )
    except Exception as exc:
        print(f"[hf] ERROR: upload failed for {local_path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4

    observed = remote_size(api, args.repo, remote_path, args.repo_type)
    if observed is not None and observed != local_size:
        print(
            f"[hf] ERROR: remote size mismatch after upload for {remote_path}: "
            f"remote={observed} local={local_size}",
            file=sys.stderr,
        )
        return 4
    if observed is None:
        print(f"[hf] WARN: uploaded {remote_path}, but remote size could not be re-read for verification", flush=True)
    else:
        print(f"[hf] uploaded and verified: repo={args.repo} remote={remote_path} size={observed}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())