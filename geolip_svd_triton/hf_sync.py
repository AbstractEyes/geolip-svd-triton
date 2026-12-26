"""
hf_sync.py — Atomic, fault-tolerant Hugging Face Hub results uploader & AI polling CLI.

Replaces Google Drive with a clean live feedback loop:
  1. Colab (A100-40G / A100-80G / G4) uploads JSON/Markdown receipts atomically to a
     Hugging Face dataset repo (default: `AbstractPhil/geolip-svd-triton-runs`) as each
     task or optimizer arm finishes — 1 atomic commit per task/arm to stay well within
     HF Hub rate limits.
  2. All uploads are fault-isolated: a missing token or transient HF 503 logs a warning
     and NEVER crashes a running GPU task.
  3. The AI (or local CLI) polls the same HF dataset repo directly (`python -m
     geolip_svd_triton.hf_sync poll`) using `$HF_TOKEN` to read live receipts & tables.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, List, Optional, Sequence
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_HF_RESULTS_REPO = "AbstractPhil/geolip-svd-triton-runs"


def resolve_hf_token(explicit_token: Optional[str] = None) -> Optional[str]:
    """Find an HF token from explicit arg, env vars, or Colab Secrets without ever printing it."""
    if explicit_token:
        return explicit_token.strip()
    for env_key in ("HF_TOKEN", "HF_WRITE_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(env_key)
        if val and val.strip():
            return val.strip()
    try:
        from google.colab import userdata  # type: ignore

        for secret_key in ("HF_TOKEN", "HF_WRITE_TOKEN"):
            try:
                val = userdata.get(secret_key)
                if val and val.strip():
                    return val.strip()
            except Exception:
                continue
    except Exception:
        pass
    return None


def make_session_id(tier: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    return f"{ts}_{tier}"


class HFResultsSync:
    """Fault-isolated, atomic per-task/per-arm uploader to a Hugging Face dataset repo."""

    def __init__(
        self,
        repo_id: Optional[str] = DEFAULT_HF_RESULTS_REPO,
        *,
        token: Optional[str] = None,
        tier: str = "unknown",
        session_id: Optional[str] = None,
        private: bool = True,
        enabled: bool = True,
        verbose: bool = True,
    ):
        self.repo_id = (repo_id or "").strip()
        self.tier = tier
        self.session_id = session_id or make_session_id(tier)
        self.private = private
        self.verbose = verbose
        self.token = resolve_hf_token(token) if (enabled and self.repo_id) else None
        self._api = None
        self._repo_ready = False
        self.active = False

        if not enabled or not self.repo_id:
            return
        if not self.token:
            if verbose:
                print(
                    f"[HF-SYNC] No HF_TOKEN found (env or Colab Secrets); results stay local only. "
                    f"Add Colab Secret `HF_TOKEN` to auto-upload to `{self.repo_id}`."
                )
            return
        try:
            from huggingface_hub import HfApi

            self._api = HfApi(token=self.token)
            self.active = True
            if verbose:
                print(f"[HF-SYNC] Enabled -> dataset `{self.repo_id}` (prefix: `{self.tier}/{self.session_id}`)")
        except ImportError:
            if verbose:
                print("[HF-SYNC] `huggingface_hub` not installed; results stay local only (`pip install huggingface_hub`).")

    def _ensure_repo(self) -> bool:
        if not self.active or self._api is None:
            return False
        if self._repo_ready:
            return True
        try:
            self._api.create_repo(
                repo_id=self.repo_id,
                repo_type="dataset",
                private=self.private,
                exist_ok=True,
            )
            self._repo_ready = True
            return True
        except Exception as exc:
            if self.verbose:
                print(f"[HF-SYNC WARN] Could not verify/create `{self.repo_id}` ({type(exc).__name__}: {exc})")
            return False

    def upload_files(
        self,
        file_map: Dict[str, str],
        commit_message: str,
        mirror_to_latest: bool = True,
    ) -> bool:
        """Atomically upload `{local_path: relative_subpath}` in 1 single HF commit.

        Each file is uploaded to `<tier>/<session_id>/<rel_path>` and optionally mirrored
        to `<tier>/latest/<rel_path>` in the same commit so pollers can fetch `latest` in 1 GET.
        Never raises into the caller.
        """
        if not self.active or self._api is None:
            return False
        if not self._ensure_repo():
            return False

        try:
            from huggingface_hub import CommitOperationAdd

            ops = []
            for local_path, rel_path in file_map.items():
                if not local_path or not os.path.isfile(local_path):
                    continue
                clean_rel = rel_path.lstrip("/")
                ops.append(
                    CommitOperationAdd(
                        path_in_repo=f"{self.tier}/{self.session_id}/{clean_rel}",
                        path_or_fileobj=local_path,
                    )
                )
                if mirror_to_latest:
                    ops.append(
                        CommitOperationAdd(
                            path_in_repo=f"{self.tier}/latest/{clean_rel}",
                            path_or_fileobj=local_path,
                        )
                    )
            if not ops:
                return False

            self._api.create_commit(
                repo_id=self.repo_id,
                repo_type="dataset",
                operations=ops,
                commit_message=commit_message[:200],
            )
            if self.verbose:
                print(f"[HF-SYNC] Uploaded {len(file_map)} file(s) -> {self.repo_id} ({commit_message})")
            return True
        except Exception as exc:
            if self.verbose:
                print(f"[HF-SYNC WARN] Upload skipped ({type(exc).__name__}: {exc}) — local files preserved.")
            return False


# ─────────────────────────────────────────────────────────────────────────────
# Zero-dependency Polling Helpers (usable directly from devbox or CLI)
# ─────────────────────────────────────────────────────────────────────────────

def _http_get_bytes(url: str, token: Optional[str] = None, timeout: int = 20) -> bytes:
    headers = {"User-Agent": "geolip-svd-triton/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def list_hf_tree(
    repo_id: str = DEFAULT_HF_RESULTS_REPO,
    path: str = "",
    *,
    token: Optional[str] = None,
    recursive: bool = False,
) -> List[Dict[str, Any]]:
    """List files/folders inside an HF dataset repo using the Hub REST API (no extra deps)."""
    tok = resolve_hf_token(token)
    clean = path.strip("/")
    suffix = f"/{urllib.parse.quote(clean, safe='/')}" if clean else ""
    q = "?recursive=true" if recursive else ""
    url = f"https://huggingface.co/api/datasets/{repo_id}/tree/main{suffix}{q}"
    raw = _http_get_bytes(url, token=tok)
    return json.loads(raw.decode("utf-8"))


def fetch_hf_text(
    repo_id: str = DEFAULT_HF_RESULTS_REPO,
    path_in_repo: str = "",
    *,
    token: Optional[str] = None,
) -> str:
    """Download a text/JSON/Markdown receipt directly from HF dataset main branch."""
    tok = resolve_hf_token(token)
    clean = urllib.parse.quote(path_in_repo.lstrip("/"), safe="/")
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{clean}"
    return _http_get_bytes(url, token=tok).decode("utf-8")


def poll_latest_results(
    repo_id: str = DEFAULT_HF_RESULTS_REPO,
    *,
    tier: Optional[str] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Poll `latest/queue_status.json` (and per-task tables) across GPU tiers in the HF dataset repo."""
    tok = resolve_hf_token(token)
    try:
        top = list_hf_tree(repo_id, path="", token=tok, recursive=False)
    except urllib.error.HTTPError as e:
        return {"repo_id": repo_id, "error": f"HTTP {e.code}: {e.reason}", "tiers": {}}

    tiers = [item["path"] for item in top if item.get("type") == "directory"]
    if tier:
        tiers = [t for t in tiers if t == tier]

    out: Dict[str, Any] = {"repo_id": repo_id, "tiers": {}}
    for t in sorted(tiers):
        t_info: Dict[str, Any] = {}
        try:
            q_raw = fetch_hf_text(repo_id, f"{t}/latest/queue_status.json", token=tok)
            t_info["queue_status"] = json.loads(q_raw)
        except Exception as e:
            t_info["queue_status_error"] = str(e)
        try:
            files = list_hf_tree(repo_id, path=f"{t}/latest", token=tok, recursive=True)
            t_info["latest_files"] = [f["path"] for f in files if f.get("type") == "file"]
        except Exception:
            t_info["latest_files"] = []
        out["tiers"][t] = t_info
    return out


def hydrate_completed_from_hf(
    repo_id: str,
    tier: str,
    results_dir: str,
    task_ids: Optional[Sequence[str]] = None,
    *,
    token: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, int]:
    """Download completed task and sweep-arm receipts for `tier` from HF into a fresh local `results_dir`.

    Makes Colab runtime preemptions completely painless: if a fresh VM lands on the same GPU tier,
    completed tasks AND already-finished arms inside a partially completed sweep are hydrated locally
    before execution so zero GPU time is wasted re-running completed work.
    """
    tok = resolve_hf_token(token)
    prefix = f"{tier}/latest/"
    stats = {"tasks_hydrated": 0, "arms_hydrated": 0}
    try:
        entries = list_hf_tree(repo_id, path=f"{tier}/latest", token=tok, recursive=True)
    except Exception:
        return stats

    wanted = set(task_ids) if task_ids is not None else None
    for item in entries:
        if item.get("type") != "file":
            continue
        p = str(item.get("path", ""))
        if not p.startswith(prefix):
            continue
        rel = p[len(prefix):]

        is_task = rel.startswith("tasks/") and rel.endswith(".json")
        is_arm = rel.startswith("sweeps/") and rel.endswith("/receipt.json")
        if not (is_task or is_arm):
            continue

        if wanted is not None:
            if is_task:
                tid = rel[len("tasks/"):-len(".json")]
                if tid not in wanted:
                    continue
            else:
                parts = rel.split("/")
                if len(parts) < 4 or parts[1] not in wanted:
                    continue

        dst = os.path.join(results_dir, rel)
        if os.path.exists(dst):
            continue
        try:
            raw = fetch_hf_text(repo_id, p, token=tok)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(raw)
            os.replace(tmp, dst)
            if is_task:
                stats["tasks_hydrated"] += 1
            else:
                stats["arms_hydrated"] += 1
        except Exception:
            continue

    if verbose and (stats["tasks_hydrated"] or stats["arms_hydrated"]):
        print(
            f"[HF-RESUME] Hydrated {stats['tasks_hydrated']} task receipt(s) and "
            f"{stats['arms_hydrated']} sweep arm receipt(s) from {repo_id} ({tier})."
        )
    return stats



def _cli() -> None:
    parser = argparse.ArgumentParser(description="Poll live Colab SVD receipts from Hugging Face Hub.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_poll = sub.add_parser("poll", help="Show latest queue status across GPU tiers")
    p_poll.add_argument("--repo", default=DEFAULT_HF_RESULTS_REPO)
    p_poll.add_argument("--tier", default=None)

    p_ls = sub.add_parser("ls", help="List files in HF dataset repo")
    p_ls.add_argument("--repo", default=DEFAULT_HF_RESULTS_REPO)
    p_ls.add_argument("--path", default="")
    p_ls.add_argument("--recursive", action="store_true")

    p_get = sub.add_parser("get", help="Fetch and print one file from HF dataset repo")
    p_get.add_argument("--repo", default=DEFAULT_HF_RESULTS_REPO)
    p_get.add_argument("--path", required=True)

    args = parser.parse_args()
    if args.cmd == "ls":
        items = list_hf_tree(args.repo, path=args.path, recursive=args.recursive)
        for it in items:
            print(f"{it.get('type', '?'):9s} {it.get('size', 0):10d}  {it.get('path')}")
    elif args.cmd == "get":
        print(fetch_hf_text(args.repo, args.path))
    elif args.cmd == "poll":
        res = poll_latest_results(args.repo, tier=args.tier)
        if "error" in res:
            print(f"Poll error on {args.repo}: {res['error']}")
            return
        if not res["tiers"]:
            print(f"No GPU tier results found yet in {args.repo}.")
            return
        for t, info in res["tiers"].items():
            print(f"\n=== TIER: {t} ({args.repo}) ===")
            qs = info.get("queue_status")
            if isinstance(qs, dict):
                print(qs.get("markdown_table", "(no table)"))
            else:
                print(f"No latest/queue_status.json ({info.get('queue_status_error', '')})")
            if info.get("latest_files"):
                print("Files:", ", ".join(info["latest_files"]))


if __name__ == "__main__":
    _cli()
