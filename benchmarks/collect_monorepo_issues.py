"""Stage 1: Checkpointed Causal Issue-Anchored Benchmark Collector for Monorepos.

Collects strictly causal (issue.created_at < first_fix_commit_at) issue payloads paired
with commit ground truth (`parent_sha`, `commit_sha`, `touched_files`) for:
  - `microsoft/vscode` (GitHub Issues API — pure issues only, excluding PRs)
  - `openjdk/jdk`      (OpenJDK Bug System / JBS public REST API with changelog rollback)

Anti-leakage guarantees:
  1. Only issues with `created_at < commit_timestamp` are retained.
  2. For OpenJDK JBS, `expand=changelog` is inspected: if `description` or `summary`
     was edited after `commit_timestamp`, the pre-commit text (`fromString`) is restored.
  3. Any comments fetched are filtered strictly to `comment.created_at < commit_timestamp`.
  4. Pull-request objects on GitHub (`"pull_request" in item`) are excluded so PR diffs,
     review threads, and author solution summaries never leak into pre-change intent `a_t`.
  5. Progress is persisted incrementally to JSONL so API rate limits never lose work.

Usage:
    # Collect 200+ cases per repo (uses GITHUB_TOKEN or `gh auth token` if available,
    # and falls back to batched GitHub pagination when unauthenticated):
    python benchmarks/collect_monorepo_issues.py --target-per-repo 200 --output .benchmark_cache/monorepo_issues.jsonl
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time



REPO_SPECS = {
    "openjdk/jdk": {
        "url": "https://github.com/openjdk/jdk.git",
        "dir_name": "openjdk__jdk.git",
        "default_depth": 1200,
    },
    "microsoft/vscode": {
        "url": "https://github.com/microsoft/vscode.git",
        "dir_name": "microsoft__vscode.git",
        "default_depth": 2000,
    },
}

JDK_ISSUE_RE = re.compile(r"^\s*(\d{7})\s*:")
VSCODE_ISSUE_RE = re.compile(
    r"(?i)(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?|for|part of|related to|refs?)\s+"
    r"(?:microsoft/vscode)?#(\d{5,7})\b"
)
VSCODE_BARE_HASH_RE = re.compile(r"(?<!\()(?:\s|^)#(\d{6,7})\b")
VSCODE_PR_SUFFIX_RE = re.compile(r"\(#(\d{5,7})\)\s*$")


def parse_iso_timestamp(value: str | None) -> int | None:
    if not value:
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    # Handle Jira `+0000` offset format (no colon in TZ)
    if re.search(r"[+-]\d{4}$", s):
        s = s[:-2] + ":" + s[-2:]
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except ValueError:
        return None


def detect_github_token() -> str | None:
    for env_var in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    try:
        res = subprocess.run(
            ["gh", "auth", "token"], capture_output=True, text=True, timeout=5, check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except OSError:
        pass
    return None


def ensure_bare_clone(url: str, dest: Path, depth: int) -> Path:
    if (dest / "HEAD").exists():
        # Ensure we have at least `depth` commits if already cached
        cnt_raw = subprocess.run(
            ["git", "--git-dir", str(dest), "rev-list", "--first-parent", "--count", "HEAD"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        if cnt_raw.isdigit() and int(cnt_raw) >= min(depth, 400):
            return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    print(f"  Cloning {url} (bare metadata-only, depth={depth}) -> {dest}")
    subprocess.run(
        [
            "git", "clone", "--bare", "--filter=blob:none", "--single-branch",
            f"--depth={depth}", url, str(dest),
        ],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300,
    )
    return dest


def load_git_commits_with_bodies(git_dir: Path, max_commits: int) -> list[dict]:
    """Read strictly chronological first-parent commits (oldest -> newest) with parent SHA, timestamp, body & files."""
    fmt = "%x1e%H%x1f%P%x1f%ct%x1f%s%x1f%b%x1d"
    raw = subprocess.run(
        [
            "git", "--git-dir", str(git_dir), "log", "--first-parent", "--reverse", "--no-renames",
            f"-n{max_commits}", f"--pretty=format:{fmt}", "--name-status", "HEAD",
        ],
        capture_output=True, text=True, errors="replace", check=True, timeout=180,
    ).stdout
    commits: list[dict] = []
    for block in raw.split("\x1e"):
        if "\x1d" not in block:
            continue
        meta_part, files_part = block.split("\x1d", 1)
        fields = meta_part.split("\x1f")
        if len(fields) < 5:
            continue
        sha = fields[0].strip()
        parents = [p.strip() for p in fields[1].strip().split() if p.strip()]
        ts_str = fields[2].strip()
        if not ts_str.isdigit():
            continue
        ts = int(ts_str)
        subject = fields[3].strip()
        body = fields[4].strip()

        touched: set[str] = set()
        added: set[str] = set()
        for ln in files_part.splitlines():
            parts = ln.strip().split("\t")
            if len(parts) < 2:
                continue
            status, path = parts[0], parts[-1].strip()
            if not path:
                continue
            touched.add(path)
            if status.startswith("A"):
                added.add(path)

        commits.append({
            "position": len(commits),
            "sha": sha,
            "parent_sha": parents[0] if parents else None,
            "timestamp": ts,
            "subject": subject,
            "body": body,
            "files": sorted(touched),
            "added_files": sorted(added),
        })
    return commits


def _truncate_clean(text: str | None, max_chars: int = 4000) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "\n...[truncated]"
    return cleaned


def compose_causal_text(title: str, body: str, labels: list[str], components: list[str],
                        pre_fix_comments: list[str], max_total_chars: int = 5000) -> str:
    parts = [title.strip()]
    meta = []
    if components:
        meta.append("Components: " + ", ".join(components))
    if labels:
        meta.append("Labels: " + ", ".join(labels))
    if meta:
        parts.append(" | ".join(meta))
    if body.strip():
        parts.append(_truncate_clean(body, 3200))
    for idx, ctext in enumerate(pre_fix_comments[:4], 1):
        if ctext.strip():
            parts.append(f"Comment {idx}: " + _truncate_clean(ctext, 600))
    combined = "\n\n".join(p for p in parts if p)
    return combined[:max_total_chars]


def _rollback_jbs_field(current_val: str, field_name: str, histories: list[dict], commit_ts: int) -> tuple[str, bool]:
    """If JBS changelog shows `field_name` was edited at or after `commit_ts`, restore pre-commit value."""
    post_edits: list[tuple[int, str]] = []
    for hist in histories:
        hts = parse_iso_timestamp(hist.get("created"))
        if hts is None or hts < commit_ts:
            continue
        for item in hist.get("items", []):
            if item.get("field") == field_name:
                post_edits.append((hts, item.get("fromString") or ""))
    if not post_edits:
        return current_val, False
    # Earliest post-commit edit's `fromString` is the exact text right before `commit_ts`!
    post_edits.sort(key=lambda x: x[0])
    return post_edits[0][1], True


def collect_jdk_issues(git_dir: Path, target_count: int, existing_keys: set[str],
                       out_fp, depth: int, pause_s: float = 0.08) -> int:
    print(f"\n=== Collecting OpenJDK JBS causal issues (target={target_count}) ===")
    commits = load_git_commits_with_bodies(git_dir, max_commits=depth)
    # Build candidate list from newest commits first (or matching our eval window), deduplicating by issue_id
    # Keep FIRST (earliest) fix commit per issue so `commit_timestamp` is truly the first fix commit!
    earliest_by_issue: dict[str, dict] = {}
    for c in commits:
        if not c["parent_sha"] or not (1 <= len(c["files"]) <= 20):
            continue
        m = JDK_ISSUE_RE.match(c["subject"])
        if not m:
            continue
        issue_id = f"JDK-{m.group(1)}"
        if issue_id not in earliest_by_issue:
            earliest_by_issue[issue_id] = c

    # Order from most recent commits backwards so we align with the latest HEAD window
    candidates = sorted(earliest_by_issue.items(), key=lambda kv: -kv[1]["position"])
    already = sum(1 for k in existing_keys if k.startswith("openjdk/jdk::"))
    print(f"  Eligible unique JDK commits with 1..20 files: {len(candidates)} (already cached: {already})")

    collected = already
    attempted = 0
    skipped_causal = 0
    skipped_http = 0

    import httpx  # imported lazily: this module is pulled in by a unit test that must run without it

    with httpx.Client(
        timeout=20.0,
        headers={"User-Agent": "git-advisor-monorepo-bench/0.1", "Accept": "application/json"},
    ) as client:
        for issue_id, commit in candidates:
            if collected >= target_count:
                break
            key = f"openjdk/jdk::{commit['sha']}"
            if key in existing_keys:
                continue
            attempted += 1
            url = (
                f"https://bugs.openjdk.org/rest/api/2/issue/{issue_id}"
                "?fields=summary,description,created,updated,components,labels,comment&expand=changelog"
            )
            try:
                resp = client.get(url)
            except httpx.HTTPError:
                skipped_http += 1
                continue
            if resp.status_code != 200:
                skipped_http += 1
                continue

            data = resp.json()
            fields = data.get("fields") or {}
            created_ts = parse_iso_timestamp(fields.get("created"))
            if created_ts is None or created_ts >= commit["timestamp"]:
                skipped_causal += 1
                continue

            histories = (data.get("changelog") or {}).get("histories") or []
            raw_title = fields.get("summary") or ""
            raw_desc = fields.get("description") or ""
            title, title_rolled_back = _rollback_jbs_field(raw_title, "summary", histories, commit["timestamp"])
            body, desc_rolled_back = _rollback_jbs_field(raw_desc, "description", histories, commit["timestamp"])

            components = [
                c_obj.get("name", "") for c_obj in (fields.get("components") or []) if c_obj.get("name")
            ]
            labels = [str(lb) for lb in (fields.get("labels") or []) if lb]

            pre_comments: list[str] = []
            for cm in (fields.get("comment") or {}).get("comments") or []:
                cts = parse_iso_timestamp(cm.get("created"))
                if cts is not None and cts < commit["timestamp"]:
                    cbody = (cm.get("body") or "").strip()
                    # Skip automated RoboDuke / GitHub commit bot notifications if any pre-dated merge
                    if cbody and "A pull request was submitted" not in cbody and "Changeset:" not in cbody:
                        pre_comments.append(cbody)

            causal_text = compose_causal_text(title, body, labels, components, pre_comments)
            record = {
                "key": key,
                "repo": "openjdk/jdk",
                "tracker": "jbs",
                "issue_id": issue_id,
                "commit_position": commit["position"],
                "commit_sha": commit["sha"],
                "parent_sha": commit["parent_sha"],
                "commit_timestamp": commit["timestamp"],
                "commit_subject": commit["subject"],
                "issue_created_at": created_ts,
                "issue_title": title,
                "issue_body": _truncate_clean(body, 3200),
                "issue_labels": labels,
                "issue_components": components,
                "pre_fix_comments_count": len(pre_comments),
                "pre_fix_comments": [_truncate_clean(x, 600) for x in pre_comments[:4]],
                "causal_text": causal_text,
                "touched_files": commit["files"],
                "touched_file_count": len(commit["files"]),
                "causal_checks": {
                    "created_before_commit": True,
                    "lead_time_seconds": commit["timestamp"] - created_ts,
                    "title_rolled_back": title_rolled_back,
                    "description_rolled_back": desc_rolled_back,
                },
            }
            out_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_fp.flush()
            existing_keys.add(key)
            collected += 1
            if collected % 25 == 0 or collected == target_count:
                print(f"  openjdk/jdk: {collected}/{target_count} collected (attempted={attempted}, http_skip={skipped_http}, causal_skip={skipped_causal})")
            if pause_s > 0:
                time.sleep(pause_s)

    print(f"  Finished openjdk/jdk: {collected} total records (attempted={attempted}, causal_skip={skipped_causal}, http_skip={skipped_http})")
    return collected


def _extract_vscode_issue_nums(subject: str, body: str) -> list[int]:
    """Extract referenced GitHub issue numbers from commit subject/body, excluding trailing PR `(#NNNN)`."""
    pr_match = VSCODE_PR_SUFFIX_RE.search(subject)
    pr_num = int(pr_match.group(1)) if pr_match else None

    found: list[int] = []
    for text in (subject, body):
        for m in VSCODE_ISSUE_RE.finditer(text):
            n = int(m.group(1))
            if n != pr_num and n not in found:
                found.append(n)
    # Fallback: bare `#241234` in subject (not wrapped in parens)
    if not found:
        for m in VSCODE_BARE_HASH_RE.finditer(subject):
            n = int(m.group(1))
            if n != pr_num and n not in found:
                found.append(n)
    return found


def collect_vscode_issues(git_dir: Path, target_count: int, existing_keys: set[str],
                          out_fp, depth: int, max_unauth_pages: int = 35) -> int:
    print(f"\n=== Collecting microsoft/vscode causal issues (target={target_count}) ===")
    commits = load_git_commits_with_bodies(git_dir, max_commits=depth)

    # Map earliest fix commit per referenced issue number
    earliest_by_issue: dict[int, dict] = {}
    for c in commits:
        if not c["parent_sha"] or not (1 <= len(c["files"]) <= 20):
            continue
        nums = _extract_vscode_issue_nums(c["subject"], c["body"])
        for num in nums:
            if num not in earliest_by_issue:
                earliest_by_issue[num] = c

    already = sum(1 for k in existing_keys if k.startswith("microsoft/vscode::"))
    print(f"  Eligible unique vscode issue-linked commits (1..20 files): {len(earliest_by_issue)} (already cached: {already})")

    token = detect_github_token()
    headers = {
        "User-Agent": "git-advisor-monorepo-bench/0.1",
        "Accept": "application/vnd.github+json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
        print("  GitHub auth: authenticated token detected (5,000 req/hr)")
    else:
        print("  GitHub auth: unauthenticated (using batched 100-issues/page harvesting to stay well inside 60 req/hr)")

    collected = already
    skipped_pr = 0
    skipped_causal = 0
    fetched_issues: dict[int, dict] = {}

    import httpx  # lazy for the same reason

    with httpx.Client(timeout=20.0, headers=headers) as client:
        if not token:
            # 1) Batched pagination: 100 issues/PRs per API call using GitHub `Link: next` cursor
            wanted_nums = {
                num for num, c in earliest_by_issue.items()
                if f"microsoft/vscode::{c['sha']}" not in existing_keys
            }
            next_url: str | None = (
                "https://api.github.com/repos/microsoft/vscode/issues"
                "?state=closed&sort=updated&direction=desc&per_page=100"
            )
            rem = 60
            empty_streak = 0
            for page in range(1, max_unauth_pages + 1):
                if not next_url or len(fetched_issues) >= max(0, target_count - collected) + 40:
                    break
                resp = client.get(next_url)
                rem = int(resp.headers.get("x-ratelimit-remaining", "0"))
                if resp.status_code != 200:
                    print(f"  GitHub API returned {resp.status_code} at page {page} (remaining={rem})")
                    break
                items = resp.json()
                if not items:
                    break
                matched_this_page = 0
                for item in items:
                    if "pull_request" in item:
                        continue
                    num = int(item["number"])
                    if num in wanted_nums and num not in fetched_issues:
                        fetched_issues[num] = item
                        matched_this_page += 1
                if page % 5 == 0 or matched_this_page > 0:
                    print(f"  Page {page:2d}: +{matched_this_page:2d} matched pure issues (total matched={len(fetched_issues)}, rate_remaining={rem})")
                empty_streak = 0 if matched_this_page > 0 else empty_streak + 1
                next_url = resp.links.get("next", {}).get("url")
                if empty_streak >= 3 or rem <= 5:
                    break

            # 2) Direct per-issue fallback for newest unmatched commits while rate-limit headroom remains
            if len(fetched_issues) < max(0, target_count - collected) and rem > 5:
                ordered_rem = sorted(
                    ((num, earliest_by_issue[num]) for num in wanted_nums if num not in fetched_issues),
                    key=lambda kv: -kv[1]["position"],
                )
                for num, _c in ordered_rem:
                    if len(fetched_issues) >= max(0, target_count - collected) or rem <= 5:
                        break
                    resp = client.get(f"https://api.github.com/repos/microsoft/vscode/issues/{num}")
                    rem = int(resp.headers.get("x-ratelimit-remaining", "0"))
                    if resp.status_code != 200:
                        continue
                    item = resp.json()
                    if "pull_request" in item:
                        skipped_pr += 1
                        continue
                    fetched_issues[num] = item
                print(f"  Direct fallback complete: total matched={len(fetched_issues)}, rate_remaining={rem}")
        else:
            # Direct fetch in reverse chronological order (newest commits first)
            ordered = sorted(earliest_by_issue.items(), key=lambda kv: -kv[1]["position"])
            for num, c in ordered:
                if len(fetched_issues) >= max(0, target_count - collected) + 30:
                    break
                if f"microsoft/vscode::{c['sha']}" in existing_keys:
                    continue
                resp = client.get(f"https://api.github.com/repos/microsoft/vscode/issues/{num}")
                if resp.status_code != 200:
                    continue
                item = resp.json()
                if "pull_request" in item:
                    skipped_pr += 1
                    continue
                fetched_issues[num] = item

        # Write strictly causal records, newest commits first
        matched_pairs = sorted(
            ((num, earliest_by_issue[num], fetched_issues[num]) for num in fetched_issues),
            key=lambda x: -x[1]["position"],
        )
        for num, commit, item in matched_pairs:
            if collected >= target_count:
                break
            key = f"microsoft/vscode::{commit['sha']}"
            if key in existing_keys:
                continue
            created_ts = parse_iso_timestamp(item.get("created_at"))
            if created_ts is None or created_ts >= commit["timestamp"]:
                skipped_causal += 1
                continue

            title = (item.get("title") or "").strip()
            body = (item.get("body") or "").strip()
            labels = [lb.get("name", "") for lb in (item.get("labels") or []) if lb.get("name")]

            pre_comments: list[str] = []
            # Fetch comments only when authenticated so unauthenticated mode stays under 60 req/hr
            if token and item.get("comments", 0) > 0:
                c_resp = client.get(f"https://api.github.com/repos/microsoft/vscode/issues/{num}/comments?per_page=20")
                if c_resp.status_code == 200:
                    for cm in c_resp.json():
                        cts = parse_iso_timestamp(cm.get("created_at"))
                        if cts is not None and cts < commit["timestamp"]:
                            cbody = (cm.get("body") or "").strip()
                            if cbody:
                                pre_comments.append(cbody)

            causal_text = compose_causal_text(title, body, labels, [], pre_comments)
            record = {
                "key": key,
                "repo": "microsoft/vscode",
                "tracker": "github",
                "issue_id": f"#{num}",
                "commit_position": commit["position"],
                "commit_sha": commit["sha"],
                "parent_sha": commit["parent_sha"],
                "commit_timestamp": commit["timestamp"],
                "commit_subject": commit["subject"],
                "issue_created_at": created_ts,
                "issue_title": title,
                "issue_body": _truncate_clean(body, 3200),
                "issue_labels": labels,
                "issue_components": [],
                "pre_fix_comments_count": len(pre_comments),
                "pre_fix_comments": [_truncate_clean(x, 600) for x in pre_comments[:4]],
                "causal_text": causal_text,
                "touched_files": commit["files"],
                "touched_file_count": len(commit["files"]),
                "causal_checks": {
                    "created_before_commit": True,
                    "lead_time_seconds": commit["timestamp"] - created_ts,
                    "excluded_pull_requests": True,
                    "comments_filtered_strictly_pre_commit": bool(token),
                },
            }
            out_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_fp.flush()
            existing_keys.add(key)
            collected += 1

    print(f"  Finished microsoft/vscode: {collected} total records (pr_skip={skipped_pr}, causal_skip={skipped_causal})")
    return collected


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect strictly causal monorepo issue-anchored benchmark cases.")
    parser.add_argument("--repos", type=str, default="openjdk/jdk,microsoft/vscode", help="Comma-separated repos.")
    parser.add_argument("--target-per-repo", type=int, default=200, help="Target causal issues per repo (default: 200).")
    parser.add_argument("--workdir", type=Path, default=Path(".benchmark_cache/monorepo_clones"), help="Bare clone cache dir.")
    parser.add_argument("--output", type=Path, default=Path(".benchmark_cache/monorepo_issues.jsonl"), help="Output JSONL file.")
    parser.add_argument("--max-unauth-pages", type=int, default=35, help="Max GitHub pagination pages when unauthenticated.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    wanted = [r.strip() for r in args.repos.split(",") if r.strip()]
    for r in wanted:
        if r not in REPO_SPECS:
            raise SystemExit(f"Unsupported repo: {r}. Supported: {', '.join(REPO_SPECS)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing_keys: set[str] = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("key"):
                    existing_keys.add(rec["key"])
            except json.JSONDecodeError:
                continue
    print(f"Loaded {len(existing_keys)} previously checkpointed records from {args.output}")

    with args.output.open("a", encoding="utf-8") as out_fp:
        for repo in wanted:
            spec = REPO_SPECS[repo]
            git_dir = ensure_bare_clone(spec["url"], args.workdir / spec["dir_name"], depth=spec["default_depth"])
            if repo == "openjdk/jdk":
                collect_jdk_issues(git_dir, args.target_per_repo, existing_keys, out_fp, depth=spec["default_depth"])
            elif repo == "microsoft/vscode":
                collect_vscode_issues(
                    git_dir, args.target_per_repo, existing_keys, out_fp,
                    depth=spec["default_depth"], max_unauth_pages=args.max_unauth_pages,
                )

    print(f"\nDone. Total checkpointed causal records in {args.output}: {len(existing_keys)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
