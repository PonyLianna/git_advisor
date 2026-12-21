"""Parallel unittest runner (class-fixture aware chunks) to keep the fast gate under ~15s."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def discover_chunks(start: str = "tests", chunk_size: int = 4) -> list[list[str]]:
    loader = unittest.TestLoader()
    suite = loader.discover(start)

    def walk(item):
        if isinstance(item, unittest.TestSuite):
            for child in item:
                yield from walk(child)
        elif isinstance(item, unittest.TestCase):
            yield item

    classes: dict[tuple[str, str], list[str]] = defaultdict(list)
    for test in walk(suite):
        module = type(test).__module__
        test_id = test.id()
        if not module.startswith("tests.") and module != "tests":
            test_id = f"tests.{test_id}"
        key = (module, type(test).__qualname__)
        classes[key].append(test_id)
    chunks: list[list[str]] = []
    for key in sorted(classes):
        ids = classes[key]
        size = chunk_size if len(ids) >= 5 else len(ids)
        for start_index in range(0, len(ids), size):
            chunks.append(ids[start_index:start_index + size])
    return chunks


def run_worker(ids: list[str], output: Path) -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames(ids)
    result = unittest.TestResult()
    started = time.perf_counter()
    suite.run(result)
    payload = {
        "elapsed": time.perf_counter() - started,
        "tests": result.testsRun,
        "failures": [[test.id(), text] for test, text in result.failures],
        "errors": [[test.id(), text] for test, text in result.errors],
        "skipped": [[test.id(), reason] for test, reason in result.skipped],
    }
    output.write_text(json.dumps(payload), encoding="utf-8")
    return 0 if result.wasSuccessful() else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--start", default="tests")
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    args = parser.parse_args(argv)
    if args.worker:
        ids = json.loads(sys.stdin.read())
        return run_worker(ids, args.output)

    started = time.perf_counter()
    chunks = discover_chunks(args.start, args.chunk_size)
    temp_dir = Path(os.environ.get("TMPDIR", ".")) / f"git-advisor-test-fast-{os.getpid()}"
    temp_dir.mkdir(parents=True, exist_ok=True)
    try:
        processes = []
        for index, ids in enumerate(chunks):
            output = temp_dir / f"result-{index}.json"
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--worker", "--output", str(output)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace",
            )
            proc.stdin.write(json.dumps(ids))
            proc.stdin.close()
            processes.append((proc, output, ids))
        # Bound concurrency by waiting in waves of `workers` tasks.
        pending = list(processes)
        active = []
        total = failures = errors = skipped = 0
        while pending or active:
            while pending and len(active) < args.workers:
                active.append(pending.pop(0))
            still = []
            for proc, output, ids in active:
                code = proc.poll()
                if code is None:
                    still.append((proc, output, ids))
                    continue
                stderr = proc.stderr.read() if proc.stderr else ""
                if output.is_file():
                    payload = json.loads(output.read_text(encoding="utf-8"))
                    total += payload["tests"]
                    if os.environ.get("GIT_ADVISOR_TEST_TIMES"):
                        print(f"  {payload.get('elapsed', 0):6.2f}s {len(ids)} tests {ids[0]}")
                    skipped += len(payload["skipped"])
                    for test_id, trace in payload["failures"]:
                        failures += 1
                        print(f"FAIL {test_id}\n{trace}", file=sys.stderr)
                    for test_id, trace in payload["errors"]:
                        errors += 1
                        print(f"ERROR {test_id}\n{trace}", file=sys.stderr)
                if code != 0 and not output.is_file():
                    errors += 1
                    print(f"WORKER ERROR {ids}\n{stderr}", file=sys.stderr)
            active = still
            if active:
                time.sleep(0.05)
    finally:
        for proc, output, _ in processes:
            if proc.poll() is None:
                proc.kill()
            output.unlink(missing_ok=True)
        try:
            temp_dir.rmdir()
        except OSError:
            pass
    elapsed = time.perf_counter() - started
    status = "OK" if failures == 0 and errors == 0 else "FAILED"
    print(f"\nRan {total} tests in {elapsed:.2f}s (parallel, {args.workers} workers): "
          f"{status} (failures={failures}, errors={errors}, skipped={skipped})")
    return 0 if failures == 0 and errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
