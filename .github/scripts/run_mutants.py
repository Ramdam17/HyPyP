"""Run the fixed list of mutants of .github/mutants/mutants.toml.

A mutant is a deliberately broken version of the code: one piece of text of
one file replaced by another. For each mutant of the list that this job owns,
the script writes the replacement into the checkout, runs the checks of the
mutant with pytest in a fresh process, restores the file, and records a
verdict:

killed
    every check that counts failed;
survived
    at least one check that counts passed;
not checkable
    the job cannot execute the mutant's backend, the tests of every check are
    absent from the checkout (not merged yet), or every selected test was
    skipped;
stale
    the text to replace no longer occurs exactly once: the code changed and
    the list must be updated;
error
    pytest could not run (collection error, interruption).

A check counts when every node id or path it requires (by default the ones it
runs) exists in the checkout. The job fails when a mutant expected to be
killed survives, when a known survivor (``expect = "survives"``) is killed,
or on any stale or error verdict. A mutant that is not checkable never fails
the job; the summary lists it with its reason.

Each pytest process gets its own bytecode prefix and numba cache folder, so no
compiled file of the original code or of another mutant can be reused.

Usage
-----
    python .github/scripts/run_mutants.py --backends numpy,numba,torch
    python .github/scripts/run_mutants.py --backends metal,mps --report mutants.json
    python .github/scripts/run_mutants.py --only t1-m01-plv-n1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_LIST = ROOT / ".github" / "mutants" / "mutants.toml"

# Availability flags of hypyp.sync.base for each backend name of the list.
FLAGS = {
    "numba": "NUMBA_AVAILABLE",
    "torch": "TORCH_AVAILABLE",
    "mps": "MPS_AVAILABLE",
    "metal": "METAL_AVAILABLE",
    "cupy": "CUPY_AVAILABLE",
}
BACKENDS = ("numpy", *FLAGS)


def available_backends() -> set[str]:
    """Backends the current interpreter can execute, probed by hypyp itself."""
    from hypyp.sync import base

    found = {"numpy"}
    for name, flag in FLAGS.items():
        if getattr(base, flag, False):
            found.add(name)
    # The CuPy kernels also need a CUDA device.
    if "cupy" in found and not getattr(base, "CUDA_AVAILABLE", False):
        found.discard("cupy")
    return found


def collect_node_ids() -> set[str]:
    """Node ids of the test suite of the unmodified checkout."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode not in (0, 5):
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(
            f"collection of the unmodified suite failed ({result.returncode})"
        )
    return {line.strip() for line in result.stdout.splitlines() if "::" in line}


def present(requirement: str, node_ids: set[str]) -> bool:
    """True when a path or a node id (or a prefix of parametrized ids) exists."""
    if "::" not in requirement:
        return (ROOT / requirement).exists()
    return any(
        node == requirement
        or node.startswith(requirement + "[")
        or node.startswith(requirement + "::")
        for node in node_ids
    )


def junit_counts(path: pathlib.Path) -> dict[str, int]:
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    if not path.exists():
        return counts
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    for suite in suites:
        for key in counts:
            counts[key] += int(suite.get(key, 0))
    return counts


def run_check(run: list[str], work: pathlib.Path, label: str) -> dict:
    """Run pytest on the check's targets in a fresh process; return its outcome."""
    junit = work / f"{label}.xml"
    env = dict(os.environ)
    env["PYTHONPYCACHEPREFIX"] = str(work / f"{label}-pyc")
    env["NUMBA_CACHE_DIR"] = str(work / f"{label}-numba")
    command = [
        sys.executable,
        "-m",
        "pytest",
        *run,
        "-x",
        "-rfEs",
        "-p",
        "no:cacheprovider",
        f"--junitxml={junit}",
    ]
    print(f"::group::{label}: {' '.join(command[1:])}", flush=True)
    started = time.monotonic()
    code = subprocess.run(command, cwd=ROOT, env=env).returncode
    seconds = time.monotonic() - started
    print("::endgroup::", flush=True)
    counts = junit_counts(junit)
    executed = counts["tests"] - counts["skipped"]
    if code in (2, 3, 4, 5):
        outcome = "error"
    elif counts["failures"] + counts["errors"] > 0:
        outcome = "killed"
    elif code == 0 and executed > 0:
        outcome = "survived"
    elif code == 0:
        outcome = "all skipped"
    else:
        outcome = "error"
    return {
        "run": run,
        "exit_code": code,
        "seconds": round(seconds, 1),
        "outcome": outcome,
        **counts,
    }


def judge(mutant: dict, checks: list[dict]) -> str:
    outcomes = [c["outcome"] for c in checks]
    if "error" in outcomes:
        return "error"
    if "survived" in outcomes:
        return "survived"
    if "killed" in outcomes:
        return "killed"
    return "not checkable"


def run_mutant(
    mutant: dict,
    owned: set[str],
    available: set[str],
    node_ids: set[str],
    work: pathlib.Path,
) -> dict:
    record = {
        "id": mutant["id"],
        "backend": mutant["backend"],
        "expect": mutant.get("expect", "killed"),
        "checks": [],
    }
    path = ROOT / mutant["file"]
    original = path.read_bytes()
    text = original.decode("utf-8")
    count = text.count(mutant["old"])
    if count != 1:
        record.update(
            verdict="stale", reason=f"old text found {count} times in {mutant['file']}"
        )
        return record
    if mutant["backend"] not in available:
        record.update(
            verdict="not checkable", reason=f"backend {mutant['backend']} not available"
        )
        return record
    counting = [
        check
        for check in mutant["check"]
        if all(present(r, node_ids) for r in check.get("requires", check["run"]))
    ]
    if not counting:
        record.update(
            verdict="not checkable",
            reason="tests of every check absent from this checkout",
        )
        return record
    digest = hashlib.sha256(original).hexdigest()
    try:
        path.write_text(text.replace(mutant["old"], mutant["new"]), encoding="utf-8")
        for number, check in enumerate(counting):
            record["checks"].append(
                run_check(check["run"], work, f"{mutant['id']}-{number}")
            )
    finally:
        path.write_bytes(original)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{mutant['file']} was not restored after {mutant['id']}")
    verdict = judge(mutant, record["checks"])
    record["verdict"] = verdict
    if verdict == "not checkable":
        record["reason"] = "every selected test was skipped"
    return record


def failure_of(record: dict) -> str | None:
    """Why this record fails the job, or None."""
    verdict, expect = record["verdict"], record["expect"]
    if verdict in ("stale", "error"):
        return verdict
    if expect == "killed" and verdict == "survived":
        return "survived although a test must kill it"
    if expect == "survives" and verdict == "killed":
        return "known survivor now killed: update the list"
    return None


def report(
    records: list[dict], owned: list[str], available: set[str], seconds: float
) -> list[str]:
    lines = [
        "## Mutation tests",
        "",
        f"- Backends owned by this job: {', '.join(owned)}; "
        f"available here: {', '.join(sorted(available))}",
        f"- {len(records)} mutants in {seconds / 60:.1f} min",
        "",
        "| Mutant | Backend | Expected | Verdict | Seconds | Note |",
        "|---|---|---|---|---|---|",
    ]
    for r in records:
        note = failure_of(r) or r.get("reason", "")
        secs = sum(c["seconds"] for c in r["checks"])
        lines.append(
            f"| {r['id']} | {r['backend']} | {r['expect']} | {r['verdict']} "
            f"| {secs:.0f} | {note} |"
        )
    tally: dict[str, int] = {}
    for r in records:
        tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
    lines += [
        "",
        "Verdicts: " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())),
    ]
    failures = [r for r in records if failure_of(r)]
    lines += [
        f"**{len(failures)} mutant(s) fail the job.**"
        if failures
        else "No mutant fails the job."
    ]
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", default=str(DEFAULT_LIST), help="mutant list (TOML)")
    parser.add_argument(
        "--backends",
        default="numpy,numba,torch",
        help=f"comma-separated backends this job owns: {', '.join(BACKENDS)}",
    )
    parser.add_argument(
        "--only", action="append", default=[], help="run only this mutant id"
    )
    parser.add_argument("--report", help="write the verdicts as JSON to this path")
    args = parser.parse_args(argv)

    owned = [b.strip() for b in args.backends.split(",") if b.strip()]
    unknown = [b for b in owned if b not in BACKENDS]
    if unknown:
        parser.error(f"unknown backends {unknown}")
    mutants = tomllib.loads(pathlib.Path(args.list).read_text(encoding="utf-8"))[
        "mutant"
    ]
    selected = [m for m in mutants if m["backend"] in owned]
    if args.only:
        selected = [m for m in selected if m["id"] in args.only]
        missing = set(args.only) - {m["id"] for m in selected}
        if missing:
            parser.error(f"not in the list for these backends: {sorted(missing)}")

    available = available_backends()
    node_ids = collect_node_ids()
    print(
        f"{len(selected)} mutants for backends {owned}; available: {sorted(available)}; "
        f"{len(node_ids)} tests collected",
        flush=True,
    )

    started = time.monotonic()
    records = []
    with tempfile.TemporaryDirectory(prefix="mutants-") as tmp:
        for mutant in selected:
            print(f"--- {mutant['id']} ({mutant['backend']})", flush=True)
            record = run_mutant(
                mutant, set(owned), available, node_ids, pathlib.Path(tmp)
            )
            print(
                f"--- {mutant['id']}: {record['verdict']} {record.get('reason', '')}",
                flush=True,
            )
            records.append(record)
    seconds = time.monotonic() - started

    lines = report(records, owned, available, seconds)
    text = "\n".join(lines)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    if args.report:
        pathlib.Path(args.report).write_text(json.dumps(records, indent=2))
    for r in records:
        reason = failure_of(r)
        if reason:
            print(f"::error::mutant {r['id']}: {reason}")
    return 1 if any(failure_of(r) for r in records) else 0


if __name__ == "__main__":
    sys.exit(main())
