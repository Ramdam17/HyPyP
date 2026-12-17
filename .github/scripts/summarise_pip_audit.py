"""Turn a pip-audit JSON report into Markdown for the GitHub job summary.

The Security workflow audits ``uv.lock`` in three scopes and calls this
script once per scope to print one row of the summary table, then once with
``--details`` on the widest scope to print, for each affected package, its
locked version, its advisories and the first versions that fix them.

The script only reads the report; whether the job fails is decided by the
exit code of pip-audit itself. It uses the standard library only, so it runs
with the system Python of the runner.

Usage
-----
    python .github/scripts/summarise_pip_audit.py runtime audit/pip-audit-runtime.json
    python .github/scripts/summarise_pip_audit.py --details audit/pip-audit-all.json
"""

from __future__ import annotations

import argparse
import json
import pathlib


def load(path: pathlib.Path) -> list[dict]:
    """Return the ``dependencies`` list of a pip-audit JSON report.

    A missing or unreadable report returns an empty list; the caller prints
    that the report is missing, so a failed pip-audit run cannot pass for a
    clean one.
    """
    try:
        return json.loads(path.read_text())["dependencies"]
    except (OSError, ValueError, KeyError):
        return []


def row(scope: str, path: pathlib.Path) -> str:
    """One Markdown table row: scope, packages audited, advisories, packages affected."""
    deps = load(path)
    if not deps:
        return f"| {scope} | report missing | - | - |"
    affected = [d for d in deps if d.get("vulns")]
    n_adv = sum(len(d["vulns"]) for d in affected)
    return f"| {scope} | {len(deps)} | {n_adv} | {len(affected)} |"


def details(path: pathlib.Path) -> str:
    """A Markdown table of every affected package, most advisories first."""
    affected = [d for d in load(path) if d.get("vulns")]
    if not affected:
        return "\nNo known vulnerability in the widest scope.\n"
    lines = [
        "",
        "### Affected packages (widest scope)",
        "",
        "| Package | Locked version | Advisories | Fixed in |",
        "|---|---|---|---|",
    ]
    for d in sorted(affected, key=lambda d: (-len(d["vulns"]), d["name"])):
        fixes = sorted({f for v in d["vulns"] for f in v.get("fix_versions", [])})
        ids = ", ".join(v["id"] for v in d["vulns"][:5])
        if len(d["vulns"]) > 5:
            ids += f" and {len(d['vulns']) - 5} more"
        lines.append(
            f"| {d['name']} | {d['version']} | {ids} | {', '.join(fixes) or 'no fix listed'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--details", action="store_true", help="print the per-package table"
    )
    parser.add_argument(
        "args", nargs="+", help="SCOPE REPORT, or REPORT with --details"
    )
    ns = parser.parse_args()
    if ns.details:
        print(details(pathlib.Path(ns.args[0])))
    else:
        scope, report = ns.args
        print(row(scope, pathlib.Path(report)))


if __name__ == "__main__":
    main()
