"""Non-destructive orchestration of the preserved scientific implementations."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

PRIMARY = "categories/armor_kit_counts/matched_context"
THREAD_VARIABLES = (
    "RAYON_NUM_THREADS", "POLARS_MAX_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"
)


def repository_root() -> Path:
    """Locate a research checkout, not a presumed absolute author-local path."""
    hint = os.environ.get("CS2_RESEARCH_ROOT")
    candidates = ([Path(hint)] if hint else []) + [
        Path(__file__).resolve().parents[2], Path.cwd(), *Path.cwd().parents
    ]
    for path in candidates:
        if ((path / "full_study/data/effective_manifest.json").is_file()
                and (path / "economic_gate/evidence/weapons_before_demo.vdata").is_file()):
            return path.resolve()
    raise RuntimeError("Run from a clone or set CS2_RESEARCH_ROOT to the checkout.")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> None:
    reference = json.loads((root / "data/reference_sha256.json").read_text())
    failures = []
    for name, expected in reference.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != expected:
            failures.append(name)
    if failures:
        raise RuntimeError("Reference integrity failed: " + ", ".join(failures))
    print(json.dumps({"status": "PASS", "reference_files_checked": len(reference)}), flush=True)


def results(root: Path) -> dict:
    artifacts = root / "full_study/artifacts"
    summaries = json.loads((artifacts / "scenario_summaries.json").read_text())
    validation = json.loads((artifacts / "all_query_independent_validation.json").read_text())
    cohort = json.loads((artifacts / "cohort_final_audit.json").read_text())
    return {
        "series": cohort["series"], "maps": cohort["map_counts"],
        "eligible_states": cohort["states"],
        "primary": next(row for row in summaries if row["scenario"] == PRIMARY),
        "independent_queries_checked": validation["queries_checked"],
        "independent_mismatches": len(validation["mismatches"]),
        "interpretation": (
            "Series-balanced donor-weighted FFP among baseline-accepted "
            "configuration queries in the closed-resource model."
        ),
    }


def environment(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(CS2_STUDY_ROOT=str(root / "full_study"), PYTHONHASHSEED="0")
    env.update({key: "4" for key in THREAD_VARIABLES})
    return env


def run(root: Path, script: Path, *args, env=None) -> None:
    subprocess.run(
        [sys.executable, str(script), *map(str, args)], cwd=root,
        env=environment(root) if env is None else env, check=True,
    )


def download_plan(root: Path) -> list[dict]:
    data = root / "full_study/data"
    rows = json.loads((data / "effective_manifest.json").read_text())["demos"]
    rows += [row for row in json.loads((data / "supplement_download_manifest.json").read_text())["demos"]
             if row["id"].startswith("ver")]
    if len(rows) != 32:
        raise RuntimeError("Unexpected download manifest; expected 30 maps plus two fixtures.")
    return rows


def prepare_acquisition(root: Path, dest: Path) -> dict[str, str]:
    """Keep download receipts outside the immutable reference artifacts."""
    study = root / "full_study"
    if dest.exists():
        raise RuntimeError("Choose a new acquisition output directory.")
    (dest / "data").mkdir(parents=True)
    (dest / "artifacts").mkdir()
    (dest / "scripts").mkdir()
    (study / "data/raw").mkdir(exist_ok=True)
    (dest / "data/raw").symlink_to(study / "data/raw", target_is_directory=True)
    (dest / "data/metadata").symlink_to(study / "data/metadata", target_is_directory=True)
    for name in ("effective_manifest.json", "supplement_download_manifest.json"):
        shutil.copy2(study / "data" / name, dest / "data" / name)
    shutil.copy2(study / "artifacts/supplement_registration.json", dest / "artifacts")
    for name in ("study_io.py", "fetch_sample.py", "acquire_external.py"):
        shutil.copy2(study / "scripts" / name, dest / "scripts" / name)
    env = environment(root)
    env["CS2_STUDY_ROOT"] = str(dest)
    return env


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="cs2-armament", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check frozen scientific files against SHA-256 hashes.")
    commands.add_parser("results", help="Print saved results and the exact estimand as JSON.")
    replay = commands.add_parser("reproduce", help="Recompute experiments in a new directory.")
    replay.add_argument("--mode", choices=("math", "raw"), default="math")
    replay.add_argument("--output", type=Path, required=True)
    fetch = commands.add_parser("fetch", help="Preview acquisition; download requires opt-in.")
    fetch.add_argument("--download", action="store_true", help="Start the ~15 GB raw download.")
    figures = commands.add_parser("figures", help="Reaggregate and render all six manuscript figures.")
    figures.add_argument("--output", type=Path, required=True)
    robustness = commands.add_parser("robustness", help="Supplemental reference-library and cohort sensitivity.")
    robustness.add_argument("--output", type=Path, required=True)
    robustness.add_argument("--seed", type=int, default=20261025)
    robustness.add_argument("--replicates", type=int, default=10000)
    robustness.add_argument("--check-reference", type=Path)
    robustness.add_argument("--no-figures", action="store_true")
    learning = commands.add_parser("learned-audit", help="Held-out-map supervised recommendation feasibility audit (ml extra).")
    learning.add_argument("--output", type=Path, required=True)
    learning.add_argument("--replay-predictions", type=Path)
    learning.add_argument("--check-reference", type=Path)
    prices = commands.add_parser("price-audit", help="State-aware private costs and cumulative capacity baseline.")
    prices.add_argument("--output", type=Path, required=True)
    prices.add_argument("--check-reference", type=Path)
    args = parser.parse_args(argv)
    try:
        root = repository_root()
        if args.command == "verify":
            verify(root)
        elif args.command == "results":
            print(json.dumps(results(root), indent=2))
        elif args.command == "robustness":
            from .robustness import run_analysis
            run_analysis(root, args.output.resolve(), seed=args.seed, replicates=args.replicates,
                         check_reference=args.check_reference, figures=not args.no_figures)
        elif args.command == "learned-audit":
            from .learning import run_learning
            run_learning(root, args.output.resolve(), replay_predictions=args.replay_predictions,
                         check_reference=args.check_reference)
        elif args.command == "price-audit":
            from .price_study import run_price_study
            run_price_study(root, args.output.resolve(), check_reference=args.check_reference)
        elif args.command == "reproduce":
            dest = args.output.resolve()
            if dest.exists():
                raise RuntimeError("Choose a new output directory; existing results are preserved.")
            dest.parent.mkdir(parents=True, exist_ok=True)
            verify(root)
            script = "reproduce_queries.py" if args.mode == "math" else "reproduce.py"
            run(root, root / "full_study/scripts" / script, dest)
        elif args.command == "fetch":
            rows = download_plan(root)
            print(json.dumps({
                "primary_maps": 30, "mechanics_fixtures": 2,
                "total_bytes": sum(row["demo_bytes"] for row in rows),
                "downloads_started": args.download,
            }, indent=2), flush=True)
            if args.download:
                verify(root)
                stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                dest = root / "runs" / f"acquire-{stamp}-{uuid.uuid4().hex[:8]}"
                env = prepare_acquisition(root, dest)
                print(f"Acquisition receipts: {dest.relative_to(root)}", flush=True)
                run(root, dest / "scripts/fetch_sample.py", env=env)
        elif args.command == "figures":
            dest = args.output.resolve()
            if dest.exists():
                raise RuntimeError("Choose a new figure output directory.")
            for name in ("data", "audit", "figures"):
                (dest / name).mkdir(parents=True, exist_ok=True)
            env = environment(root)
            env["CS2_FIGURE_ROOT"] = str(dest)
            for name in ("prepare_figure_data.py", "make_figures.py"):
                run(root, root / "paper/scripts" / name, env=env)
        return 0
    except (RuntimeError, ValueError, subprocess.CalledProcessError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
