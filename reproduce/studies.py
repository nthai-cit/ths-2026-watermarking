"""Run individual manuscript studies in a new, self-contained working directory."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "reference/records"
# The internal filenames predate renumbering of the manuscript tables.
REPORTS = {
    "capacity": ("5a", ["capacity_tables"]),
    "main": ("6, 8 to 16, S7 to S10, S22", ["main_tables"]),
    "features": ("28, S1, S2", ["table18_summary", "table18_supplement"]),
    "wavelet": (
        "27, S3, S4",
        ["table17_summary", "table17_184_summary", "table17_supplement"],
    ),
    "registration": ("33", ["summarize_d_registration"]),
    "jpeg": ("35", ["jpeg_grid_d_stats"]),
    "geometry": ("34, S18", ["rd_stats geometry", "export_regions geometry"]),
    "texture": ("17, 18, S23, S24", ["rd_stats texture"]),
    "text": ("38, S28", ["rd_text90_stats"]),
    "perceptual": ("7, S27", ["perceptual_summarize"]),
    "controls": (
        "19, 20, S25, S26",
        ["rd_presence_stats", "rd_stats geometry", "rd_stats texture", "rd_extra_stats"],
    ),
    "search": (
        "29 to 31, S11 to S17",
        ["preflight_ctf5_phase2", "summarize_heldout_ctf5_d", "search_report"],
    ),
    "timing": ("21, 29, 30, S12, S13", ["summarize_time_ctf5_d"]),
    "baselines": ("23, 24, S5, S6, S30", ["table15_analysis", "baseline_excerpt"]),
    "shared": ("25, S29", ["rd_shared90_stats", "rd_targets90_stats"]),
    "regions": (
        "36, 37, S19 to S21",
        [
            "rd_ablation_stats complete",
            "rd_diagnostics",
            "rd_sensitivity",
            "export_regions regions",
        ],
    ),
    "bands": ("32", ["table19_summary"]),
}
SEARCH = [
    "preflight_ctf5_phase2",
    "scan_ctf5_d --pilot --workers W",
    "scan_ctf5_d --workers W",
    "replay_ctf5_d",
    "sensitivity_ctf5_d",
    "heldout_ctf5_d",
]
BASELINES = [
    "table15_full prepare W",
    "table15_evaluate W",
    "table15_extended",
    "table15_retarget",
]
FRESH = {
    "capacity": ["capacity_run"],
    "main": ["main_run"],
    "features": [
        "table18_setup",
        "table18_run pilot",
        "table18_run main",
        "table18_run matched",
    ],
    "wavelet": [
        f"table17{suffix}_run {mode}" for suffix in ("", "_184") for mode in ("pilot", "main")
    ],
    "registration": ["ablate_d_registration"],
    "jpeg": ["jpeg_grid_current_d --pilot --workers W", "jpeg_grid_current_d --workers W"],
    "geometry": ["rd_core"],
    "texture": ["rd_texture"],
    "text": ["rd_text90 pilot", "rd_text90 full"],
    "perceptual": ["perceptual_select_roi", "perceptual_score"],
    "controls": [
        "rd_core",
        "rd_texture",
        "rd_stats texture",
        "rd_presence",
        "rd_extra_presence",
    ],
    "search": SEARCH,
    "timing": [*SEARCH[:-1], "time_ctf5_d"],
    "baselines": BASELINES,
    "shared": [
        *BASELINES,
        "table15_analysis quality",
        "rd_shared90 pilot",
        "rd_shared90 full",
        "rd_targets90 pilot",
        "rd_targets90 full",
    ],
    "regions": [f"rd_ablate {mode}" for mode in ("pilot", "base", "random", "one", "varone")],
    "bands": [
        "table19_plan_maps",
        "table19_run pilot",
        "table19_run prepare",
        "table19_run main",
        "table19_reverse run",
    ],
}
EXTRA = {"shared": ["baselines"], "controls": ["geometry", "texture"], "timing": ["search"]}
FOLDERS = {
    "capacity": "capacity",
    "main": "config_d_attacks",
    "wavelet": "table17",
    "features": "table18",
    "registration": "registration_ablation",
    "jpeg": "jpeg_grid_D",
    "bands": "table19",
    "baselines": "table15_full",
    "shared": "review_after_ctf5/revision90/shared",
    "text": "review_after_ctf5/revision90/summary",
    "perceptual": "review_after_ctf5/R3_7_perceptual",
    "search": "ctf5_phase2",
    "timing": "ctf5_phase2/timing",
}


def unpack(name, work, digests):
    file = RECORDS / f"{name}.zip"
    if hashlib.sha256(file.read_bytes()).hexdigest() != digests[name]:
        raise ValueError(f"Archive checksum mismatch: {name}")
    with zipfile.ZipFile(file) as z:
        for member in z.namelist():
            if (
                not member.startswith(("outputs/", "new_paper/supplementary/"))
                or ".." in Path(member).parts
            ):
                raise ValueError(f"Invalid record path: {member}")
        z.extractall(work)


def prepare(work, selected, mode):
    """Create a disposable study tree. Never write into the packaged data or evidence."""
    scripts = work / "experiments"
    shutil.copytree(ROOT / "studies", scripts, ignore=shutil.ignore_patterns("__pycache__"))
    code = work / "code_wtm01/code_wtm01"
    if "capacity" in selected:
        shutil.copytree(ROOT / "reference/Table_5a", work / "reference/Table_5a")
    for folder in ("models", "scripts", "data"):
        shutil.copytree(
            ROOT / folder, code / folder, ignore=shutil.ignore_patterns("__pycache__")
        )
    digests = json.loads((RECORDS / "SHA256.json").read_text())
    needed = {"base"}
    for study in selected:
        if mode == "report":
            needed.add(study)
            needed.update(EXTRA.get(study, []))
        for name in [study, *EXTRA.get(study, [])]:
            if name + "-input" in digests:
                needed.add(name + "-input")
    if mode == "report" and "regions" in selected:
        needed.add("vote-bits")
    for group in sorted(needed):
        if group in digests:
            unpack(group, work, digests)
    if "shared" in selected and mode == "run":
        shared = RECORDS / "shared.zip"
        if hashlib.sha256(shared.read_bytes()).hexdigest() != digests["shared"]:
            raise ValueError("The archived S6 inputs do not match the manifest.")
        with zipfile.ZipFile(shared) as z:
            z.extract("new_paper/supplementary/Table_S6.csv", work)
    output = work / "outputs"
    for path in (
        "review_after_ctf5/revision90/summary",
        "review_d_batch/summary",
        "config_d_attacks",
    ):
        (output / path).mkdir(exist_ok=True, parents=True)
    if "perceptual" in selected:
        dest = output / FOLDERS["perceptual"]
        dest.mkdir(parents=True, exist_ok=True)
        for script in scripts.glob("perceptual_*.py"):
            shutil.copyfile(script, dest / script.name)
    if mode == "run":
        from .assets import prepare_assets

        for group, asset in [
            ({"baselines", "shared"}, "baselines"),
            ({"perceptual"}, "perceptual"),
        ]:
            if group.intersection(selected):
                for name in prepare_assets(asset, ROOT / "assets"):
                    target = work / "tmp" / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT / "assets" / name, target)
    import cv2
    import numpy as np

    hashes = {
        path.relative_to(work).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ("models", "scripts")
        for path in (code / folder).glob("*.py")
    }
    env = dict(
        python=sys.version.split()[0],
        opencv=cv2.__version__,
        numpy=np.__version__,
        sha256=hashes,
    )
    (output / "config_d_verification/environment.json").write_text(json.dumps(env, indent=2))
    return sorted(needed)


def execute(work, command, mode, workers):
    script, *args = command.split()
    args = [str(workers) if value == "W" else value for value in args]
    folder = (
        work / "experiments"
        if not script.startswith("perceptual_")
        else work / "outputs" / FOLDERS["perceptual"]
    )
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "RD_SHARD", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    env.update(
        WM_MODE=mode,
        WM_WORKERS=str(workers),
        PYTHONNOUSERSITE="1",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(work / "plot_cache"),
    )
    print("  ", script, *args, flush=True)
    log = work / "logs" / (script + "_" + "_".join(args) + ".log")
    with log.open("w", encoding="utf-8") as stream:
        job = subprocess.run(
            [sys.executable, "-B", "-u", str(folder / (script + ".py")), *args],
            cwd=work,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if job.returncode:
        print(log.read_text(encoding="utf8", errors="replace")[-1100:], file=sys.stderr)
        raise RuntimeError(f"{script} failed. See {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "check", "report", "run"])
    parser.add_argument("study", nargs="?", choices=[*REPORTS, "all"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--sample", action="store_true", help="Only run the four Table 5a validation cases."
    )
    args = parser.parse_args()
    if args.sample and (args.action, args.study) != ("run", "capacity"):
        parser.error("--sample requires run capacity")
    if args.action == "list":
        for name, (tables, _) in REPORTS.items():
            print(f"{name:15} Tables {tables}")
        return
    if args.action in ("report", "run") and not args.study:
        parser.error("Choose a study. Use list to display the table map.")
    if args.action == "run" and args.study == "all":
        parser.error("Run each image study separately to keep its inputs isolated.")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not __debug__:
        parser.error("Keep Python assertions enabled for study validation.")
    selected = list(REPORTS) if args.study == "all" else ([args.study] if args.study else [])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    work = ROOT / "runs" / f"{args.action}_{args.study or 'catalog'}_{stamp}"
    (work / "logs").mkdir(parents=True)
    print("Workspace:", work, flush=True)
    status = {"action": args.action, "studies": selected, "completed": [], "state": "preparing"}
    status["sample"] = args.sample
    try:
        status["archives"] = prepare(work, selected, args.action)
        execute(work, "check_catalog", args.action, args.workers)
        for study in selected:
            print("Study:", study, flush=True)
            commands = REPORTS[study][1]
            if args.sample:
                commands = ["capacity_run --sample"]
            elif args.action == "run":
                commands = FRESH[study] + commands
            for command in commands:
                execute(work, command, args.action, args.workers)
            status["completed"].append(study)
            print(
                "Results:",
                work / "outputs" / FOLDERS.get(study, "review_d_batch/summary"),
                flush=True,
            )
        status["state"] = "passed"
    except Exception as exc:
        status.update(state="failed", reason=str(exc))
        sys.exit(str(exc))
    finally:
        (work / "status.json").write_text(json.dumps(status, indent=2), encoding="utf8")
    print("PASS", args.action, args.study or "catalog")


if __name__ == "__main__":
    main()
