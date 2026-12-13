# -*- coding: utf-8 -*-
"""Spyder launcher for a user-selected subset of the R=1000 ML simulations.

Open THIS file in Spyder and press F5. A separate Python process runs each
selected case using the unchanged, validated production script bundled here.
The engine's original per-case checkpoints remain compatible with this launcher.

You can interrupt this launcher and run it again later. The production engine
will resume cases at their saved checkpoints and skip finished cases.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

# ===================== USER-EDITABLE RUN SETTINGS ========================
SIMULATION = 1
SELECTED_CASES = (1, 5, 9, 13, 17, 21, 25, 29)
REPLICATIONS = 1000             # Per case, not combined
STUDY_N = 100                   # Observations per study
TORCH_THREADS = 1               # CPU setting; does not change model training

# Use the SAME output root as any previous runs you want to resume.
# Keep the exact engine file unchanged throughout those runs.
FOLDER = Path(__file__).resolve().parent
OUTPUT_ROOT = FOLDER / "ML_R1000_RESULTS_CLEAN"
ENGINE = FOLDER / "Simulation1_R1000_READY_CLEAN.py"

# Set True to print the case schedule without performing any simulation.
PREVIEW_ONLY = False
# ========================================================================

# Fingerprint of the verified production engine supplied in this package.
EXPECTED_ENGINE_SHA256 = "72e77526c8ef537d612a58eb463321fec7d01befcf5b3958ed3cfec12ffe9978"


def preflight():
    if not ENGINE.is_file():
        raise FileNotFoundError(
            f"Missing production engine: {ENGINE}. Put all four .py files "
            "from the ZIP together in the same directory."
        )
    actual = hashlib.sha256(ENGINE.read_bytes()).hexdigest()
    if actual != EXPECTED_ENGINE_SHA256:
        raise RuntimeError(
            f"Engine file does not match verified bundled version: {ENGINE}\n"
            f"Expected: {EXPECTED_ENGINE_SHA256}\nActual: {actual}\n"
            "Do not edit or overwrite an active production engine."
        )
    if not sys.executable:
        raise RuntimeError("Spyder did not provide a Python executable")
    if not (REPLICATIONS >= 1 and TORCH_THREADS >= 1 and STUDY_N in (50, 100, 150)):
        raise ValueError("Invalid replication, study size, or CPU-thread setting")

    # Check every selected case before launching any potentially long work.
    for case in SELECTED_CASES:
        manifest = (OUTPUT_ROOT / f"Simulation{SIMULATION}" /
                    f"n{STUDY_N}" / f"Case{case}" / "production_manifest.json")
        if not manifest.exists():
            continue
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        required = {
            "source_sha256": EXPECTED_ENGINE_SHA256,
            "simulation": SIMULATION,
            "case": case,
            "replications": REPLICATIONS,
            "study_n": STUDY_N,
            "torch_threads": TORCH_THREADS,
        }
        for key, expected in required.items():
            if previous.get(key) != expected:
                raise RuntimeError(
                    f"Checkpoint manifest mismatch in {manifest}\n"
                    f"Field '{key}': saved={previous.get(key)!r}, "
                    f"requested={expected!r}.\n"
                    "Do not delete checkpoints or edit their hashes. "
                    "Choose the original engine version or a different OUTPUT_ROOT."
                )


def main():
    preflight()
    print("=" * 70, flush=True)
    print(f"Simulation {SIMULATION} | SELECTED cases {SELECTED_CASES}", flush=True)
    print(f"Replications PER CASE: {REPLICATIONS} | Study n: {STUDY_N}", flush=True)
    print(f"Total scheduled replications: {len(SELECTED_CASES) * REPLICATIONS}", flush=True)
    print(f"Python: {sys.executable}", flush=True)
    print(f"Engine: {ENGINE}", flush=True)
    print(f"Output root: {OUTPUT_ROOT}", flush=True)
    print("=" * 70, flush=True)
    for idx, case in enumerate(SELECTED_CASES, 1):
        cmd = [
            sys.executable, "-u", str(ENGINE),
            "--case", str(case),
            "--study-n", str(STUDY_N),
            "--replications", str(REPLICATIONS),
            "--out-root", str(OUTPUT_ROOT),
            "--torch-threads", str(TORCH_THREADS),
        ]
        if PREVIEW_ONLY:
            print(f"[PREVIEW {idx}/{len(SELECTED_CASES)}] Case {case}: {cmd}", flush=True)
            continue
        print(f"\n>>> START CASE {case} ({idx} of {len(SELECTED_CASES)}) <<<", flush=True)
        status = subprocess.run(cmd, cwd=str(FOLDER)).returncode
        if status != 0:
            raise RuntimeError(
                f"Simulation {SIMULATION}, Case {case} exited with status {status}. "
                "Read the original traceback ABOVE this message. "
                "Completed replications remain checkpointed; fix the cause "
                "before restarting THIS launcher."
            )
        print(f">>> CASE {case} DONE OR ALREADY COMPLETE <<<", flush=True)
    if PREVIEW_ONLY:
        print("PREVIEW COMPLETE; no simulation was executed.", flush=True)
    else:
        print("ALL SELECTED CASES COMPLETED.", flush=True)


if __name__ == "__main__":
    main()
