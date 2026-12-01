"""Build the paper's figures, rerun its experiments, or check its results."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference_data"
STUDIES = (
    "channel_study", "precision_study", "direct_control_study",
    "calibrated_control_study", "process_study", "gate_noise_pilot",
    "reuse_control_study", "polynomial_baseline_audit", "renewal_study",
)
CONTRACT_STUDIES = (
    "precision", "resources", "fibre", "renewal", "inverse", "amortization",
    "amortization_resources", "direct_memory", "direct_memory_validation",
)
AUDITS = ("reflection_resources", "renewal_partition_audit")
FIGURE_SCRIPTS = (
    "build_figures", "build_appendix_channels", "build_bit_allocation",
    "build_quaternion_fibre", "build_overview", "build_paper_circuits",
    "build_workspace_contracts", "build_renewal", "build_contract_figures",
    "build_service_circuit",
)
PAPER_FIGURES = (
    "00_research_overview", "01_contract", "02_precision", "03_memory",
    "04_fibre", "05_noise", "06_renewal", "C01_qru_loading",
    "C03_grover_window", "C04_target_control", "A_resources", "A_calibration",
    "A_06_bit_allocation", "A_03_scalar_vs_channel", "A_07_quaternion_fibre",
    "A_02_fibre_cancellation", "A_04_dephasing_intervention", "A_reuse",
    "A01_depth", "A02_bounds", "score_service", "reuse_and_certification",
    "invariant_preparation", "inverse_perturbations", "polynomial_workspace",
    "rotation_precision",
)


def command(*args, extra_env=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    env.update(extra_env or {})
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


def figures(data):
    output = ROOT / "outputs/figures"
    output.mkdir(parents=True, exist_ok=True)
    for name in FIGURE_SCRIPTS:
        command(f"figures/{name}.py", extra_env={"QRU_DATA_DIR": str(data)})
    paper = output / "paper"
    paper.mkdir(exist_ok=True)
    for name in PAPER_FIGURES:
        source = output / f"{name}.pdf"
        if not source.read_bytes().rstrip().endswith(b"%%EOF"):
            raise ValueError(f"Incomplete figure: {source}")
        shutil.copyfile(source, paper / source.name)
    print(f"{len(PAPER_FIGURES)} paper figures in {paper}")


def experiments(study):
    if study in STUDIES:
        command(f"experiments/{study}.py")
    elif study in CONTRACT_STUDIES:
        command("experiments/paper_study.py", "--stage", study)
    elif study == "noise":
        command("experiments/gate_noise_pilot.py", "--optimized")
    elif study in AUDITS:
        command("-m", f"experiments.{study}")
    else:
        for name in STUDIES:
            command(f"experiments/{name}.py")
        command("experiments/paper_study.py", "--stage", "all")
        command("experiments/gate_noise_pilot.py", "--optimized")
        for name in AUDITS:
            command("-m", f"experiments.{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode")
    plot = sub.add_parser("figures", help="Build figures from data")
    plot.add_argument("--data", type=Path, default=REFERENCE)
    run = sub.add_parser("experiments", help="Recompute results in outputs/results")
    run.add_argument("--study", choices=("all", *STUDIES, *CONTRACT_STUDIES, "noise", *AUDITS),
                     default="all")
    sub.add_parser("verify", help="Check data, circuit identities and tests")
    sub.add_parser("notebook", help="Execute worked examples")
    args = parser.parse_args()
    if args.mode in (None, "figures"):
        figures(getattr(args, "data", REFERENCE).resolve())
    elif args.mode == "experiments":
        experiments(args.study)
    elif args.mode == "verify":
        command("scripts/check_paper.py")
        command("scripts/check_contracts.py")
        command("figures/verify_circuit_structure.py")
        command("-m", "pytest", "tests")
    else:
        command("scripts/execute_notebook.py")


if __name__ == "__main__":
    main()
