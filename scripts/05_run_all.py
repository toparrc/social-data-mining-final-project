from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--cutoff", default="2022-12-01")
    parser.add_argument("--skip_event", action="store_true")
    parser.add_argument("--placebo", action="store_true")
    args = parser.parse_args()

    py = sys.executable
    run([py, "scripts/00_check_data.py"])
    run([py, "scripts/01_clean_data.py", "--start", args.start, "--end", args.end, "--cutoff", args.cutoff])
    run([py, "scripts/02_descriptive_plots.py"])
    model_cmd = [py, "scripts/03_run_models.py"]
    if args.placebo:
        model_cmd.append("--placebo")
    run(model_cmd)
    if not args.skip_event:
        run([py, "scripts/04_event_study.py"])
    print("\nAll done. Check outputs/figures, outputs/models, outputs/tables.")


if __name__ == "__main__":
    main()
