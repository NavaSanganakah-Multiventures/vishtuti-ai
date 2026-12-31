"""Package the zero-training baseline kernel (runs in GitHub Actions).

Copies finetune/baseline_infer.py into a Kaggle package directory and
writes kernel metadata. No dataset download is needed: prompts and the
system prompt live in the kernel script itself.
"""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(__file__))


def env(name, default=""):
    return os.environ.get(name, default)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default=env("KAGGLE_OWNER", "nasven"))
    ap.add_argument("--out-dir", default="kaggle-baseline-package")
    ap.add_argument("--reports-dir", default="baseline-reports")
    args = ap.parse_args()

    import baseline_infer

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.reports_dir, exist_ok=True)
    src = os.path.join(os.path.dirname(__file__), "baseline_infer.py")
    shutil.copyfile(src, os.path.join(args.out_dir, "kernel.py"))

    kernel_ref = f"{args.owner}/vishtuti-qwen-baseline"
    metadata = {
        "id": kernel_ref,
        "title": "vishtuti-qwen-baseline",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(
        os.path.join(args.out_dir, "kernel-metadata.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2, sort_keys=True)

    report = {
        "schema": "vishtuti-vidur-baseline-prepare-report-v1",
        "kernel_ref": kernel_ref,
        "models": baseline_infer.MODELS,
        "prompt_count": len(baseline_infer.PROMPTS),
        "config_count": len(baseline_infer.MODELS) * 2,
        "source_commit": env("GITHUB_SHA"),
        "accelerator": "NvidiaTeslaT4",
        "timeout_seconds": int(env("TIMEOUT_SECONDS", "7200") or 7200),
        "mode": "submit",
        "training_requested": False,
        "production_approved": False,
    }
    with open(
        os.path.join(args.reports_dir, "prepare-report.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2, sort_keys=True)
    with open(
        os.path.join(args.reports_dir, "run-request.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
