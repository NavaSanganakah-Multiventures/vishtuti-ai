"""Package the live serving test kernel (runs in GitHub Actions).

Embeds serving/app.py (gzip+base64) into the live-serve kernel template
and writes kernel metadata. No R2 download is needed.
"""

import argparse
import base64
import gzip
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(__file__))

PLACEHOLDER = "__EMBEDDED_APP_B64__"


def env(name, default=""):
    return os.environ.get(name, default)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default=env("KAGGLE_OWNER", "nasven"))
    ap.add_argument("--out-dir", default="kaggle-live-package")
    ap.add_argument("--reports-dir", default="live-reports")
    args = ap.parse_args()

    import live_serve_kernel as lk

    app_path = os.path.join(
        os.path.dirname(__file__), "..", "serving", "app.py"
    )
    with open(app_path, "rb") as f:
        app_source = f.read()
    embedded = base64.b64encode(
        gzip.compress(app_source, mtime=0)
    ).decode("ascii")

    template_path = os.path.join(os.path.dirname(__file__), "live_serve_kernel.py")
    with open(template_path, "r", encoding="utf-8") as f:
        template_text = f.read()
    if PLACEHOLDER not in template_text:
        raise SystemExit(f"template missing placeholder {PLACEHOLDER}")
    kernel_text = template_text.replace(PLACEHOLDER, embedded)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.reports_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "kernel.py"), "w", encoding="utf-8") as f:
        f.write(kernel_text)

    kernel_ref = f"{args.owner}/vishtuti-qwen-live"
    metadata = {
        "id": kernel_ref,
        "title": "vishtuti-qwen-live",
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
        "schema": "vishtuti-vidur-live-prepare-report-v1",
        "kernel_ref": kernel_ref,
        "model": "Qwen/Qwen3-4B",
        "app_source_bytes": len(app_source),
        "embedded_b64_bytes": len(embedded),
        "prompt_count": len(lk.PROMPTS),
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
