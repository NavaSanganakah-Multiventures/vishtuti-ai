"""Build a tiny original trilingual pipeline fixture. Not an adequate language corpus."""
from pathlib import Path
import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict

import data_ledger as ledger
import manage_kaggle_scratch as control
import pack_kaggle_corpus as pack
import prepare_text_corpus as prep

SOURCE = Path(__file__).resolve().parents[1] / "data/pilot/original-trilingual-v1.jsonl"
LANGS = {"hi", "en", "sa"}
SOURCE_REF = "original-trilingual-pilot-v1:"
LICENSE = "other"  # Original project-authored, owner-authorized internal pilot; see metadata description and README.
MAX_STEPS = 5


def coverage(source):
    groups = defaultdict(set)
    split_counts = {split: Counter() for split in prep.SPLITS}
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if set(row) != {"text", "group_id", "source_ref"}:
                raise ValueError("invalid pilot record")
            prefix, language = row["source_ref"].rsplit(":", 1)
            if prefix + ":" != SOURCE_REF or language not in LANGS:
                raise ValueError("unsupported pilot source/language")
            group = row["group_id"]
            if not group.startswith("pilot-v1:") or language in groups[group]:
                raise ValueError("invalid or duplicated pilot group/language")
            groups[group].add(language)
            split_counts[prep.group_split(group)][language] += 1
    if len(groups) != 36 or any(langs != LANGS for langs in groups.values()):
        raise ValueError("expected 36 complete aligned groups")
    if any(set(counts) != LANGS or any(n <= 0 for n in counts.values()) for counts in split_counts.values()):
        raise ValueError("every split must include all three languages")
    return {split: dict(sorted(counts.items())) for split, counts in split_counts.items()}


def build(source, output, dataset_ref):
    counts = coverage(source)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "pilot.zip"
        prepared = prep.prepare(source, ledger.sha_file(source), archive, LICENSE)
        report = pack.stage_zip(archive, prepared["corpus_zip_sha256"], output, dataset_ref, LICENSE)
        report.update(pilot=True, production_approved=False, source_sha256=prepared["source_sha256"],
                      language_record_counts=counts, recommended_initial_max_steps=MAX_STEPS,
                      purpose="original trilingual infrastructure pilot only")
        meta_path = output / "dataset-metadata.json"
        meta = ledger.load_json(meta_path)
        meta["description"] = "Original project-authored trilingual infrastructure fixture; internal experimental use only; not a training-quality corpus."
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return report


def workflow():
    env = os.environ
    if env.get("GITHUB_REF") != "refs/heads/main":
        raise ValueError("pilot staging requires reviewed main")
    mode = env.get("OPERATION", "validate")
    if mode not in {"validate", "create-private"}:
        raise ValueError("invalid pilot operation")
    if mode == "create-private" and (env.get("CONFIRM_CREATE") != "true" or env.get("GITHUB_RUN_ATTEMPT") != "1"):
        raise ValueError("fresh explicitly confirmed private dataset creation required")
    run_id = control.require_match(control.RUN_RE, env["GITHUB_RUN_ID"], "GitHub run id")
    dataset_ref = control.validate_dataset_ref(env["KAGGLE_OWNER"] + "/vishtuti-scratch-pilot-" + run_id)
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "dataset"
        report = build(SOURCE, output, dataset_ref)
        if mode == "create-private":
            control.execute(pack.private_create_command(output))
            report["status"] = "private_creation_requested"
        with Path("pilot-report.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["workflow", "validate-source"])
    args=parser.parse_args()
    if args.operation=="workflow":
        workflow()
    else:
        print(json.dumps(coverage(SOURCE), indent=2))
