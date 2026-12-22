"""Strict local scratch continuation contract; no remote loading."""
import hashlib
import json
from pathlib import Path
import data_ledger as ledger

MANIFEST = "RESUME_CHECKPOINT.json"
PAYLOADS = (
    "model.safetensors", "optimizer-state.pt", "tokenizer.json", "tokenizer_config.json",
    "scratch-config.json", "planned-run.json", "completed-run.json",
    "consumption.jsonl", "validation.json", "CANDIDATE_NOT_PRODUCTION.json",
)


def file_hash(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or non-regular checkpoint payload: {path.name}")
    return ledger.sha_file(path)


def digest_object(value):
    return hashlib.sha256(ledger.canonical_json(value)).hexdigest()


def implementation_hashes(profiles):
    here = Path(__file__).resolve().parent
    return {name: ledger.sha_file(here/name) for name in
            ("train_scratch.py", "scratch_model.py", "scratch_resume.py", "data_ledger.py")} | {
                "scratch_profiles.json": ledger.sha_file(profiles)}


def load_parent(directory, trusted_hash, manifests, args, profile, curriculum):
    """Verify all listed bytes before safe model/optimizer deserialization."""
    ledger.hash_label(trusted_hash, "externally trusted resume manifest SHA-256")
    directory = directory.resolve(strict=True)
    manifest_path = directory/MANIFEST
    if file_hash(manifest_path) != trusted_hash:
        raise ValueError("Parent completion manifest SHA-256 differs")
    record = ledger.load_json(manifest_path)
    if not isinstance(record,dict) or record.get("schema") != "vishtuti-scratch-resume-v1" or record.get("status") != "verified-local-session":
        raise ValueError("Unsupported or incomplete resume checkpoint")
    payloads = record.get("payload_sha256")
    if not isinstance(payloads,dict) or set(payloads)!=set(PAYLOADS):
        raise ValueError("Unexpected checkpoint payload manifest")
    for name in PAYLOADS:
        if file_hash(directory/name)!=ledger.hash_label(payloads[name],name):
            raise ValueError(f"Parent payload checksum differs: {name}")
    run = ledger.load_json(directory/"completed-run.json")
    if not isinstance(run,dict) or run.get("status")!="completed":
        raise ValueError("Only fully completed bounded sessions can resume")
    ledger.validate_run(run,manifests,directory/"consumption.jsonl")
    if run.get("output_checkpoint_sha256")!=payloads["model.safetensors"] or run.get("tokenizer_sha256")!=payloads["tokenizer.json"]:
        raise ValueError("Parent run checkpoint/tokenizer lineage mismatch")
    cfg=ledger.load_json(directory/"scratch-config.json")
    if type(cfg.get("vocab_size")) is not int or not 256+6<=cfg["vocab_size"]<=profile["vocab_size"]:
        raise ValueError("Invalid parent actual vocabulary")
    if cfg!=dict(profile,vocab_size=cfg["vocab_size"]):
        raise ValueError("Resume requires identical architecture profile and positional config")
    tc=run.get("training_config",{})
    required={"profile":args.profile,"optimizer":args.optimizer,"learning_rate":args.learning_rate,
              "precision":"fp16_amp" if args.amp else "fp32","device":args.device,
              "seed":args.seed,"cpu_threads":args.cpu_threads}
    if any(tc.get(k)!=v for k,v in required.items()):
        raise ValueError("Resume requires same profile, optimizer, LR, device, precision, seed and CPU threads")
    if tc.get("implementation_sha256")!=implementation_hashes(args.profiles):
        raise ValueError("Resume implementation/config hashes differ; migration requires separate verification")
    stage=record.get("stage_length_cap")
    cursor=record.get("next_segment_cursor")
    start=record.get("session_start_cursor")
    total=record.get("stage_segment_count")
    cumulative=record.get("cumulative_successful_steps")
    prior_steps=run.get("resume",{}).get("prior_optimizer_steps")
    metrics=run.get("actual_training_metrics",{})
    if (any(type(x) is not int for x in (stage,cursor,start,total,cumulative,prior_steps))
            or prior_steps<0 or cumulative!=prior_steps+cursor-start or metrics.get("optimizer_steps_total")!=cumulative
            or not 0<=start<cursor<=total or tc.get("stage_length_cap")!=stage
            or metrics.get("successful_steps")!=cursor-start
            or run.get("resume",{}).get("stage_start_cursor")!=start):
        raise ValueError("Parent cursor, stage, run metrics disagree")
    ancestry=record.get("parent_manifest_sha256")
    mode=run.get("resume",{}).get("mode")
    if ancestry!=run.get("resume",{}).get("parent_manifest_sha256"):
        raise ValueError("Parent ancestry differs from completed run")
    if ancestry is None:
        if mode!="initial-random" or start!=0 or prior_steps!=0 or run.get("base_checkpoint_sha256") is not None:
            raise ValueError("Invalid initial session ancestry")
    else:
        ledger.hash_label(ancestry,"prior resume manifest SHA-256")
        if mode not in ("same-stage-continue","explicit-next-stage-reprocess-verified-corpus") or run.get("base_checkpoint_sha256") is None:
            raise ValueError("Invalid continuation ancestry")
        if mode=="explicit-next-stage-reprocess-verified-corpus" and start!=0:
            raise ValueError("Explicit new stage must start at cursor zero")
    if args.resume_next_stage:
        if args.profile=="smoke":
            if args.max_length<=stage:
                raise ValueError("Next smoke stage must increase length")
        else:
            if stage not in curriculum or curriculum.index(stage)+1>=len(curriculum) or curriculum[curriculum.index(stage)+1]!=args.max_length:
                raise ValueError("Next curriculum stage must be the immediate following length")
        policy="explicit-next-stage-reprocess-verified-corpus"
        requested_cursor=0
    else:
        if args.max_length!=stage:
            raise ValueError("Changed stage requires explicit --resume-next-stage")
        policy="same-stage-continue"
        requested_cursor=cursor
    return {"directory":directory,"manifest":record,"manifest_sha256":trusted_hash,
            "run":run,"config":cfg,"policy":policy,"requested_cursor":requested_cursor}


def verify_parent_events(parent, ordered_segments):
    """Reconstruct the prior stage's deterministic order; no silent replay."""
    record=parent["manifest"]
    if len(ordered_segments)!=record["stage_segment_count"]:
        raise ValueError("Parent stage segment count differs")
    start,end=record["session_start_cursor"],record["next_segment_cursor"]
    with (parent["directory"]/"consumption.jsonl").open("r",encoding="utf-8") as stream:
        actual=[json.loads(line) for line in stream if line.strip()]
    if len(actual)!=end-start:
        raise ValueError("Parent event count differs from cursor")
    for i,(event,(rid,left,right,_)) in enumerate(zip(actual,ordered_segments[start:end]),start+1):
        expected={"record_id":rid,"count":1,"step":i,"token_start":left,"token_end_exclusive":right,
                  "supervised_next_tokens":right-left-1,"unit":"record_segment_after_successful_optimizer_step"}
        if event!=expected:
            raise ValueError("Parent ordered consumption event differs from reconstructed source segment")


def save_optimizer(path, optimizer, scaler, torch, device, steps):
    # Only tensors and Python primitive state dicts; loading uses weights_only.
    state={"schema":"vishtuti-optimizer-state-v1","optimizer":optimizer.state_dict(),
           "scaler":scaler.state_dict(),"cpu_rng":torch.get_rng_state(),"optimizer_steps_total":steps,
           "cuda_rng":torch.cuda.get_rng_state() if device=="cuda" else None}
    torch.save(state,path)


def restore_optimizer(path, optimizer, scaler, torch, device, expected_steps, expected_hash):
    # Hash the same opened bytes supplied to weights-only load.
    with path.open("rb") as stream:
        digest=hashlib.sha256()
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
        if digest.hexdigest()!=expected_hash:
            raise ValueError("Parent optimizer changed before safe load")
        stream.seek(0)
        state=torch.load(stream,map_location="cpu",weights_only=True)
    if not isinstance(state,dict) or set(state)!={"schema","optimizer","scaler","cpu_rng","cuda_rng","optimizer_steps_total"} or state["schema"]!="vishtuti-optimizer-state-v1":
        raise ValueError("Unsupported optimizer continuation state")
    if not isinstance(state["optimizer"],dict) or not isinstance(state["scaler"],dict):
        raise ValueError("Malformed optimizer continuation state")
    if state["optimizer_steps_total"]!=expected_steps:
        raise ValueError("Optimizer step total disagrees with verified lineage")
    saved_groups=state["optimizer"].get("param_groups")
    expected_groups=optimizer.state_dict()["param_groups"]
    if saved_groups!=expected_groups:
        raise ValueError("Optimizer parameter groups/settings changed")
    saved_state=state["optimizer"].get("state")
    expected_param_ids={p for group in expected_groups for p in group["params"]}
    if not isinstance(saved_state,dict) or set(saved_state)!=expected_param_ids:
        raise ValueError("Optimizer state does not cover every trained parameter")
    for param_state in saved_state.values():
        step=param_state.get("step")
        if not isinstance(step,torch.Tensor) or step.numel()!=1 or step.item()!=expected_steps:
            raise ValueError("Optimizer per-parameter step counter disagrees with lineage")
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["cpu_rng"])
    if device=="cuda":
        if state["cuda_rng"] is None:
            raise ValueError("Missing saved CUDA RNG state")
        torch.cuda.set_rng_state(state["cuda_rng"])
    elif state["cuda_rng"] is not None:
        raise ValueError("Unexpected CUDA RNG for CPU session")


def completion_manifest(output, stage, start, cursor, total, parent_hash, cumulative):
    return {"schema":"vishtuti-scratch-resume-v1","status":"verified-local-session",
            "stage_length_cap":stage,"session_start_cursor":start,
            "next_segment_cursor":cursor,"stage_segment_count":total,
            "parent_manifest_sha256":parent_hash,"cumulative_successful_steps":cumulative,
            "payload_sha256":{name:file_hash(output/name) for name in PAYLOADS}}
