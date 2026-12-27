"""Scratch decoder pretraining: local corpus only, random initialization.

Default dry-run audits inputs and estimates resources without allocating model
weights or training a tokenizer. Explicit --train is required for computation.
Only initial length stages are enabled for a new scratch run; longer stages
need a separately verified continuation mechanism, not random reinitialization.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

import data_ledger as ledger
import scratch_resume as resume
from segment_stream import SegmentStreamer, first_segments_with_count, index_segments, shuffled_order

TARGET_CONTEXT = 200000
SPECIALS = ["<|endoftext|>", "<|pad|>", "<|bos|>", "<|system|>", "<|user|>", "<|assistant|>"]
LOSS_BLOCK = 128


def load_profile(path, name):
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("schema") != "vishtuti-scratch-profiles-v1" or spec.get("max_position_embeddings") != TARGET_CONTEXT:
        raise ValueError("Invalid scratch profile schema/200000 position capacity")
    p = dict(spec["profiles"][name])
    keys = ("hidden_size", "num_layers", "num_heads", "num_kv_heads", "intermediate_size",
            "vocab_size", "window", "query_block", "phase_group", "max_runtime_length")
    if any(type(p.get(k)) is not int or p[k] < 1 for k in keys):
        raise ValueError("Invalid positive profile dimension")
    if (p["hidden_size"] % p["num_heads"] or (p["hidden_size"] // p["num_heads"]) % 2
            or p["num_heads"] % p["num_kv_heads"] or p["vocab_size"] < 256+len(SPECIALS)
            or p["max_runtime_length"] > TARGET_CONTEXT):
        raise ValueError("Invalid GQA, rotary, vocabulary or context dimensions")
    if not isinstance(p.get("dilations"), list) or len(p["dilations"]) != p["num_layers"] or any(
            type(d) is not int or d < 1 for d in p["dilations"]):
        raise ValueError("Need one positive dilation per layer")
    if not isinstance(spec.get("rope_theta"), (int,float)) or not math.isfinite(spec["rope_theta"]) or spec["rope_theta"] <= 1:
        raise ValueError("Invalid RoPE theta")
    p.update(max_position_embeddings=TARGET_CONTEXT, rope_theta=spec["rope_theta"],
             architecture="vishtuti-dilated-sdpa-v1")
    curriculum = spec.get("curriculum")
    if (not isinstance(curriculum, list) or not curriculum or any(type(n) is not int or n<2 for n in curriculum)
            or sorted(set(curriculum)) != curriculum or curriculum[-1] != TARGET_CONTEXT):
        raise ValueError("Invalid progressive context curriculum")
    return p, curriculum


def parameter_count(p):
    h, f, layers = p["hidden_size"], p["intermediate_size"], p["num_layers"]
    kv = p["num_kv_heads"] * (h//p["num_heads"])
    # Q/O, K/V, SwiGLU 3 matrices, two RMSNorms; tied output embedding.
    return p["vocab_size"]*h + layers*(2*h*h + 2*h*kv + 3*h*f + 2*h) + h


def receptive_range(p):
    return 1 + (p["window"] - 1) * sum(p["dilations"])


def estimate_memory(p, length, corpus_bytes=0, optimizer="adamw", amp=False):
    """Conservative planning estimate; neither an allocation nor a guarantee."""
    n = parameter_count(p)
    h, ff, layers, heads = p["hidden_size"], p["intermediate_size"], p["num_layers"], p["num_heads"]
    # FP32 model/gradients and optimizer. Adafactor estimates factored
    # second moments and a conservative peak single-matrix working set.
    kv=p["num_kv_heads"]*(h//heads)
    matrices=[(p["vocab_size"],h)]+[(h,h),(h,h),(kv,h),(kv,h),(ff,h),(ff,h),(h,ff)]*layers
    if optimizer=="adamw":
        params=n*20
    elif optimizer=="adafactor":
        factored=4*(sum(a+b for a,b in matrices)+(2*layers+1)*h+len(matrices))
        transient=24*max(a*b for a,b in matrices)
        params=8*n+factored+transient
    else:
        raise ValueError("Unsupported optimizer")
    if amp:
        params+=2*n  # conservative autocast weight cache
    checkpointed_hidden = 4*length*h*(layers+3)
    one_layer_math_attention = 4*heads*length*min(length, p["window"] + p["query_block"])*3
    one_layer_ff_and_qkv = 4*length*(ff*4+h*8)
    loss_block = 4*min(length, LOSS_BLOCK)*p["vocab_size"]*3
    planned = int((params+checkpointed_hidden+one_layer_math_attention+one_layer_ff_and_qkv+loss_block)*1.25+512*1024**2)
    return {"parameters_upper_bound": n, "optimizer":optimizer, "fp16_amp":amp, "parameter_optimizer_bytes": params,
            "checkpointed_hidden_bytes": checkpointed_hidden,
            "one_layer_math_attention_bytes": one_layer_math_attention,
            "loss_block_bytes": loss_block, "estimated_device_bytes": planned,
            "estimated_device_gib": round(planned/1024**3, 3),
            # Streaming segments: host holds row texts + segment metadata only
            # (no materialized token lists), so corpus multiplier drops 64 -> 8.
            "estimated_host_bytes": corpus_bytes*8+n*(16 if optimizer=="adamw" else 12)+1024**3,
            "corpus_host_bytes_rough": corpus_bytes*8,
            "theoretical_receptive_range_tokens": receptive_range(p),
            "configured_max_positions": TARGET_CONTEXT, "actual_stage_length": length,
            "empirical_long_context_quality_verified": False,
            "note": "Batch-one planning estimate, not measured VRAM. Backend, kernel, allocator and host-memory costs vary."}


def verify_text_file(path, manifest, max_bytes):
    """Read and verify rows and source digest from the same opened bytes."""
    ledger.validate_manifest(manifest)
    if path.stat().st_size > max_bytes:
        raise ValueError("Corpus exceeds configured in-memory byte limit; use reviewed sharding first")
    digest, records, total = hashlib.sha256(), [], 0
    expected = manifest["records"]
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            total += len(raw)
            if total > max_bytes:
                raise ValueError("Corpus exceeds configured byte limit")
            digest.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            content = ledger.content_of(row)
            if set(content) != {"text"}:
                raise ValueError("Scratch base pretraining accepts TEXT only, not instruction Q&A")
            rid = ledger.hash_value(content)
            if len(records) >= len(expected):
                raise ValueError("Source contains extra records")
            proof = expected[len(records)]
            group = row.get("group_id")
            group_hash = None if group is None else ledger.hash_value(
                [manifest["group_namespace"], ledger.label(group, "group_id")])
            if (proof["record_id"] != rid or proof["line_number"] != line_number
                    or proof["source_ref"] != row.get("source_ref", manifest["source_ref"])
                    or proof.get("group_sha256") != group_hash
                    or proof.get("question_sha256") is not None
                    or row.get("split",manifest["split"]) != manifest["split"]):
                raise ValueError("Source row ID, line, source, split or group disagrees with manifest")
            text = row["text"]
            if any(token in text for token in SPECIALS):
                raise ValueError("Source contains a reserved special-token spelling")
            records.append((rid, text))
    if digest.hexdigest() != manifest["source_file_sha256"] or len(records) != len(expected):
        raise ValueError("Source bytes or record count disagree with the immutable manifest")
    return records, total


def audit_inputs(args):
    supplied = (args.train_data, args.train_manifest, args.validation_data,
                args.validation_manifest, args.test_manifest)
    if not any(supplied) and not args.train:
        return None
    if not all(supplied):
        raise ValueError("Supply train+validation source/manifest and audit-only test manifest")
    manifests = [ledger.load_json(path) for path in
                 (args.train_manifest, args.validation_manifest, args.test_manifest)]
    if [m.get("split") for m in manifests] != ["train","validation","test"]:
        raise ValueError("Use train, validation, test manifests in their exact roles")
    report = ledger.audit_selection(manifests)
    if any(record.get("question_sha256") is not None for manifest in manifests for record in manifest["records"]):
        raise ValueError("Base pretraining requires TEXT manifests in every split")
    input_sizes=[args.train_data.stat().st_size,args.validation_data.stat().st_size]
    if any(size>args.max_corpus_bytes for size in input_sizes) or sum(input_sizes)*8>getattr(args,"host_memory_budget_gib",16)*1024**3:
        raise ValueError("Corpus exceeds configured byte/host-memory preflight")
    train, train_bytes = verify_text_file(args.train_data, manifests[0], args.max_corpus_bytes)
    held, held_bytes = verify_text_file(args.validation_data, manifests[1], args.max_corpus_bytes)
    # Do not open or accept any test data file. Only audit its manifest hashes.
    return manifests, report, train, held, train_bytes + held_bytes


def train_tokenizer(rows, target_vocab):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=target_vocab, min_frequency=2,
        show_progress=False, special_tokens=SPECIALS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator((text for _,text in rows), trainer=trainer, length=len(rows))
    vocab = tokenizer.get_vocab()
    if not all(char in vocab for char in pre_tokenizers.ByteLevel.alphabet()):
        raise ValueError("New tokenizer is missing a ByteLevel alphabet mapping")
    if any(vocab.get(token) != index for index,token in enumerate(SPECIALS)):
        raise ValueError("Unexpected special token IDs in new tokenizer")
    return tokenizer


def token_segments(rows, tokenizer, length):
    """One record at a time, BOS/EOS once, next-token targets cover text once."""
    segments = []
    for rid, text in rows:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not ids or tokenizer.decode(ids, skip_special_tokens=False) != text or any(i < len(SPECIALS) for i in ids):
            raise ValueError("Text fails exact tokenizer roundtrip or includes special IDs")
        tokens = [2] + ids + [0]
        start = 0
        while start < len(tokens)-1:
            end = min(len(tokens), start+length)
            segments.append((rid, start, end, tokens[start:end]))
            # Overlap one context token so each next-token target is supervised once.
            start = end-1
    if not segments:
        raise ValueError("No usable token segments")
    return segments


def write_bytes_new(path, content):
    """Publish a complete local file atomically without overwriting a prior file."""
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    # Same-directory hard link is exclusive: never overwrite existing record.
    try:
        os.link(temporary,path)
    finally:
        temporary.unlink()
    if hasattr(os,"O_DIRECTORY"):
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_json_new(path, value):
    write_bytes_new(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode("utf-8"))


def tensor_items_digest(items, torch):
    h = hashlib.sha256()
    # Callers supply stable sorted order; avoid eagerly loading all file tensors.
    for name, tensor in items:
        value = tensor.detach().cpu().contiguous()
        payload = value.view(torch.uint8).numpy().tobytes()
        h.update(ledger.canonical_json({"name":name,"shape":list(value.shape),"dtype":str(value.dtype),
                                        "tensor_sha256":hashlib.sha256(payload).hexdigest()}))
    return h.hexdigest()


def tensor_state_digest(model, torch):
    return tensor_items_digest(sorted(model.state_dict().items()),torch)


def build_optimizer(name, model, torch, learning_rate):
    if name=="adamw":
        return torch.optim.AdamW(model.parameters(),lr=learning_rate,foreach=False)
    if name=="adafactor":
        if not hasattr(torch.optim,"Adafactor"):
            raise ValueError("Explicit Adafactor requires PyTorch with torch.optim.Adafactor; no silent fallback")
        # PyTorch Adafactor (not Transformers Adafactor): lr caps the
        # relative step rho_t=min(lr, 1/sqrt(t)); no relative_step kwarg.
        # See https://docs.pytorch.org/docs/stable/generated/torch.optim.Adafactor.html
        return torch.optim.Adafactor(model.parameters(),lr=learning_rate,foreach=False)
    raise ValueError("Unsupported optimizer")


def log_successful_step(stream, rid, start, end, step):
    event = {"record_id":rid, "count":1, "step":step, "token_start":start,
             "token_end_exclusive":end, "supervised_next_tokens":end-start-1,
             "unit":"record_segment_after_successful_optimizer_step"}
    stream.write(json.dumps(event, sort_keys=True)+"\n")
    stream.flush()
    os.fsync(stream.fileno())


def run_training(args, profile, audited, estimate, parent=None):
    # No hidden HF/Kaggle endpoint or uploaded checkpoint.
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    import torch
    from safetensors.torch import save_file, load_file
    from safetensors import safe_open
    from scratch_model import ScratchLM
    from importlib.metadata import version

    manifests, report, train_rows, validation_rows, _ = audited
    if args.device == "cpu" and args.profile != "smoke":
        raise ValueError("CPU is supported only for the smoke profile; substantial training requires explicit CUDA")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA explicitly requested but unavailable")
        free_bytes, _ = torch.cuda.mem_get_info()
        if estimate["estimated_device_bytes"] > free_bytes:
            raise ValueError("Conservative device estimate exceeds current free GPU memory")
    elif args.amp:
        raise ValueError("FP16 AMP requires explicit CUDA")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    cursor=0
    prior_optimizer_steps=0
    if parent is None:
        tokenizer = train_tokenizer(train_rows, profile["vocab_size"])
        tokenizer_bytes=tokenizer.to_str().encode("utf-8")
    else:
        tc=parent["run"]["training_config"]
        if (tc.get("torch_version")!=str(torch.__version__) or tc.get("tokenizers_version")!=version("tokenizers")
                or tc.get("safetensors_version")!=version("safetensors")):
            raise ValueError("Resume ML library versions must match parent")
        from tokenizers import Tokenizer
        tokenizer_bytes=(parent["directory"]/"tokenizer.json").read_bytes()
        if hashlib.sha256(tokenizer_bytes).hexdigest()!=parent["manifest"]["payload_sha256"]["tokenizer.json"]:
            raise ValueError("Parent tokenizer changed after checksum verification")
        tokenizer=Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
        old_index=index_segments(train_rows,tokenizer,parent["manifest"]["stage_length_cap"])
        old_ordered=[old_index[i] for i in shuffled_order(len(old_index),args.seed)]
        resume.verify_parent_events(parent,old_ordered)
        cursor=parent["requested_cursor"]
        prior_optimizer_steps=parent["manifest"]["cumulative_successful_steps"]
    train_index = index_segments(train_rows, tokenizer, args.max_length)
    held_chosen, held_total = first_segments_with_count(
        validation_rows, tokenizer, args.max_length, args.validation_max_segments)
    # One bounded session consumes an explicit remaining slice of a
    # deterministic stage order. Next-stage repetition must be explicit.
    # Streaming: only segment metadata is materialized; token lists are
    # re-derived per segment during the loop (bounded host memory).
    if cursor+args.max_steps > len(train_index):
        raise ValueError("Additional steps exceed remaining verified train segments")
    train_meta = [train_index[i] for i in shuffled_order(len(train_index), args.seed)]
    vocab_size=tokenizer.get_vocab_size()
    if not 256+len(SPECIALS)<=vocab_size<=profile["vocab_size"]:
        raise ValueError("Actual tokenizer size violates profile resource bound")
    actual = dict(profile, vocab_size=vocab_size)
    model = ScratchLM(actual).to(args.device)
    if sum(p.numel() for p in model.parameters()) != parameter_count(actual):
        raise ValueError("Initialized parameter count differs from architecture estimate")
    if parent is None:
        initial_digest=tensor_state_digest(model,torch)
    else:
        weights_path=parent["directory"]/"model.safetensors"
        if resume.file_hash(weights_path)!=parent["manifest"]["payload_sha256"]["model.safetensors"]:
            raise ValueError("Parent model changed after checksum verification")
        model.load_state_dict(load_file(str(weights_path),device="cpu"),strict=True)
        if tensor_state_digest(model,torch)!=parent["run"]["output_tensor_state_sha256"]:
            raise ValueError("Loaded parent tensor bytes disagree with last completed run")
        initial_digest=None
    tok_sha = hashlib.sha256(tokenizer_bytes).hexdigest()
    config_bytes=ledger.canonical_json(actual)
    config_sha=hashlib.sha256(config_bytes).hexdigest()
    output = args.output.resolve()
    run = {"schema":"vishtuti-training-run-v1","run_id":args.run_id,"phase":"pretraining",
        "status":"planned","code_commit":args.code_commit,
        "base_checkpoint_sha256":None if parent is None else parent["manifest"]["payload_sha256"]["model.safetensors"],
        "resume":{"mode":"initial-random" if parent is None else parent["policy"],
                  "stage_start_cursor":cursor,"prior_optimizer_steps":prior_optimizer_steps,
                  "parent_manifest_sha256":None if parent is None else parent["manifest_sha256"]},
        "tokenizer_sha256":tok_sha,"dataset_manifest_sha256":report["selected_manifest_sha256"],
        "training_config":{"profile":args.profile,"optimizer":args.optimizer,"learning_rate":args.learning_rate,
            "precision":"fp16_amp" if args.amp else "fp32","max_steps":args.max_steps,
            "stage_length_cap":args.max_length,"validation_max_segments":args.validation_max_segments,
            "tokenizer_training_manifest_sha256":manifests[0]["manifest_sha256"],
            "tokenizer_training_record_count":len(train_rows),"actual_vocab_size":vocab_size,
            "device":args.device,"seed":args.seed,"cpu_threads":args.cpu_threads,"torch_version":str(torch.__version__),
            "tokenizers_version":version("tokenizers"),"safetensors_version":version("safetensors"),
            "implementation_sha256":resume.implementation_hashes(args.profiles)},
        "consumption":{"status":"not_run"},"output_checkpoint_sha256":None}
    if parent is None:
        run["initialization"]={"type":"random","seed":args.seed,"config_sha256":config_sha,
                               "initial_weights_sha256":initial_digest}
    optimizer = build_optimizer(args.optimizer,model,torch,args.learning_rate)
    run["training_config"]["optimizer_defaults"]=optimizer.defaults
    run["training_config"]["learning_rate_semantics"]=(
        "PyTorch Adafactor relative-step upper bound; parameter RMS-scaled update"
        if args.optimizer=="adafactor" else "AdamW learning rate")
    ledger.validate_run(run, manifests)
    scaler = torch.amp.GradScaler("cuda",enabled=args.amp)
    if parent is not None:
        state_path=parent["directory"]/"optimizer-state.pt"
        if resume.file_hash(state_path)!=parent["manifest"]["payload_sha256"]["optimizer-state.pt"]:
            raise ValueError("Parent optimizer changed after checksum verification")
        resume.restore_optimizer(state_path,optimizer,scaler,torch,args.device,prior_optimizer_steps,
                                 parent["manifest"]["payload_sha256"]["optimizer-state.pt"])
    counts = Counter()
    supervised_training_tokens=0
    max_observed_training_segment=0
    log_path = output/"consumption.jsonl"
    output.mkdir(exist_ok=False)
    try:
        write_json_new(output/"planned-run.json",run)
        write_bytes_new(output/"tokenizer.json",tokenizer_bytes)
        write_bytes_new(output/"scratch-config.json",config_bytes)
        write_json_new(output/"tokenizer_config.json",{"model_max_length":TARGET_CONTEXT,
            "eos_token":SPECIALS[0],"pad_token":SPECIALS[1],"bos_token":SPECIALS[2],
            "training_phase":"base_pretraining","chat_template":None})
        model.train()
        with log_path.open("x",encoding="utf-8") as stream:
            streamer = SegmentStreamer(train_rows, tokenizer)
            for step, (rid,start,end,segment) in enumerate(
                    streamer.iter_tokens(train_meta[cursor:cursor+args.max_steps]),cursor+1):
                ids = torch.tensor([segment],dtype=torch.long,device=args.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=args.device,dtype=torch.float16,enabled=args.amp):
                    loss = model.next_token_loss(ids,block_tokens=LOSS_BLOCK)
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < before:
                    raise ValueError("Optimizer step skipped by AMP; not recorded as consumption")
                if not all(torch.isfinite(p).all().item() for p in model.parameters()):
                    raise ValueError("Optimizer produced nonfinite weights; not recorded as successful consumption")
                # Consumption means an actual segment updated optimizer state.
                # A failure before/during step or log flush never claims completion.
                log_successful_step(stream,rid,start,end,step)
                counts[rid] += 1
                supervised_training_tokens += end-start-1
                max_observed_training_segment=max(max_observed_training_segment,end-start)
                print(f"step {step}: loss={loss.item():.6f}; supervised_tokens={end-start-1}",flush=True)
        model.eval()
        val_sum, val_tokens = 0.0, 0
        chosen = held_chosen
        with torch.no_grad():
            for _,start,end,segment in chosen:
                ids=torch.tensor([segment],dtype=torch.long,device=args.device)
                value=model.next_token_loss(ids,block_tokens=LOSS_BLOCK).item()
                if not math.isfinite(value):
                    raise ValueError("Nonfinite validation loss")
                val_sum += value*(end-start-1)
                val_tokens += end-start-1
        write_json_new(output/"validation.json",{"mean_next_token_loss":val_sum/val_tokens,
            "segments_used":len(chosen),"segments_available":held_total,"supervised_tokens":val_tokens,
            "max_observed_segment_tokens":max(end-start for _,start,end,_ in chosen),
            "test_data_read":False,"learning_verified":False})
        state = {name:t.detach().cpu().contiguous() for name,t in model.state_dict().items()}
        weights = output/"model.safetensors"
        expected_weights=tensor_items_digest(sorted(state.items()),torch)
        save_file(state,str(weights))
        with safe_open(str(weights),framework="pt",device="cpu") as saved:
            observed_weights=tensor_items_digest(((name,saved.get_tensor(name)) for name in sorted(saved.keys())),torch)
        if observed_weights!=expected_weights:
            raise ValueError("Saved tensor bytes differ from the trained candidate")
        resume.save_optimizer(output/"optimizer-state.pt",optimizer,scaler,torch,args.device,
                              prior_optimizer_steps+args.max_steps)
        run.update(status="completed",output_checkpoint_sha256=ledger.sha_file(weights),
            output_tensor_state_sha256=observed_weights,
            actual_training_metrics={"successful_steps":sum(counts.values()),
                "optimizer_steps_total":prior_optimizer_steps+sum(counts.values()),
                "supervised_next_tokens":supervised_training_tokens,
                "max_observed_segment_tokens":max_observed_training_segment},
            consumption={"status":"recorded","log_sha256":ledger.sha_file(log_path),
                         "presentations":[{"record_id":rid,"count":count} for rid,count in sorted(counts.items())]})
        ledger.validate_run(run,manifests,log_path)
        write_json_new(output/"CANDIDATE_NOT_PRODUCTION.json",{"status":"CANDIDATE_NOT_PRODUCTION",
            "training_and_validation_executed":True,"completed_run_record_required":True,
            "learning_verified":False,"training_stage_length_cap":args.max_length,
            "max_observed_training_segment_tokens":max_observed_training_segment,
            "supervised_training_tokens":supervised_training_tokens,
            "configured_max_positions":TARGET_CONTEXT,"phase":"scratch_base_pretraining",
            "test_data_read":False,"output_checkpoint_sha256":run["output_checkpoint_sha256"]})
        # Training completion evidence is immutable; only the following
        # final checksummed resume manifest enables later sessions.
        write_json_new(output/"completed-run.json",run)
        # This final checksummed checkpoint contract enables later sessions.
        write_json_new(output/resume.MANIFEST,resume.completion_manifest(
            output,args.max_length,cursor,cursor+args.max_steps,len(train_index),
            None if parent is None else parent["manifest_sha256"],prior_optimizer_steps+args.max_steps))
        print("RESUME_MANIFEST_SHA256="+ledger.sha_file(output/resume.MANIFEST),flush=True)
    except BaseException:
        # Partial output is never a complete run; keep real events for audit.
        if not (output/resume.MANIFEST).exists():
            try:
                write_json_new(output/"FAILED_OR_PARTIAL.json",{"status":"failed_or_partial","learning_verified":False})
            except OSError:
                pass  # Even if disk fills, absence of completed-run remains decisive.
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles",type=Path,default=Path(__file__).resolve().parents[1]/"configs/scratch_profiles.json")
    parser.add_argument("--profile",choices=("smoke","starter","medium","large"),default="starter")
    parser.add_argument("--max-length",type=int,default=512)
    parser.add_argument("--memory-budget-gib",type=float,default=16.0)
    parser.add_argument("--host-memory-budget-gib",type=float,default=16.0)
    parser.add_argument("--max-corpus-bytes",type=int,default=512*1024**2)
    for field in ("train-data","train-manifest","validation-data","validation-manifest","test-manifest"):
        parser.add_argument("--"+field,type=Path)
    parser.add_argument("--resume-from",type=Path)
    parser.add_argument("--resume-manifest-sha256")
    parser.add_argument("--resume-next-stage",action="store_true")
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--max-steps",type=int)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--code-commit")
    parser.add_argument("--run-id",default="scratch-candidate")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--amp",action="store_true")
    parser.add_argument("--cpu-threads",type=int,default=3)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--optimizer",choices=("adamw","adafactor"),default="adamw")
    parser.add_argument("--learning-rate",type=float,default=1e-4,
                        help="AdamW rate or PyTorch Adafactor maximum relative-step cap")
    parser.add_argument("--validation-max-segments",type=int,default=32)
    args=parser.parse_args(argv)
    try:
        p,curriculum=load_profile(args.profiles,args.profile)
        if not 2<=args.max_length<=p["max_runtime_length"] or (args.profile!="smoke" and args.max_length not in curriculum):
            raise ValueError("Length must be a supported curriculum stage (smoke allows 2–64)")
        if (not math.isfinite(args.memory_budget_gib) or args.memory_budget_gib<=0 or args.max_corpus_bytes<1
                or not math.isfinite(args.host_memory_budget_gib) or args.host_memory_budget_gib<=0):
            raise ValueError("Invalid resource budget")
        audited=audit_inputs(args)
        if (args.resume_from is None)!=(args.resume_manifest_sha256 is None) or (
                args.resume_next_stage and args.resume_from is None):
            raise ValueError("Resume requires both parent directory and trusted external manifest SHA-256")
        parent=None
        if args.resume_from is not None:
            if audited is None:
                raise ValueError("Resume requires original verified train, validation and audit-only test manifests")
            parent=resume.load_parent(args.resume_from,args.resume_manifest_sha256,audited[0],args,p,curriculum)
            if args.output is not None and parent["directory"] in args.output.resolve().parents:
                raise ValueError("New output must be separate from parent checkpoint")
            if not args.resume_next_stage and args.max_steps is not None and parent["requested_cursor"]+args.max_steps>parent["manifest"]["stage_segment_count"]:
                raise ValueError("Additional steps exceed remaining verified parent stage segments")
        estimate=estimate_memory(p,args.max_length,audited[-1] if audited else 0,args.optimizer,args.amp)
        estimate["fits_device_budget"]=estimate["estimated_device_bytes"]<=args.memory_budget_gib*1024**3
        estimate["fits_host_budget"]=estimate["estimated_host_bytes"]<=args.host_memory_budget_gib*1024**3
        print(json.dumps({"mode":"train" if args.train else "dry-run","profile":args.profile,
            "estimate":estimate,"curriculum":curriculum,
            "audit_counts":audited[1]["record_counts"] if audited else None,
            "resume":None if parent is None else {"policy":parent["policy"],"next_segment_cursor":parent["requested_cursor"],
                "parent_manifest_sha256":parent["manifest_sha256"]},
            "test_data_read":False,"model_allocated":False},ensure_ascii=False,indent=2),flush=True)
        if not args.train:
            return 0
        if (args.max_steps is None or args.max_steps<1 or args.output is None or args.output.exists()
                or args.output.is_symlink() or not args.output.parent.is_dir() or not args.code_commit
                or ledger.COMMIT_RE.fullmatch(args.code_commit) is None or not args.run_id.strip()
                or args.cpu_threads<1 or args.validation_max_segments<1 or args.seed<0
                or not math.isfinite(args.learning_rate) or args.learning_rate<=0):
            raise ValueError("Training requires explicit positive steps, fresh output parent/path, full code commit and valid settings")
        if parent is None and args.profile!="smoke" and args.max_length>2048:
            raise ValueError("Initial random-init runs limited to 512/1024/2048; longer stages need verified continuation")
        if not estimate["fits_device_budget"] or not estimate["fits_host_budget"]:
            raise ValueError("Conservative device or host memory estimate exceeds explicit budget")
        run_training(args,p,audited,estimate,parent)
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as error:
        print(f"Scratch run refused or incomplete: {error}",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
