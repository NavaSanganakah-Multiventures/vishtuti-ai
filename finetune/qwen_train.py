"""Qwen3 LoRA fine-tune kernel (runs on Kaggle GPU).

The Vidur SFT payload (train/eval message lists + sha256) is embedded by
finetune/prepare_kernel.py at packaging time. Training: single-turn
system-less chat, prompt tokens masked, loss on the assistant answer + EOS.
Output: adapter dir + reports, zipped into the Kaggle working output.
This is a candidate run only; nothing is published or promoted here.
"""

import base64
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

EMBEDDED_PAYLOAD_B64 = "__EMBEDDED_PAYLOAD_B64__"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
MAX_LEN = 1024
EPOCHS = 3
LEARNING_RATE = 1e-4


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(*args):
    print(*args, flush=True)


def canonical_sha256(items):
    lines = "".join(
        json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items
    )
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def chat_ids(tokenizer, msgs, generation=False):
    """Token ids for chat messages across transformers versions.

    Newer transformers return a BatchEncoding dict from
    apply_chat_template(tokenize=True) by default; older ones return a
    plain list. Handle both, and always return plain Python ints.
    """
    try:
        out = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=generation,
            return_dict=False,
        )
    except TypeError:
        out = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=generation
        )
    ids = out["input_ids"] if isinstance(out, dict) else out
    return [int(x) for x in ids]


def ensure_deps(quantize=False):
    # Kaggle image ships torchao 0.10.0; current peft raises ImportError when
    # creating LoRA modules if torchao is present but < 0.16. We do not use
    # torchao quantization, so remove it (ephemeral kernel env only).
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
            capture_output=True, check=False, timeout=120,
        )
    except Exception:
        pass
    if quantize:
        # Kaggle image may lack bitsandbytes (4-bit path needs >=0.46.1).
        # Install if missing/old; main() falls back to fp16 LoRA if it fails.
        try:
            from importlib import metadata as _md

            _v = [
                int(x) for x in _md.version("bitsandbytes").split(".")[:3]
                if x.isdigit()
            ]
            _ok = tuple(_v) >= (0, 46, 1)
        except Exception:
            _ok = False
        if not _ok:
            log("installing bitsandbytes>=0.46.1 for Kaggle image ...")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q",
                 "bitsandbytes>=0.46.1"],
                check=False, timeout=600,
            )
    try:
        import accelerate  # noqa: F401
        import peft  # noqa: F401
        import transformers

        def vtup(v):
            parts = []
            for tok in v.split(".")[:3]:
                digits = "".join(c for c in tok if c.isdigit())
                parts.append(int(digits) if digits else 0)
            return tuple(parts)

        if vtup(transformers.__version__) >= (4, 51, 0):
            return
    except ImportError:
        pass
    log("installing transformers/peft/accelerate for Kaggle image ...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q",
         "transformers>=4.51", "peft", "accelerate"]
    )


def main():
    started = time.time()
    payload = json.loads(gzip.decompress(base64.b64decode(EMBEDDED_PAYLOAD_B64)))
    ensure_deps(bool(payload.get("quantize_4bit")))
    import torch
    from datasets import Dataset
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (set enable_gpu in kernel metadata)")
    base_model = payload["base_model"]
    train_items = payload["train"]
    eval_items = payload["eval"]
    actual_sha = canonical_sha256(train_items + eval_items)
    if actual_sha != payload["dataset_sha256"]:
        raise RuntimeError(
            f"embedded dataset sha mismatch: {actual_sha} != {payload['dataset_sha256']}"
        )
    log(f"base={base_model} train={len(train_items)} eval={len(eval_items)} "
        f"dataset_sha256={actual_sha[:16]}...")
    quantize = bool(payload.get("quantize_4bit"))
    is_big = "4B" in base_model.split("/")[-1]
    learning_rate = 1e-4 if quantize else 5e-5
    epochs_used = 5 if quantize else EPOCHS
    train_bs = 2 if quantize else (1 if is_big else 4)
    grad_accum = 8 if quantize else (16 if is_big else 4)
    max_len = 256 if is_big else MAX_LEN
    log(f"quantize_4bit={quantize} lr={learning_rate} bs={train_bs}x{grad_accum}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    skipped = 0

    def encode(item):
        nonlocal skipped
        msgs = item["messages"]
        prompt_ids = chat_ids(tokenizer, msgs[:1], generation=True)
        full_ids = chat_ids(tokenizer, msgs)
        if full_ids[-1] != tokenizer.eos_token_id:
            full_ids.append(tokenizer.eos_token_id)
        if len(full_ids) > max_len or len(prompt_ids) >= len(full_ids):
            skipped += 1
            return None
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        return {
            "input_ids": full_ids,
            "labels": labels,
            "attention_mask": [1] * len(full_ids),
        }

    def to_ds(items):
        rows = [r for r in (encode(x) for x in items) if r is not None]
        return Dataset.from_list(rows) if rows else None

    train_ds = to_ds(train_items)
    eval_ds = to_ds(eval_items)
    if train_ds is None or len(train_ds) == 0:
        raise RuntimeError("no usable training rows after tokenization")
    log(f"tokenized train={len(train_ds)} eval={len(eval_ds) if eval_ds else 0} "
        f"skipped={skipped}")

    cap = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    log(f"gpu={torch.cuda.get_device_name(0)} capability={cap} dtype={dtype}")
    if quantize:
        try:
            import bitsandbytes  # noqa: F401
            from importlib import metadata as _md2

            _parts = [
                int(x) for x in _md2.version("bitsandbytes").split(".")[:3]
                if x.isdigit()
            ]
            if tuple(_parts) < (0, 46, 1):
                raise ImportError(f"bitsandbytes {_parts} < 0.46.1")
        except Exception as exc:
            log(f"bitsandbytes unavailable ({exc}); falling back to fp16 LoRA")
            quantize = False
    if quantize:
        from transformers import BitsAndBytesConfig

        qconfig = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=qconfig,
            attn_implementation="sdpa",
        )
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=dtype, attn_implementation="sdpa"
        )
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model.enable_input_require_grads()
    log(f"cuda_allocated_after_peft_gb={torch.cuda.memory_allocated() / 2**30:.2f}")

    pad_id = tokenizer.pad_token_id

    class Collator:
        def __call__(self, feats):
            maxlen = max(len(f["input_ids"]) for f in feats)
            input_ids, labels, attn = [], [], []
            for f in feats:
                n = len(f["input_ids"])
                p = maxlen - n
                input_ids.append(list(f["input_ids"]) + [pad_id] * p)
                labels.append(list(f["labels"]) + [-100] * p)
                attn.append(list(f["attention_mask"]) + [0] * p)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
            }

    work = os.getcwd()
    args = TrainingArguments(
        output_dir=os.path.join(work, "qwen-trainer-out"),
        per_device_train_batch_size=train_bs,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs_used,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=42,
        data_seed=42,
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        optim="adamw_torch",
        weight_decay=0.0,
        max_grad_norm=1.0,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=Collator(),
    )
    log(f"grad_ckpt_model={getattr(model, 'is_gradient_checkpointing', None)} "
        f"args={args.gradient_checkpointing} "
        f"cuda_allocated_gb={torch.cuda.memory_allocated() / 2**30:.2f}")
    result = trainer.train()
    eval_metrics = {}
    if eval_ds is not None and len(eval_ds) > 0:
        eval_metrics = trainer.evaluate()
    log(f"train_result={result.metrics}")
    log(f"eval_metrics={eval_metrics}")

    slug = base_model.split("/")[-1].lower()
    out_name = f"{slug}-lora-vidur-v2"
    out_dir = os.path.join(work, out_name)
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    # Smoke generation (diagnostic only, not a release gate).
    prompts = [
        "नमस्ते, आप कौन हैं?",
        "कर्मयोग क्या है? संक्षेप में बताइए।",
        "विदुर कौन थे?",
        "धर्म का अर्थ क्या है?",
    ]
    smoke = []
    model.eval()
    torch.manual_seed(42)
    for prompt in prompts:
        _msgs = [{"role": "user", "content": prompt.rstrip() + " /no_think"}]
        _ids = chat_ids(tokenizer, _msgs, generation=True)
        input_ids = torch.tensor([_ids]).to("cuda")
        with torch.no_grad():
            gen = model.generate(
                input_ids=input_ids,
                max_new_tokens=320,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.12,
                pad_token_id=pad_id,
            )
        _raw = tokenizer.decode(
            gen[0][input_ids.shape[-1]:], skip_special_tokens=True
        )
        _ans = _raw
        while "<think>" in _ans:
            _pre, _rest = _ans.split("<think>", 1)
            _ans = _pre + (_rest.split("</think>", 1)[1] if "</think>" in _rest else "")
        smoke.append({"prompt": prompt, "answer": _ans.strip()})

    final_loss = None
    for entry in reversed(trainer.state.log_history):
        if "loss" in entry:
            final_loss = entry["loss"]
            break

    meta = {
        "schema": "vishtuti-qwen-lora-run-v1",
        "base_model": base_model,
        "dataset_sha256": actual_sha,
        "train_count": len(train_items),
        "eval_count": len(eval_items),
        "tokenized_skipped": skipped,
        "epochs": epochs_used,
        "learning_rate": learning_rate,
        "quantize_4bit": quantize,
        "max_len": max_len,
        "final_train_loss": final_loss,
        "eval_loss": eval_metrics.get("eval_loss"),
        "global_steps": trainer.state.global_step,
        "ended_at": utcnow(),
        "elapsed_seconds": round(time.time() - started, 1),
        "production_approved": False,
        "status": "candidate_not_promoted",
    }
    with open(os.path.join(out_dir, "training_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, sort_keys=True)
    with open(os.path.join(out_dir, "eval_report.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"eval_metrics": eval_metrics, "smoke_answers": smoke},
            f, ensure_ascii=False, indent=2, sort_keys=True,
        )

    zip_base = os.path.join(work, out_name)
    zip_path = shutil.make_archive(zip_base, "zip", root_dir=work, base_dir=out_name)
    log(f"OUTPUT_ZIP {zip_path} sha256={sha256_file(zip_path)} "
        f"size={os.path.getsize(zip_path)}")
    log(f"METADATA {json.dumps(meta, ensure_ascii=False, sort_keys=True)}")


if __name__ == "__main__":
    main()
