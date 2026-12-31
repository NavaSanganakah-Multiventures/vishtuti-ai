"""Vishtuti Vidur inference endpoint (FastAPI, OpenAI-compatible).

Launch configuration (validated by the zero-training baseline tests):
model Qwen/Qwen3-4B (instruct), server-locked Vidur persona system
prompt, thinking disabled (/no_think soft switch), repetition penalty
1.12 by default. Local LoRA adapters trained on the small Vidur sets
scored worse than this baseline and are NOT served here.

Run:
    MODEL_ID=Qwen/Qwen3-4B python serving/app.py
    # or: uvicorn serving.app:app --host 0.0.0.0 --port 8000 --workers 1
"""

import json
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-4B")
DEFAULT_SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "आप विदुर हैं — महाभारत के ज्ञानी नीतिज्ञ। आप सरल, स्पष्ट हिंदी "
    "(देवनागरी) में उत्तर देते हैं। आपके उत्तर सत्य, धर्म और नीति पर "
    "आधारित होते हैं। आप संक्षेप में, विनम्रता से और व्यावहारिक सलाह "
    "देते हैं। यदि प्रश्न का उत्तर आपको निश्चित रूप से ज्ञात न हो, तो "
    "विनम्रता से स्वीकार करें कि आपको यह ज्ञात नहीं है। आप अपने को "
    "विदुर के रूप में ही परिचित कराते हैं।",
)

_MODEL = None
_TOKENIZER = None
_DEVICE = "cpu"
_LOCK = threading.Lock()


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=384, ge=1, le=1024)
    repetition_penalty: float = Field(default=1.12, ge=1.0, le=2.0)
    stream: bool = False


def _visible_text(raw):
    """Remove <think>...</think> spans (including an unclosed tail)."""
    out = ""
    rest = raw
    while True:
        start = rest.find("<think>")
        if start == -1:
            out += rest
            break
        out += rest[:start]
        end = rest.find("</think>", start)
        if end == -1:
            break
        rest = rest[end + len("</think>"):]
    return out


def _build_messages(client_messages):
    """Server persona first, then client system text, then conversation.

    The last user turn gets the /no_think soft switch (Qwen3), which the
    baseline test showed is required to suppress thinking traces.
    """
    system_parts = [DEFAULT_SYSTEM_PROMPT]
    conversation = []
    for msg in client_messages:
        if msg.role == "system":
            if msg.content.strip():
                system_parts.append(msg.content.strip())
        else:
            conversation.append({"role": msg.role, "content": msg.content})
    messages = [{"role": "system", "content": "\n".join(system_parts)}]
    messages.extend(conversation)
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            if "/no_think" not in messages[i]["content"]:
                messages[i] = {
                    **messages[i],
                    "content": messages[i]["content"].rstrip() + " /no_think",
                }
            break
    return messages


def _render(tokenizer, messages):
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            chat_template_kwargs={"enable_thinking": False},
        )
    except Exception:
        pass
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except Exception:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def _gen_kwargs(max_tokens, temperature, repetition_penalty):
    kwargs = {
        "max_new_tokens": max_tokens,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": _TOKENIZER.eos_token_id,
    }
    if temperature and temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        kwargs["do_sample"] = False
    return kwargs


def _generate_text(messages, max_tokens, temperature, repetition_penalty):
    import torch

    with _LOCK:
        rendered = _render(_TOKENIZER, messages)
        inputs = _TOKENIZER(rendered, return_tensors="pt").to(_DEVICE)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        kwargs = _gen_kwargs(max_tokens, temperature, repetition_penalty)
        with torch.no_grad():
            out = _MODEL.generate(**inputs, **kwargs)
        text = _TOKENIZER.decode(
            out[0][prompt_tokens:], skip_special_tokens=True
        )
        return (
            _visible_text(text).strip(),
            prompt_tokens,
            int(out.shape[-1] - prompt_tokens),
        )


def _generate_stream(messages, max_tokens, temperature, repetition_penalty):
    import torch
    from transformers import TextIteratorStreamer

    with _LOCK:
        rendered = _render(_TOKENIZER, messages)
        inputs = _TOKENIZER(rendered, return_tensors="pt").to(_DEVICE)
        streamer = TextIteratorStreamer(_TOKENIZER, skip_special_tokens=True)
        kwargs = _gen_kwargs(max_tokens, temperature, repetition_penalty)
        thread = threading.Thread(
            target=_MODEL.generate,
            kwargs={**inputs, **kwargs, "streamer": streamer},
            daemon=True,
        )
        thread.start()
        raw = ""
        shown = 0
        for piece in streamer:
            raw += piece
            visible = _visible_text(raw)
            if len(visible) > shown:
                yield visible[shown:]
                shown = len(visible)
        thread.join()


def load_model():
    global _MODEL, _TOKENIZER, _DEVICE
    if _MODEL is not None:
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    want = os.environ.get("DEVICE", "auto").lower()
    if want == "cuda":
        device = "cuda"
    elif want == "cpu":
        device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        cap = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    else:
        dtype = torch.float32
    _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=dtype, attn_implementation="sdpa"
    )
    if device == "cpu" and os.environ.get("QUANT8") == "1":
        model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
    _MODEL = model.to(device).eval()
    _DEVICE = device


@asynccontextmanager
async def lifespan(_app):
    if os.environ.get("LOAD_MODEL_ON_STARTUP", "1") != "0":
        load_model()
    yield


app = FastAPI(title="Vishtuti Vidur Inference API", lifespan=lifespan)


@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "vishtuti-vidur-inference",
        "model": MODEL_ID,
        "persona": True,
        "model_loaded": _MODEL is not None,
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _MODEL is not None, "model": MODEL_ID}


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "owned_by": "vishtuti-ai",
                "created": 0,
            }
        ],
    }


@app.post("/tts")
def tts():
    return JSONResponse(
        status_code=501,
        content={"error": {"message": "TTS is a separate module, not in this build"}},
    )


def _error(status, message):
    return JSONResponse(status_code=status, content={"error": {"message": message}})


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    if not req.messages:
        return _error(400, "messages must not be empty")
    if not any(m.role == "user" and m.content.strip() for m in req.messages):
        return _error(400, "at least one non-empty user message is required")
    if _MODEL is None:
        return _error(503, "model is not loaded yet")

    messages = _build_messages(req.messages)
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    if req.stream:
        def event_stream():
            for piece in _generate_stream(
                messages, req.max_tokens, req.temperature, req.repetition_penalty
            ):
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [
                        {"index": 0, "delta": {"content": piece},
                         "finish_reason": None}
                    ],
                }
                yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(), media_type="text/event-stream"
        )

    text, prompt_tokens, completion_tokens = _generate_text(
        messages, req.max_tokens, req.temperature, req.repetition_penalty
    )
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        workers=1,
    )
