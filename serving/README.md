# Vishtuti Vidur Inference Endpoint

OpenAI-compatible chat API serving the launch configuration validated by
the zero-training baseline tests: **Qwen/Qwen3-4B (instruct) + locked
Vidur persona system prompt, thinking disabled, repetition penalty 1.12**.
Trained LoRA adapters scored worse than this baseline on smoke tests and
are not served.

## GPU launch (recommended)

```bash
python -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r serving/requirements.txt

MODEL_ID=Qwen/Qwen3-4B \
  python serving/app.py
# listens on 0.0.0.0:8000 (HOST/PORT env, workers=1 per deployment rules)
```

## CPU VPS launch (deployment-rules INT8 mode)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r serving/requirements.txt

MODEL_ID=Qwen/Qwen3-4B DEVICE=cpu QUANT8=1 \
  python serving/app.py
```

4B on CPU is slow (a few tokens/sec); prefer a GPU host for real use.

## Smoke call

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-4B","messages":[{"role":"user","content":"नमस्ते, आप कौन हैं?"}],"temperature":0.7,"max_tokens":384}'
```

## Configuration

| Env | Default | Meaning |
|-----|---------|---------|
| `MODEL_ID` | `Qwen/Qwen3-4B` | served model |
| `SYSTEM_PROMPT` | Vidur persona (in `app.py`) | server-locked system prompt; client system text is appended after it |
| `DEVICE` | `auto` | `cuda` / `cpu` / `auto` |
| `QUANT8` | unset | `1` = dynamic INT8 on CPU |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | bind address |
| `LOAD_MODEL_ON_STARTUP` | `1` | set `0` for tests with a stubbed generator |

Generation defaults per request: `temperature=0.7`, `max_tokens=384`,
`repetition_penalty=1.12`, thinking always disabled (`/no_think`), think
spans stripped from output. Streaming (`"stream": true`) is supported.

## Endpoints

- `GET /` — service status
- `GET /health` — model-loaded check
- `GET /v1/models` — served model id
- `POST /v1/chat/completions` — chat (OpenAI-compatible)
- `POST /tts` — 501 placeholder (TTS is a separate module per deployment rules)
