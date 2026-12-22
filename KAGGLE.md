# Kaggle Setup — Vishtuti V6 Training

Kaggle CLI से training kernel manage करने की पूरी जानकारी।
Local machine = यह device (Termux environment), training = Kaggle GPU पर।

## 1. Local setup (एक बार हो चुका है)

```bash
pip install pyyaml                     # Termux/Android पर kaggle 2.2.6 के लिए ज़रूरी
pip install --only-binary :all: "kaggle==2.2.6"
kaggle --version                       # Kaggle CLI 2.2.6
```

- Latest `pip install kaggle` Android/Python 3.14 पर Rust-build dependency
  (`rpds-py`) से fail होता है, इसलिए version `2.2.6` pin किया गया है।
  2.2.5+ में `kernels push --no-run` उपलब्ध है।
- Auth: token फ़ाइल `~/.kaggle/access_token` में है (permissions 600) —
  यह फ़ाइल repo में **कभी** नहीं जाती। Username: `navasanganakah`
  (CLI `~/.kaggle/access_token_cache.json` में cache रखता है)।

> ⚠️ **सुरक्षा:** पुराना token पहले `vishtuti-v6.0-training.py` में
> hardcoded commit हो चुका है (git history में है)। नया commit उसे
> हटा देगा, लेकिन history से नहीं मिटेगा — इसलिए
> <https://www.kaggle.com/settings/api> से **नया token बनाकर पुराना
> revoke कर दें**, फिर नया token `~/.kaggle/access_token` में डालें।

## 2. Kaggle Secrets (R2 keys) — CLI से नहीं बनते

Kaggle website पर kernel → **Add-ons → Secrets** में ये labels पहले से होने चाहिए:

| Label | मान कहाँ से |
|---|---|
| `R2_ACCESS_KEY` | Cloudflare R2 Access Key ID |
| `R2_SECRET_KEY` | Cloudflare R2 Secret Access Key |
| `R2_ACCOUNT_ID` | Cloudflare Account ID |

Script इन्हें `UserSecretsClient` से पढ़ती है; न मिलें तो env vars
`R2_ACCESS_KEY` आदि fallback हैं।

> ⚠️ **प्रमाणित सीख (2026-12-22, version 2 और 4 runs):** secrets
> CLI से किसी भी तरह attach नहीं होते —
> `kagglesdk` के `ApiSaveKernelRequest` में secret का कोई field ही
> नहीं है (source में verify किया)। UI में attach करने के बाद भी
> CLI re-push (version 4) attachment नहीं रखता — logs में फिर
> `R2 Secrets नहीं मिले` आया, public URL fallback 403 था, और
> fail-fast से run रुक गया (training नहीं चली)।
> **समाधान (एकमात्र रास्ता):** kernel को Kaggle UI में खोलें →
> Add-ons → Secrets में तीनों labels ON रखें → Accelerator
> GPU T4×2 + Internet ON confirm करें → **Save Version & Run**
> दबाएँ। उसी UI से बनी version में secrets जाते हैं।
> Run के status/logs CLI से monitor होते हैं:
> `kaggle kernels status/logs navasanganakah/vishtuti-v6-training`

## 3. Kernel

| बात | मान |
|---|---|
| Slug | `navasanganakah/vishtuti-v6-training` |
| Metadata | `kaggle/kernel-metadata.json` |
| Code | `../vishtuti-v6.0-training.py` (repo root — एक ही source) |
| Type | script, private, GPU `NvidiaTeslaT4` (T4×2), Internet ON |

## 4. Commands

```bash
# पहला कदम: बिना चलाए save (Quick Save के बराबर) — जाँच के लिए
kaggle kernels push -p kaggle/ --no-run

# असली training run (GPU T4×2)
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# Status / logs देखना
kaggle kernels status navasanganakah/vishtuti-v6-training
kaggle kernels logs navasanganakah/vishtuti-v6-training

# Output (ज़िप आदि) download करना
kaggle kernels output navasanganakah/vishtuti-v6-training -p ./kaggle-output

# अपनी kernels list
kaggle kernels list -m
```

## 5. Script में Kaggle के लिए सुधार (vs पुराना version)

1. Hardcoded Kaggle token हटाया — अब कोई key/token कोड में नहीं।
2. `qa_pairs` पहले कभी load नहीं होता था (NameError) — अब
   `qa_pairs.json` + `vidur_niti_auto_qa.jsonl` दोनों load होते हैं।
3. `sudo apt-get` + rclone की जगह **boto3** से R2 (Cloudflare S3) —
   कोई system package install नहीं।
4. `pip install torch...` हटाया — Kaggle image में पहले से है;
   सिर्फ़ `boto3` न हो तो वही install होता है।
5. Generation parsing fix: पहले पूरी sequence (prompt + generated)
   decode होती थी, इसलिए prompt का `QUESTION:` format-example ही
   parse हो जाता था। अब सिर्फ़ generated हिस्सा decode होता है।
6. `CUDA_VISIBLE_DEVICES=0` — single GPU (DP समस्याओं से बचाव)।
7. Model path: `models/vishtuti-v2.1-pure/vishtuti-v2.1-pure.zip`
   (R2-STRUCTURE.md) पहले, पुराना path fallback, फिर public URL।
8. Output zip `shutil.make_archive` से, upload
   `models/vishtuti-v6.0-pure/vishtuti-v6.0-pure.zip` पर।

Training नियम वही रहते हैं जो `vishtuti-rules/` में हैं:
1 Epoch, LR 2e-5, 12 layers बिना नकल, ByteLevel decoder,
अंत में 8 प्रश्नों का परीक्षण — कोई fail हो तो model live न करें।

## 6. Run Log

### Version 5 — UI से run, 2026-12-22 (COMPLETE, परीक्षण FAIL)

- Secrets UI-attached version में मिले ✅ — R2 list दिखी। असली keys:
  model = `vishtuti-v2.1-pure/vishtuti-v2.1-pure.zip` (canonical
  `models/...` path 404 था, दूसरा candidate काम किया);
  data = `vidur-niti-clean/`, `vidur-niti-ocr/`, `vidur-niti-qa/`,
  `datasets/vidur_niti_auto_qa.jsonl` — सब मिले।
  नोट: bucket में `datasets_v1/01_vidur_niti_sft.jsonl` और
  `models/vishtuti-v5.0-pure/` भी मौजूद हैं (इस run में उपयोग नहीं)।
- Data counts: text 3 फ़ाइले (199k + 200k + 87k अक्षर) → 50 chunks
  साफ़ हुए; text-Q&A सिर्फ़ **8/50** parse हुए;
  qa_pairs 132 load हुए लेकिन cleaned सिर्फ़ **32** रहे
  (संभावना: `qa_pairs.json` के 100 pairs की keys हमारी pick-list
  में नहीं — अगली बार keys print करके debug करना होगा)।
- कुल training उदाहरण: **49** (9 replay + 8 + 32), 1 Epoch, 7 steps,
  loss 1.372 → 1.284, runtime ~34s।
- Output: zip 417 MB → R2 `models/vishtuti-v6.0-pure/vishtuti-v6.0-pure.zip` ✅;
  साफ़ text → R2 `datasets/vidur_niti_ai_cleaned.txt` ✅।
- **8-प्रश्न परीक्षण: 2 पूर्ण pass** (संधि ✅, कर्मयोग ✅),
  1 partial (चारों वेद — सूची 3 पर कट गई), बाक़ी 5 fail
  (नमस्ते/पहचान में गड़बड़ व repetition, चाणक्य 3-प्रश्न कचरा,
  Python-बग loop, विदुर 6 दोष कचरा)।
- **निर्णय (नियमों के अनुसार): v6.0 को LIVE नहीं करना।**
  उत्पादन मॉडल `vishtuti-v2.1-pure` ही रहेगा। v6 zip R2 पर
  प्रयोग के रूप में रहेगा। मुख्य कारण: training data बहुत कम
  (49 उदाहरण) + ऊपर के दो data-loss बिंदु।

### Version 7 (v6.1) — UI से run, 2026-12-22 (COMPLETE, परीक्षण 0/8 FAIL)

Data-fix लागू हुए और logs में confirm हुए: SFT keys
`source/question/think/answer` — **89 records → 89 pairs**;
pretrain txt (199,870 अक्षर) जुड़ा, कुल 857 chunks में से 50 फैलाकर;
passage-guard ने 100 Alpaca tasks गिनती के साथ skip किए;
text-Q&A regex से भी सिर्फ़ **9/50** parse हुए।
कुल उदाहरण **139** (9 replay + 9 text-Q&A + 32 auto-Q&A + 89 SFT),
loss 1.339 → 1.038, zip → R2 `models/vishtuti-v6.1-pure/` ✅।

**फिर भी 8-प्रश्न परीक्षण 0/8** — हर जवाब repetition-loop कचरा
(नमस्ते, पहचान, संधि, कर्मयोग, चाणक्य, Python, वेद, विदुर — सब)।
यह v6.0 (2/8) से भी बदतर है।

**सीख:** समस्या data की *मात्रा* नहीं, *गुणवत्ता* है। datasets_v1
SFT templates घिसे हुए/weak हैं; 139 weak उदाहरणों पर full-FT ने
base `v2.1-pure` को और बिगाड़ दिया। ज़्यादा data ≠ बेहतर model —
curated, विविध, स्वच्छ data ही चलेगा, या base बदलकर पहले
उसकी असली क्षमता मापनी होगी। **v6.1 भी LIVE नहीं होगा**;
उत्पादन हमेशा `vishtuti-v2.1-pure`।


## 7. v6.2 candidate — proposed correction (not trained or released)

The legacy filename `vishtuti-v6.0-training.py` remains the Kaggle entry
point; its next experiment is named `vishtuti-v6.2-candidate`, not v6.0/v6.1.
The historical run log above is unchanged.

- Training and inference build the same single-turn system/user/assistant
  prompt. The saved tokenizer includes the matching generation chat template.
  It deliberately rejects unsupported multi-turn inputs. The student template
  is not the teacher template, and this change does not prove the format of
  already published v2.1/v5/v6 checkpoints.
- Prompt/padding tokens are masked; the entire answer, END marker and EOS are
  supervised. Samples that cannot fit the real model context are skipped, not
  silently truncated. Exact encode/decode roundtrip is mandatory for the
  prompt and answer, so dropped characters (including code syntax) are rejected;
  the candidate reports separate rejection counts. Its saved tokenizer limit is
  the actual model context rather than the unlimited tokenizer sentinel.
  Legacy tokenizer-side truncation is disabled before exact context checks,
  both for training and smoke inference.
  No context expansion or layer copying is performed.
- Exact normalized question-answer duplicates are removed. Normalized question
  groups are split deterministically into training and held-out rows. Both
  partitions must contain distinct usable source question groups, with exact
  replay duplicates not counted as new source data; otherwise training stops.
  Source row counts are included in the evaluation report. The
  reported held-out loss is a diagnostic, not a capability score; paraphrases,
  shared passages and pretraining overlap may still exist.
- The eight familiar smoke questions include training/replay examples, so they
  are **not** an independent held-out correctness benchmark. A smoke prompt
  failing exact token roundtrip is recorded as incompatible, not fed to the model.
  Inspect the
  candidate's answers separately before any release.
- The candidate archive, held-out `evaluation.json` and `smoke_answers.json`
  remain in Kaggle output for review. Contrary to older experimental upload
  behaviour, the candidate script does **not** write to R2 automatically;
  the production checkpoint and historical versions remain untouched.
  Review real outputs and approve a separate publication step first.
- Run `python -m unittest discover -s tests -v` offline. The tests exercise
  the actual source helpers with a toy tokenizer, not actual model weights.
  The real tokenizer checks its own template against the canonical training
  prompt before any future candidate training.

No GPU run, model quality result or R2 publication is implied by these code
changes.
