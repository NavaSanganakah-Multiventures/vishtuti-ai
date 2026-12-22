# विष्टुति-प्रज्ञा: data, training और agent workflow

यह architecture बताता है कि कौन सा data किसी model version के training
input में गया, नई सामग्री पहले से मौजूद है या नहीं, और किस उपलब्धि का
वास्तविक प्रमाण है। इसमें repo agent की skills और model का सीखा ज्ञान
अलग हैं। संविधान अभी [समीक्षा हेतु प्रस्ताव](../rules/CONSTITUTION.md) है;
स्वीकृत project rules देखें।

## 1. चरण और प्रमाण

| चरण | अपेक्षित प्रमाण | रोकने की शर्त |
|---|---|---|
| Source registration | स्रोत/edition/page या URL, rights/license, retrieval date, original hash | स्रोत या अधिकार अस्पष्ट |
| Curated dataset | raw/normalized fingerprints, stable IDs, source groups, revision, accepted/rejected counts | गलत संदर्भ, duplicates, conflicting answers |
| Frozen split | immutable dataset manifest/hash; train/validation/test group isolation | एक प्रश्न/सम्बद्ध passage अलग split में |
| Training run | source checkpoint identity/hash, dataset manifest/hash, tokenizer/config, code commit, hyperparameters, environment, run logs | missing provenance, tokenizer loss, invalid context |
| Checkpoint | weights/tokenizer/config hashes, parent lineage, parameter count, status | artifacts/lineage mismatch या unpublished candidate |
| Evaluation | held-out benchmark revision, exact prompt/decoding settings, score, failures, comparison | evaluation data leaked, unreliable output, unsupported claim |
| Release | explicit review, CI, real evaluation and release decision | no promotion of untrained alignment or failed model |

Training exposure का अर्थ है कि example run के input में था; यह अपने आप
उसका ज्ञान, याद या सही उत्तर सिद्ध नहीं करता। “क्या पढ़ाया” के लिए
manifest, “क्या सीखा” के लिए व्यवहार परीक्षण देखें।

## 2. Duplicate control

- Stable source ID और raw hash रखकर identical input पहचानें।
- Versioned normalization के साथ content और question fingerprints रखें।
  Unicode/whitespace normalization के नियम स्पष्ट हों; code indentation
  जैसे अर्थपूर्ण whitespace हटाकर गलत duplicate न बनाएं।
- पहले से teaching ledger में उपलब्ध identical examples दोबारा न जोड़ें।
  संशोधन को नई revision मानें और उसका parent दर्ज करें; पुराने record
  overwrite न करें।
- Near-duplicate candidate स्वयं deletion का प्रमाण नहीं: review करके
  paraphrase, same passage और conflicting answers अलग करें।
- Duplicate guard train/validation/test से पहले लागू करें। समान normalized
  question और source passage को एक group दें। Held-out evaluation को
  training data से, और replay उदाहरणों को “unseen” benchmark से, अलग रखें।
- पुराने ज्ञान की retention हेतु स्पष्ट replay नीति जरूरी है; अनजाने
  duplicate और स्वीकृत नियंत्रित replay अलग दर्ज करें।

## 3. Repo में अभी क्या है

- [Foundation arithmetic](foundation-arithmetic.md): deterministic seed और
  disjoint splits, अभी training/evaluation का आधार है, सीखे ज्ञान का दावा नहीं।
- [Artifact audit](../vishtuti-rules/ARTIFACT-AUDIT-2026-12-22.md): पाँच पुराने
  checkpoints की प्रत्यक्ष metadata/tokenizer जाँच।
- [Tokenizer migration](../tools/TOKENIZER-MIGRATION.md) और
  [embedding alignment](../tools/EMBEDDING-ALIGNMENT.md): अलग स्थानीय,
  UNTRAINED compatibility candidate; production model नहीं।
- [Offline CI](../.github/workflows/offline-tests.yml): regression tests।
  यह नए model की answer quality स्वतः प्रमाणित नहीं करता।
- [Kaggle run notes](../KAGGLE.md): ऐतिहासिक run logs और candidate safeguards।

Local provenance ledger का उद्देश्य dataset versions, source/hash, fingerprint,
explicit split और run lineage record करना है। उपलब्ध वास्तविक repository
interface ही चलाएँ; दस्तावेज़ मात्र ledger implementation नहीं है।

## 4. Tools (वैकल्पिक, अभी स्थापित मानकर न चलें)

| नाम | किस काम में आज़माना है |
|---|---|
| DVC | immutable dataset/model version tracking; R2 artifact store के साथ |
| DataTrove | बड़े corpus की duplicate/quality pipelines |
| MLflow | runs, metrics और experiment lineage |

इनका उपयोग तभी करें जब local सरल manifest पर्याप्त न हो; वर्तमान
repo में tool उपलब्धता, license, dependency और खर्च जाँचें। किसी बाहरी
tool, paid GPU, storage upload या dataset download को CI/skills में
अपने आप शुरू न करें। GitHub Actions में offline checks, deterministic
data/split checks और manifest validation चलें; भारी model training अलग
समीक्षित run है।

## 5. Repo-side agent skills

- [Data curator](../.github/skills/vishtuti-data-curator/SKILL.md):
  स्रोत, quality, duplicates, split और manifests।
- [Checkpoint auditor](../.github/skills/vishtuti-checkpoint-auditor/SKILL.md):
  tokenizer/weights/config/lineage और वास्तविक tests।
- [Review gate](../.github/skills/vishtuti-review-gate/SKILL.md):
  PR, regression, CI/review और प्रमाण की जाँच।

ये repository में लिखे agents के कार्य-निर्देश हैं। समर्थित agent इन्हें
पढ़कर workflow चला सकता है; इन्हें model weights में डालना या agent को
बाहरी सेवा/merge/training permission देना अपने आप नहीं होता। कोई third-party
skill download आवश्यक नहीं।
