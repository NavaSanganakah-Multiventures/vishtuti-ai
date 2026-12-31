# Part33 candidate — generation quality test (2026-12-24)

Kernel: `nasven/vishtuti-gen-test` v1 (COMPLETE)। Candidate:
Part33 resume manifest `3578ca05...` (512+1024 epochs complete)।
Script: `kaggle-gen/gen_test.py` (pinned `scratch_model.py` hash-verified)।
कोई training नहीं — सिर्फ़ inference, greedy 100 tokens + 1 sampled।

## Fertility (नया tokenizer, इसी corpus से trained)

| भाषा | Old tokenizer | New tokenizer |
|---|---|---|
| Hindi | 0.88 char/token | **1.48** |
| Sanskrit | 0.88 | **1.61** |
| English | 4.31 | 4.31 |

सुधार स्पष्ट है पर Hindi अभी भी English से ~3x पीछे — 18 MB corpus
पर trained 32k BPE में Devanagari merges सीमित हैं। Roundtrip तीनों
भाषाओं में exact।

## Generation नमूने (verbatim सार)

- hi-policy (greedy): `विदुर नीति के अनुसार मनुष्य को हमेशार्रार्यार्यार्या...` — loop
- hi-question (greedy): `तुम कौन हो...? की की की की...` — loop
- sa-grammar (greedy): `...मेल को की ही की की की...` — loop
- en-fact / en-science / code (greedy): `the the the the...` — loop
- hi-policy (sampled, temp 0.8): `हमेशा के किशार से मुविने के लियानाने...` —
  Devanagari अक्षर-क्रम सही, अर्थहीन

## निष्कर्ष

- Loss घटा (7.53 → 3.66 validation) और tokenizer सुधरा, पर
  **generation गुणवत्ता अभी usable नहीं है** — सातों prompts पर
  greedy repetition-loop, sampled में भी अर्थहीन Hindi।
- यह 100M model पर ~9M supervised tokens के बाद अपेक्षित है:
  bottleneck अब **data scale** है, pipeline नहीं। 18 MB corpus से
  भाषा नहीं बनती — 10–100x ज़्यादा tokens चाहिए होंगे।
- Candidate `completed_candidate_not_promoted` ही रहेगा;
  production पर नहीं जाएगा। पुराना `v2.1-pure` ही production है।

## आगे के रास्ते (निर्णय बाक़ी)

1. Corpus विस्तार: Sangraha के और shards लेकर corpus-v2
   (trainer cap train ≤64 MiB तक) — फिर नई lineage/run पर training।
   मौजूदा lineage का corpus resume-contract से बँधा है, इसलिए
   विस्तार संभवतः नई dataset version/lineage माँगेगा।
2. Curriculum जारी: 2048 stage (memory estimate 2.64 GiB, fit) —
   मौजूदा corpus पर ज़्यादा epochs से सीमित लाभ (validation plateau)।
3. दोनों का क्रम: पहले generation-capable scale का corpus,
   फिर stages — pipeline अब proven है, हर part ~15–30 मिनट में चलता है।

## Corpus-v2 Part16 पर पुनः परीक्षण (2026-12-24)

Kernel `nasven/vishtuti-gen-test` v2 (Part16 candidate mount करके):

- Fertility: Hindi 1.48, Sanskrit 1.61, English 4.31 char/token —
  वाक्य-स्तर पर v1 tokenizer जैसा ही (शब्द-स्तर पर सुधार देखा गया था)।
- Greedy generation सभी prompts पर repetition-loop
  (`की की की...`, `the the the...`) — v1 candidate जैसा ही pattern।
- Sampled Hindi: Devanagari-क्रम सही दिशा में, अर्थहीन।

निष्कर्ष अपरिवर्तित: ~3.5M supervised tokens (v2, 8000 steps) पर
100M base अभी language नहीं बना है। Loss घट रहा है (validation
7.41 → 3.88, Parts 1–16) — training जारी रखने का औचित्य है,
पर generation usable होने के लिए epoch/stages पूरे होने तक
और tokens लगेंगे। Candidate `not promoted` ही रहेगा।

## Corpus-v2 Part96 (1024-epoch complete) पर परीक्षण (2026-12-26)

Kernel `nasven/vishtuti-gen-test` v5:

- Greedy generation सभी prompts पर repetition-loop
  (`के साथ के साथ...`, `the the the...`) — कोई मापने योग्य सुधार नहीं।
- Sampled hi-policy: `हमेशा है।` पर EOS — छोटा सार्थक टुकड़ा,
  पर अर्थ-निरंतरता नहीं बनती।

दोनों epochs (512+1024) के बाद भी generation usable नहीं है;
validation loss 7.41 → 3.275 घटा है पर output गुणवत्ता tokens की
कमी से सीमित है। Candidate `not promoted` ही रहेगा।

## Corpus-v3 Part9 पर परीक्षण (2026-12-28)

Kernel `nasven/vishtuti-gen-test` v6 (Part9 candidate, 4500 steps):

- Greedy generation सभी prompts पर repetition-loop
  (`के के के...`, `the the the...`, `,,,,...`) — कोई मापने योग्य
  सुधार नहीं; sampled Hindi अक्षर-क्रम सही दिशा में, अर्थहीन।
- Validation 7.59 → 4.26 (Parts 1–9) घटा है, पर ~2M supervised
  tokens पर 100M base से usable generation की अपेक्षा नहीं बनती।

निष्कर्ष अपरिवर्तित: generation usable होने के लिए corpus tokens
का एक-दो orders-of-magnitude ज़्यादा होना आवश्यक है। Training
curriculum के अनुसार जारी है; candidate `not promoted` ही रहेगा।

## Corpus-v3 Part25 पर परीक्षण (2026-12-28)

Kernel `nasven/vishtuti-gen-test` v8 (Part25 candidate, 12500 steps):

- Greedy generation सभी prompts पर repetition-loop
  (`के के...`, `की की...`, `the the...`) — Part17 जैसा ही pattern,
  कोई मापने योग्य सुधार नहीं (8000 steps ज़्यादा होने के बावजूद)।
- Sampled hi-policy: `हमेशार सुलाधा विकियिभार्थित्त्त्रेद्यानादे...` —
  Devanagari अक्षर-क्रम विविध हुआ, अर्थहीन।
- Fertility अपरिवर्तित: Hindi 1.48, Sanskrit 1.61, English 4.31।

Validation 7.59 → 3.87 (Parts 1–25) घटा है (~4.7M supervised
tokens), पर **generation अभी usable नहीं** — bottleneck data
scale/tokenizer fertility है, pipeline नहीं। Candidate `not promoted`
ही रहेगा; production `v2.1-pure` ही है।

## Corpus-v2 Part40 पर पुनः परीक्षण (2026-12-25)

Kernel `nasven/vishtuti-gen-test` v3 (Part40 candidate):

- Fertility अपरिवर्तित: Hindi 1.48, Sanskrit 1.61, English 4.31।
- Greedy generation सभी prompts पर repetition-loop
  (`की की की...`, `the the the...`) — Part16 जैसा ही pattern।
- Sampled Hindi: Devanagari क्रम विविध हुआ, अर्थ फिर भी नहीं।

Validation 3.88 (Part16) → 3.58 (Part40) घटा है, पर generation
quality में मापने योग्य सुधार नहीं दिखा। ~8.8M supervised tokens
(v2 cumulative) भी 100M base के लिए भाषा बनाने हेतु अपर्याप्त हैं —
corpus scale (64 MiB cap से आगे streaming design) या बहुत ज़्यादा
epochs लगेंगे। Candidate `not promoted` ही रहेगा; training
curriculum के अनुसार जारी है।

## Corpus-v2 Part61 (512-epoch complete) पर पुनः परीक्षण (2026-12-25)

Kernel `nasven/vishtuti-gen-test` v4 (Part61 candidate mount):

- Fertility अपरिवर्तित (Hindi 1.48 char/token) — tokenizer वही है।
- Greedy generation सभी prompts पर repetition-loop
  (`की की की...`, `the the the...`) — Part16/40 जैसा ही pattern,
  हालांकि Hindi fragments पहले से अधिक शब्द-जैसे (`किया किया`,
  `के लिए के लिए`)।
- Sampled hi-policy: `हमेशा थी।` पर EOS — पहला छोटा सार्थक वाक्यांश,
  पर अर्थ-निरंतरता अभी नहीं बनती।

निष्कर्ष: validation 7.41 → 3.456 (512-epoch) घटा और sampled
output में सूक्ष्म सुधार है, पर **generation अभी usable नहीं**।
Candidate `not promoted` रहेगा। अगला चरण curriculum का 1024
stage है; generation usable होने के लिए और tokens (1024 epoch
तथा संभवतः बड़ा corpus) लगेंगे।

## Corpus-v3 Part17 पर परीक्षण (2026-12-28)

Kernel `nasven/vishtuti-gen-test` v7 (Part17 candidate, 8500 steps):

- Greedy generation सभी prompts पर repetition-loop
  (`के के के...`, `की की की...`, `the the the...`) — Part9 जैसा
  ही pattern, कोई मापने योग्य सुधार नहीं।
- Sampled hi-policy: `हमेशावास्रिक्यात्पा हुधासादिहें` — शब्द-जैसे
  टुकड़े पर अर्थहीन; अर्थ-निरंतरता नहीं बनती।
- Fertility अपरिवर्तित: Hindi 1.48, Sanskrit 1.61, English 4.31।

Validation 7.59 → 4.00 (Parts 1–17) घटा है (हाल के parts में
~0.03–0.04/part), पर ~3.7M supervised tokens पर भी generation
usable नहीं है। निष्कर्ष अपरिवर्तित: bottleneck data scale है;
candidate `not promoted` ही रहेगा, production `v2.1-pure` है।

## Corpus-v3 Part33 पर परीक्षण (2026-12-28)

Kernel `nasven/vishtuti-gen-test` v9 (Part33 candidate, 16500 steps):

- Greedy generation सभी prompts पर repetition-loop
  (`के के...`, `की की...`, `the the...`) — Part25 जैसा ही pattern,
  16,500 steps के बावजूद कोई मापने योग्य सुधार नहीं।
- Sampled hi-policy: `हमेशार्पात्य के रा देशों के किए जा जा...` —
  Devanagari टुकड़े विविध हुए, अर्थहीन।
- Fertility अपरिवर्तित: Hindi 1.48, Sanskrit 1.61, English 4.31।

Validation 7.59 → 3.78 (Parts 1–33) घटा है (~7.6M supervised tokens),
पर **generation अभी usable नहीं** — bottleneck data scale/tokenizer
fertility है, pipeline नहीं। Candidate `not promoted` ही रहेगा।

## Corpus-v3 Part113 पर परीक्षण (2026-12-31)

Kernel `nasven/vishtuti-gen-test` v10 (Part113 candidate, 56500 steps,
~24.9M supervised tokens ≈ 2.49 करोड़):

- **पहला बड़ा सुधार:** Hindi greedy अब व्याकरण-संगत वाक्य बनाता है —
  hi-policy: `...हमेशा न्ति केवल के साथ ही साथ ही होती है।` (Part33 के
  अक्षर-loops के विपरीत पूर्ण वाक्य, हालाँकि आगे `साथ ही` loop);
  hi-fact: `...प्राप्ति के लिए प्राप्त होती है।` (सार्थक continuation);
  hi-question/sa-grammar में अभी भी loops (`होती होती...`, `से से...`)।
- English greedy: `the first of the first...` — अक्षर-loop से शब्द-loop
  (सुधार, पर अभी भी loop); code: `(((((...` structural fragments।
- Sampled hi-policy: अर्थहीन पर Devanagari-क्रम स्थिर (पहले जैसा ही)।
- Fertility अपरिवर्तित: Hindi 1.48, Sanskrit 1.61, English 4.31।

Validation 7.59 → 3.22 (Parts 1–113) घटा है। निष्कर्ष: निष्कर्ष अपरिवर्तित
— generation **अभी fully usable नहीं** (loops बने हुए हैं), पर
~2.5 करोड़ tokens पर Hindi में मापने योग्य सुधार स्पष्ट है। Candidate
`not promoted` ही रहेगा; production `v2.1-pure` है।
