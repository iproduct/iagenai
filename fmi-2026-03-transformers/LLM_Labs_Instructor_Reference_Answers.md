# Instructor Reference Answers — Mathematical and Architectural Foundations of LLMs

**Companion to the three supplied lab notebooks** | Instructor version | 2026-11-18

These are **reference explanations and grading expectations**, not claimed execution transcripts. Exact tokenization lengths, attention heatmaps, cosine values, PCA coordinates, and retrieved rankings depend on actual model execution and environment. Where numerical results are determinable from the notebook's selected architecture or data, they are stated. Where results require running pretrained checkpoints, students should supply measured outputs.

---
## Lab 1 — BERT: Tokenization, Hidden States, and Attention

**Checkpoint:** `bert-base-uncased` (BERT-base uncased). The notebook uses `attn_implementation="eager"` to request attention tensors. Numerical outputs and heatmaps should be checked against an actual run.

### Exercise 1 — Tokenization, special tokens, padding
**Reference answer.** `[CLS]` marks the beginning of each BERT input and `[SEP]` closes each single-sentence input. `[PAD]` fills shorter examples so both sequences have the same length in the batch. The attention mask contains `1` for input tokens including `[CLS]`/`[SEP]`, and `0` for padding. `input_ids` and `attention_mask` have shape `(B,T)` with **B = 2** and **T = the maximum tokenized length in this batch**. `T` must be read from the notebook output. The word `extraordinarily` and the hyphenated `compound-word` may produce multiple WordPiece tokens; a student should show the actual pieces rather than guessing them. Token IDs are vocabulary indices, not embedding coordinates.

**Acceptable table:** one row per token with `token`, `token_id`, and `attention_mask`; `[PAD]` rows must have mask 0.

### Exercise 2 — Hidden-state shapes and CLS
**Reference answer.** BERT-base has hidden dimension **768** and **12 encoder layers**. Thus `last_hidden_state` has shape `(2,T,768)` and `hidden_states` has **13** tensors: embedding output plus 12 layer outputs, each `(2,T,768)`. The model preserves the token-position axis through the encoder, while attention, feed-forward transformations, normalization, and residual connections update vector values. `[CLS]` is trained as part of BERT's pretraining setup, but the raw `[CLS]` vector is **not guaranteed** to be optimal for general sentence similarity; a suitable sentence-embedding training objective and pooling strategy may be needed.

### Exercise 3 — Same word in different contexts
**Reference answer.** In “I deposited cash at the bank” and “The canoe reached the river bank,” the token `bank` appears in different surrounding contexts (financial institution versus river edge). The final contextual vectors may differ, and their cosine similarity quantifies alignment between the two vectors. **No specific cosine score is asserted without running the checkpoint.** A single cosine value is not proof of robust word-sense understanding, nor is it a calibrated probability.

### Exercise 4 — Attention heatmap
**Reference answer.** One head's attention matrix has shape `(T_valid,T_valid)` after removing padding, with **query tokens on rows** and **key tokens on columns**. The attention weights for a query row sum to approximately 1 over allowed keys. Valid observations include differences in the distribution of attention across query tokens, notable weights on punctuation or special tokens, and changes between heads/layers. Students should identify *actual* high-weight cells from their plots rather than claim universal patterns. **Limitation:** attention weights are not, by themselves, causal explanations of a prediction.

### Submission reflection — encoder vs decoder masking
**Reference answer.** BERT encoder self-attention can attend to tokens on both sides of a position (subject to padding masks), supporting bidirectional representations. An autoregressive decoder applies a causal mask so position `t` cannot attend to future positions `>t` when predicting the next token. In scaled dot-product attention, `softmax(QKᵀ/√d_k + M)V`, the mask `M` prevents attention to disallowed keys.

**Instructor checks:** token/ID/mask table; `(2,T,768)` and 13 hidden-state tensors; a contextual comparison with cautious interpretation; a labeled heatmap; at least three observations and one limitation.

---

## Lab 2 — SBERT, Cosine Similarity, PCA, and BERT Pooling

**Checkpoints:** `sentence-transformers/all-MiniLM-L6-v2` and `bert-base-uncased`. The notebook uses nine sentences with four animal-labeled items (including a river-bank sentence), two finance, two cooking, and one weather item. Numerical rankings and plot locations are **not predetermined** here.

### Exercise 1 — Embedding shape and normalization
**Reference answer.** With nine sentences and the selected MiniLM checkpoint, `E.shape` is **(9,384)**: one **384-dimensional vector per complete sentence**, not one vector per token. The printed norms need not all be 1 because `normalize_embeddings=False`. With L2-normalized vectors, `||u||₂=1` and the dot product equals cosine similarity: `u·v = cos(u,v)`. Normalization changes vector lengths but not directions; it changes raw dot-product values unless vectors were already unit length.

### Exercise 2 — PCA figure
**Reference answer.** Plausible semantic groups include the dog/puppy sentences (indices 0–2), the two finance sentences (3–4), and the two cooking sentences (5–6). Index 8 (“The dog is near the bank of a river”) is a **useful possible surprise**: it includes both an animal and the polysemous term `bank`, so its placement should be inspected rather than assumed. The weather sentence (7) may be isolated. PCA chooses directions of maximum variance in this *nine-item* sample; it does **not** guarantee that the nearest points in 2D are nearest in the original 384-dimensional space. A strong response quotes the plotted points and the printed explained-variance ratios, not invented values.

### Exercise 3 — Cosine ranking, paraphrase and distractor
**Reference answer.** The query “A little puppy is playing outdoors” should plausibly be close to the dog/puppy/play sentences, especially 0–2; the actual rank order and cosine values must be taken from the run. A paraphrase addition could be “A young dog plays outside.” A lexical-overlap distractor could be “A puppy-shaped toy is displayed in an outdoor shop window” (overlapping terms, different event). After recomputing the rankings, students should compare results and explain that cosine similarity is a geometric score, **not a probability of relevance**. Production thresholds require labeled validation data and an operating-point choice based on false-positive/false-negative costs.

### Exercise 4 — Generic BERT masked mean pooling versus SBERT
**Reference answer.** The generic BERT baseline averages token hidden states over positions with attention-mask value 1 (including special tokens, as implemented in this notebook), producing **768-dimensional** vectors. SBERT produces **384-dimensional** sentence vectors. Both systems can be ranked *within their own embedding spaces* using cosine similarity; scores from different models are not directly calibrated against one another. A sentence-similarity objective tends to make semantic proximity more useful for ranking, but this classroom comparison cannot prove that every SBERT checkpoint outperforms every BERT-based method. Students must report their observed top three for **each** model.

### Optional mathematical check
**Reference answer.** The code verifies `unit @ unit.T ≈ cosine_similarity(unit)` and should pass `np.allclose(..., atol=1e-5)`. Small discrepancies arise from floating-point rounding.

**Instructor checks:** `(9,384)` matrix and norms; labeled PCA plot with two observations and caveat; ranking table from actual execution; top-three comparison for each model; explanation of normalization and model objectives.

---

## Lab 3 — Semantic Search, Evaluation, and Mini-RAG

**Corpus:** ten one-chunk documents `D1`–`D10`; each `chunk_id` is `D#_chunk_0`. Five query relevance judgments `Q1`–`Q5` are provided in the notebook. Exact model-based retrieval scores and rankings must be obtained from execution.

### Exercise 1 — Corpus, metadata, chunking
**Reference answer.** `doc_id` is the stable document identifier; `chunk_id` uniquely identifies the retrieved unit; `title` provides a readable topic; `text` is the source passage. For example, `D4`, `D4_chunk_0`, `KV caching`, and its paragraph about storing prior keys/values. Very short chunks may omit necessary context; overly long chunks can dilute the relevant evidence and increase context cost. Source IDs make retrieval results auditable and allow claim-level evidence checking.

### Exercise 2 — Semantic versus TF-IDF retrieval
**Reference answer.** Dense search uses unit-normalized MiniLM vectors and exact cosine ranking via `V @ q`; TF-IDF compares weighted lexical features. For a **candidate semantic-favorable query**, try “How can a model avoid recalculating past attention information when writing?” (expected target: `D4`, with `D10` also relevant to cache efficiency). For a **candidate lexical-favorable query**, try the exact phrase “Rotary positional embeddings” (target `D9`) or the rare identifier “grouped-query attention” (target `D10`). Whether one method actually wins must be demonstrated from the output; the suggested cases are hypotheses, not measured outcomes. Raw TF-IDF and dense cosine scores are not directly comparable across systems.

### Exercise 3 — Evaluation with five queries
**Relevance judgments from the notebook:**

| Query | Relevant document IDs |
|---|---|
| Q1 — sentence vectors / meaning comparison | D3 |
| Q2 — decoder reuses keys and values | D4, D10 |
| Q3 — images as patches | D5 |
| Q4 — retrieved evidence to generator | D7 |
| Q5 — routing tokens to specialists | D6 |

The notebook evaluates **k = 3**, **5 queries**. For each query, `P@3 = (# relevant in top 3)/3`; `R@3 = (# relevant in top 3)/(# relevant total)`; `RR = 1/(rank of first relevant document)` or zero if absent. **MRR** is the average of the five reciprocal ranks. The notebook computes RR over the *full corpus ranking*, not just the top three; an instructor should note this distinction.

**Illustrative calculations, not measured retrieval results:** If Q1 ranks `[D3, D1, D2, ...]`, then `P@3=1/3`, `R@3=1`, `RR=1`. If Q2 ranks `[D4, D1, D10, ...]`, then `P@3=2/3`, `R@3=1`, `RR=1`. If Q5 ranks `[D1, D2, D6, ...]`, then `P@3=1/3`, `R@3=1`, `RR=1/3`.

**Three example failure-analysis categories:** (1) *Vocabulary mismatch:* a synonym query retrieves irrelevant passages with the lexical baseline; consider dense or hybrid retrieval. (2) *Ambiguous terminology:* `bank` or `attention` can refer to different concepts; add context, reranking, or disambiguation. (3) *Chunking/missing evidence:* an answer may require facts split across chunks or absent from the corpus; adjust chunking or expand vetted sources. Students must identify three **actual** cases from their outputs or clearly mark constructed cases as hypothetical.

**Queries with no relevant documents:** `Recall@k` is undefined if the denominator is zero. A defensible evaluation protocol must specify whether to exclude such queries from recall averages, score a separate answerability/rejection metric, or adopt an explicit convention. Do **not** silently treat them as ordinary queries.

### Exercise 4 — Evidence-grounded mini-RAG
**Example supported answer:** “A KV cache stores previously computed keys and values during autoregressive decoding, avoiding repeated computation of those prior representations [D4].” The optional evidence packet may also retrieve `D10`, which describes grouped-query attention and its cache-memory benefit; this is a related but distinct efficiency mechanism. Cite `D10` only for claims actually present in its text.

**Example no-evidence question:** “What was the 2024 revenue of a specific company?” The ten-document corpus contains no revenue data. A correct response is: “The provided passages do not contain sufficient evidence to answer that question.” A citation label is merely a pointer to a passage; it does not guarantee that the cited passage supports the claim.

**Instructor checks:** all ten document IDs and metadata; functioning dense and TF-IDF functions; per-query P@3/R@3/RR and averaged MRR for both methods from the actual run; three grounded failure cases; a sourced KV-cache answer and a refusal/uncertainty response when evidence is missing.