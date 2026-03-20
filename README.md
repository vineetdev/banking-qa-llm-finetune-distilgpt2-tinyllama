# Banking QA LLM Fine-Tuning (DistilGPT-2 & TinyLlama)

Fine-tuning small language models on the **Bitext Retail Banking** chatbot dataset using **LoRA** (full precision) and **QLoRA** (4-bit). The two notebooks mirror the same domain-adaptation idea at different scales: a compact causal LM with a full evaluation harness, and a 1.1B chat model tuned for Colab-style GPUs.

---

## Summary

| | **DistilGPT-2** | **TinyLlama 1.1B Chat** |
|---|----------------|------------------------|
| **Base model** | `distilgpt2` (~83.5M params) | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (~1.11B params) |
| **Method** | LoRA (fp16/bf16 on GPU) | QLoRA: 4-bit NF4 + double quant + LoRA |
| **LoRA** | `r=32`, `lora_alpha=64`, targets `c_attn`, `c_proj` | `r=16`, `lora_alpha=32`, 7 linear targets (`q/k/v/o_proj`, `gate/up/down_proj`) |
| **Trainable params** | ~1.62M (~1.94% of ~83.5M) | ~12.6M (~1.13% of ~1.11B) |
| **Training split** | Up to **10k** train / **1k** val (90/10 from formatted data) | **20k** train / **2k** val (first 22k rows of the dataset) |
| **Data format** | JSONL with `prompt` / `response` | Instruction-style fields mapped to a single `text` field for SFT |
| **Evaluation** | **10** held-out queries: BLEU, ROUGE-1/2/L, sentence-embedding **cosine** | **2** held-out questions: same metrics; assignment text also targets **BLEU ≥ 0.5** (see results below) |
| **Extras** | Early stopping, interactive query cell | Colab-oriented installs, masked labels on assistant tokens only, adapter saved under `./tinyllama-banking-finetuned` |

**Dataset:** [Bitext Retail Banking LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset) on Hugging Face (~25.5k rows).

---

## Author

**Vineet Srivastava** — <a href="https://www.linkedin.com/in/vineetkrsrivastava/" target="_blank" rel="noopener noreferrer">LinkedIn</a>

---

## Key takeaways: which automated metrics matter here

Bitext answers are **long, templated banking explanations**; many acceptable replies **paraphrase** the reference. Among **BLEU**, **ROUGE-1 / ROUGE-L**, and **cosine similarity** (sentence embeddings):

- **Primary signal — cosine similarity:** Best proxy for “does the answer **mean** the right thing?” It ignores surface wording and fits **FAQ / support** use cases where customers care about correct information, not n-gram overlap with a single gold paragraph.
- **Strong secondary — ROUGE-1:** Highlights whether the right **concepts and terms** (products, actions, policies) show up. Easier to interpret than BLEU for open-ended answers.
- **Supporting — ROUGE-L:** Adds sensitivity to **structure** (sequence of ideas). Use alongside ROUGE-1, not instead of it.
- **Supplementary — BLEU:** **Strict** on exact **n-grams**, so it often **underrates** good paraphrases. Still useful for **before/after** trends or **assignment** targets (e.g. TinyLlama’s BLEU goal), but **do not** treat it as the main quality bar for this task.

**Bottom line:** For this banking-QA setup, weight **cosine similarity** and **ROUGE-1** most heavily; keep **BLEU** as an extra check, not the decisive metric.

---

## What Each Notebook Does

### [`distilgpt2-bitext-finetune.ipynb`](distilgpt2-bitext-finetune.ipynb)

1. Load Bitext, convert to **JSONL** (`prompt` / `response`).
2. **Baseline**: run `distilgpt2` on **10** evenly spaced queries.
3. Tokenize with causal LM labels, cap train/val at 10k/1k, attach **LoRA**, train with the Hugging Face `Trainer` and **early stopping**.
4. Merge adapter for generation, **re-score the same 10 queries** with BLEU, ROUGE, and cosine similarity (sentence-transformer embeddings).
5. Optional **interactive** prompt cell for manual inspection.

### [`tinyllama-bitext-banking-finetune.ipynb`](tinyllama-bitext-banking-finetune.ipynb)

1. Take the **first 22,000** examples → **20k train / 2k validation**.
2. Map rows into TinyLlama-friendly **instruction / input / output** (and a flat `text` field).
3. Load **`TinyLlama-1.1B-Chat-v1.0`**, run **4-bit QLoRA** (`BitsAndBytesConfig` + `prepare_model_for_kbit_training`).
4. Train with label masking so only **assistant** tokens contribute to the loss (important for BLEU-style overlap).
5. **Before/after** generations on **2** fixed questions; then automated **BLEU / ROUGE / cosine** on those same two references.
6. Notebook is optimized for **Google Colab** (unpinned `pip` installs; `bitsandbytes` required for 4-bit).

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── distilgpt2-bitext-finetune.ipynb    # LoRA, 10-query eval, early stopping, demo
└── tinyllama-bitext-banking-finetune.ipynb   # QLoRA, 22k subset, 2-query eval, Colab notes
```

---

## How to Run

1. Clone or copy this folder and (recommended) create a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open a notebook in Jupyter, VS Code, or upload to **Colab** and run top to bottom.
   - **DistilGPT-2:** installs a fixed set of packages in the first code cell; a single GPU (e.g. T4) is enough.
   - **TinyLlama:** the notebook may reinstall packages **without strict pins** for Colab compatibility; ensure **`bitsandbytes`** is available for 4-bit loading.

---

## Metrics: What to Trust for Banking QA

Short priority order for this task: see **Key takeaways** (above). Details:

- **BLEU** — Strict n-gram overlap; often low for paraphrases. The TinyLlama assignment mentions **BLEU ≥ 0.5** as a goal; your reproduced numbers may land below that (see table), which is normal for generative QA if wording diverges from the reference.
- **ROUGE-1 / ROUGE-L** — Unigram and longest common subsequence overlap; good sanity checks for “right concepts” and structure.
- **Cosine similarity** (sentence embeddings) — Semantic alignment with the reference answer; usually tracks perceived quality well for FAQ-style replies.

Because the two notebooks use **different** held-out sets (10 vs 2 queries), **do not** treat metric tables as a controlled benchmark—use them as **within-notebook** before/after signals.

---

## Trainable Parameters (PEFT)

| | **DistilGPT-2** | **TinyLlama (QLoRA)** |
|---|-----------------|------------------------|
| **Trainable** | ~1.62M (~1.94%) | ~12.6M (~1.13%) |
| **Pros** | Very fast; low VRAM; clear LoRA teaching example | Stronger base model; instruction-tuned; 4-bit keeps memory on a T4-class GPU |
| **Cons** | Limited capacity on hard queries | Longer runs; 4-bit can affect sharpness; small eval set in the notebook |

---

## Results Snapshot (from committed notebook outputs)

Values below come from the **saved outputs** inside each notebook (your rerun may differ slightly).

### DistilGPT-2 — average over **10** queries

| Metric | Base | Fine-tuned |
|--------|------|------------|
| **BLEU** | 0.0056 | **0.187** |
| **ROUGE-1** | 0.133 | **0.516** |
| **ROUGE-2** | 0.021 | **0.250** |
| **ROUGE-L** | 0.098 | **0.349** |
| **Cosine similarity** | 0.248 | **0.854** |

### TinyLlama — average over **2** evaluation questions

| Metric | Base | Fine-tuned |
|--------|------|------------|
| **BLEU** | 0.039 | **0.160** |
| **ROUGE-1** | 0.351 | **0.493** |
| **ROUGE-2** | 0.100 | **0.196** |
| **ROUGE-L** | 0.188 | **0.297** |
| **Cosine similarity** | 0.625 | **0.816** |

The TinyLlama notebook’s **assignment** mentions **BLEU ≥ 0.5**; the **logged run** above is **below** that on average—ROUGE and cosine still show a clear fine-tuning lift. Chasing higher BLEU usually means more epochs, decoding tweaks, or a larger / cleaner eval protocol.

---

## GitHub project scope & limitations

This repository is **enough for a technical study published as a GitHub project** (portfolio piece, coursework, or reproducible demo): public **Bitext** data, two credible PEFT setups (**LoRA** vs **QLoRA**), automated metrics, and narrative in this README.

**What this repo is good for**

- Demonstrating **end-to-end** domain adaptation and evaluation on a real banking FAQ corpus.
- Showing how **small vs larger** base models behave under parameter-efficient fine-tuning.
- Giving others a **forkable template** for similar QA / chatbot adaptation work.

**What it is *not* (without extra work)**

- **Not a controlled benchmark** between DistilGPT-2 and TinyLlama: different **training sizes** (10k/1k vs 20k/2k on a 22k slice), different **eval sizes** (10 vs 2), different **prompt/chat templates**, and **no shared eval file** in the repo. Reported numbers are **within-notebook** before/after signals, not a fair ranking of architectures.
- **Possible train/eval overlap:** DistilGPT-2’s eval indices are spread across the **full** dataset; TinyLlama trains on the **first 22k** rows—some eval examples could appear in training. For a stricter study, **hold out** a fixed set of row indices (or a checked-in JSONL) and **exclude** them from training in **both** pipelines.
- **Reproducibility:** DistilGPT-2’s install cell uses a **fixed** package set; TinyLlama’s notebook favors **Colab-friendly unpinned** installs, so exact versions can drift. For repeatable numbers, pin versions (e.g. expand `requirements.txt` or export `pip freeze`) and fix **random seeds** where applicable.
- **Not equivalent to a peer-reviewed paper:** a conference/journal submission would normally require a **frozen protocol**, **shared splits**, broader evaluation (and often human judgment or stronger baselines). This project is positioned as **engineering practice and transparency**, not a claim of SOTA on Bitext.

**If you want a stricter comparative study**

- Add a small **`eval_bitext_shared.jsonl`** (or fixed index list) used by **both** notebooks, **same decoding** settings (e.g. temperature, max tokens, greedy vs sample), and **exclude** those examples from training.

---

## Exercise Takeaways

- **Goal:** Domain-adapt small LMs to retail-banking Q&A with **parameter-efficient** fine-tuning (LoRA / QLoRA).
- **Outcome:** Both pipelines show **large relative gains** on their held-out prompts; DistilGPT-2’s 10-query sweep is the more stable automated readout, while TinyLlama stresses **instruction format**, **label masking**, and **QLoRA** under GPU memory limits.
- **Use cases:** Coursework, **GitHub portfolio** demos, and templates for FAQ or support-chat adaptation—framed with the **scope & limitations** section above when citing results.

---

## License & Acknowledgments

- **Dataset:** [Bitext Retail Banking LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset) (Hugging Face).
- **Models:** [distilgpt2](https://huggingface.co/distilgpt2), [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) — see each model card for licensing.

Well suited as a **public GitHub technical study** and **portfolio** reference; cite limitations when comparing models or claiming generality.
