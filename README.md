# MemCoRe Reproduction: Long-Term Conversational Memory for Local LLMs

**An independent implementation and evaluation of graph-based external memory for a locally deployed language model.**  
Course project: **ENGR 501**, University of British Columbia Okanagan.

## Overview

Large language models can answer questions about information in their current context window, but they do not automatically retain new conversations in their model weights. This project investigates whether a structured **external memory** can help a locally deployed LLM recall facts from earlier conversations after the original dialogue is removed from the prompt.

The project reproduces key mechanisms from **MemCoRe: Recovering Evidence from Progressively Compressed Factual Knowledge for Agent Memory** (Zhang et al., 2026). It constructs factual memory notes, organizes them into connected graphs and topic communities, and retrieves supporting evidence for subsequent questions. The implementation is an independent research reproduction, **not the authors' official code**.

### Project objectives

- Implement persistent conversational memory without fine-tuning the base LLM.
- Preserve conversational facts as compressed, traceable memory notes.
- Investigate semantic ingestion decisions: **merge**, **link**, or **append**.
- Reproduce topic, keyword, and graph-based retrieval with iterative evidence refinement.
- Evaluate answer quality and retrieval coverage on **LoCoMo**, including a no-memory baseline.
- Document implementation ambiguities, failure modes, and reproducibility limitations.

## Architecture

```text
Historical conversations
        |
        v
Semantic ingestion (factual rewrite, keywords, embeddings)
        |
        v
Candidate comparison --> merge / link / append
        |
        +--> Weighted memory-note graph
        |
        +--> Keyword co-occurrence graph --> Leiden topic communities
                                              
User question --> Topic + keyword extraction
        |
        +--> Topic-community matching
        +--> Keyword matching
        +--> Rank fusion and one-hop graph expansion
        |
        v
Iterative evidence refinement (up to 3 rounds)
        |
        v
Top 20 retrieved notes --> Qwen3-8B --> Answer
```

**Memory construction.** Incoming dialogue turns are rewritten into self-contained factual notes with source-turn identifiers, keywords, and embeddings. New observations are compared to existing memories; related facts may be merged or linked, while distinct facts are appended. A separate keyword graph is clustered into topic communities using the Leiden algorithm.

**Memory retrieval.** Questions are decomposed into a topic and keywords. Topic and keyword candidate lists are combined using reciprocal rank fusion (RRF); one-hop neighbors in the memory graph may receive propagated scores. This implementation uses the following degree-normalized contribution from an anchor memory node `u` to its neighbor `v`:

```text
delta_score(v) = score(u) * edge_weight(u, v) / (1 + degree(u))
```

This scoring rule is an **implementation-specific heuristic**, not a verified equation from the original paper. An LLM can request additional evidence in iterative refinement rounds before final answer generation.

## Technology stack

- **Answering and memory operations:** Qwen3-8B
- **Embeddings:** Qwen3-Embedding-0.6B
- **Persistent store:** SQLite
- **Graph/community analysis:** `python-igraph` and `leidenalg`
- **Model/runtime libraries:** PyTorch, Transformers, Sentence Transformers, NumPy
- **Compute used for the project:** UBC ARC Sockeye HPC cluster (GPU/Slurm)
- **Evaluation:** LoCoMo benchmark (10 conversations; 1,986 questions)

Models and the LoCoMo dataset are obtained separately; they are not included in this repository.

## Repository files

| File | Purpose |
| --- | --- |
| `src/experiments/memcore.py` | Memory store, semantic ingestion, graph organization, retrieval, and model wrapper |
| `src/experiments/paper_prompts.py` | Prompts for ingestion, relationship decisions, query decomposition, and evidence refinement |
| `src/experiments/pilot.py` | LoCoMo conversation ingestion and per-question evaluation |
| `src/experiments/locomo_scoring.py` | Local category-aware answer scoring |
| `src/experiments/aggregate_results.py` | Aggregation of completed evaluations across the 10 conversations |
| `src/experiments/run_memcore_full.sh` | Example Slurm batch job for full benchmark evaluation |

> Source scripts live in `src/experiments/`. The instructions below use the actual repository layout rather than assuming they are at the root.

## Getting started

The repository deliberately excludes the LoCoMo dataset and pretrained weights. The setup below restores them in the directory structure expected by the current evaluation code. Commands are run from a Linux shell (for example, an HPC login node); download large files to a filesystem with adequate free space and follow your cluster's transfer policies.

### 1. Clone the repository

```bash
git clone https://github.com/yzhang0127/ENGR501Project.git
cd ENGR501Project
```

Relevant layout after setup:

```text
ENGR501Project/
├── data/
│   └── locomo/                 # downloaded separately; not tracked by Git
│       └── data/
│           └── locomo10.json
├── src/
│   ├── experiments/
│   │   ├── pilot.py
│   │   ├── memcore.py
│   │   ├── aggregate_results.py
│   │   ├── requirements.txt
│   │   └── run_memcore_full.sh
│   └── pretrained_models/     # downloaded separately; not tracked by Git
│       ├── Qwen3-8B/
│       ├── Qwen3-Embedding-0.6B/
│       └── all-MiniLM-L6-v2/  # optional: earlier experiments only
└── outputs/
```

### 2. Install Python dependencies

Use a recent Python 3 version supported by the installed PyTorch and Transformers releases. On a GPU cluster, load the appropriate CUDA environment and install a PyTorch build compatible with the node's drivers. Do not assume a CUDA toolkit or GPU is available on a login node.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r src/experiments/requirements.txt
```

The requirements file includes `torch`, `transformers>=4.51`, `accelerate`, `sentence-transformers>=4.0`, `huggingface_hub`, `numpy`, `networkx`, `python-igraph`, `leidenalg`, and `nltk`. For GPU installation problems, consult [PyTorch's official installation selector](https://pytorch.org/get-started/locally/). The original experiment used UBC ARC Sockeye with Slurm; the exact environment is not fully pinned.

### 3. Download the LoCoMo benchmark

LoCoMo is maintained by the benchmark authors at [`snap-research/locomo`](https://github.com/snap-research/locomo). Clone it into `data/locomo/` (not just `data/`), so the dataset lands at the path used by `pilot.py`:

```bash
mkdir -p data
git clone https://github.com/snap-research/locomo.git data/locomo

# Check the expected benchmark JSON exists:
test -f data/locomo/data/locomo10.json && echo 'LoCoMo ready'
```

The evaluator uses **`locomo10.json`**, which contains the 10 conversations used for the 1,986-question benchmark. You do not need to run LoCoMo's own evaluation pipeline to use this JSON with this repository. If the upstream repository layout changes, locate `locomo10.json` and update `--data` accordingly.

### 4. Download the pretrained models

Two pretrained Hugging Face models are required for the current MemCoRe reproduction:

| Model | Hugging Face model ID | Expected local directory | Purpose |
| --- | --- | --- | --- |
| **Qwen3-8B** | [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) | `src/pretrained_models/Qwen3-8B/` | Ingestion, relation decisions, retrieval refinement, answering |
| **Qwen3-Embedding-0.6B** | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `src/pretrained_models/Qwen3-Embedding-0.6B/` | Dense memory and keyword/topic embeddings |

You can download both with `huggingface_hub` (already listed in `requirements.txt`):

```bash
mkdir -p src/pretrained_models
python - <<'PYMODELS'
from huggingface_hub import snapshot_download

models = {
    'Qwen/Qwen3-8B': 'src/pretrained_models/Qwen3-8B',
    'Qwen/Qwen3-Embedding-0.6B': 'src/pretrained_models/Qwen3-Embedding-0.6B',
}
for repo_id, local_dir in models.items():
    print(f'Downloading {repo_id} -> {local_dir}')
    snapshot_download(repo_id=repo_id, local_dir=local_dir)
print('Required model downloads complete.')
PYMODELS
```

**Optional legacy model.** Earlier experiments also kept [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) under `src/pretrained_models/all-MiniLM-L6-v2/`. It is **not loaded by the current `pilot.py` MemCoRe evaluation**, which uses Qwen3-Embedding-0.6B. Download it only if you intend to reproduce earlier embedding experiments:

```bash
python - <<'PYMODEL'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='sentence-transformers/all-MiniLM-L6-v2',
    local_dir='src/pretrained_models/all-MiniLM-L6-v2',
)
PYMODEL
```

Model downloads can be large. Confirm disk quotas and the original models' licenses before downloading. If Hugging Face access requires authentication, follow the provider's instructions; **never commit access tokens**.

### 5. Verify the dataset and model paths

```bash
python - <<'PYCHECK'
from pathlib import Path
required = [
    Path('data/locomo/data/locomo10.json'),
    Path('src/pretrained_models/Qwen3-8B/config.json'),
    Path('src/pretrained_models/Qwen3-Embedding-0.6B/config.json'),
]
for path in required:
    print(('OK     ' if path.is_file() else 'MISSING'), path)
assert all(path.is_file() for path in required), 'Complete the setup steps above.'
PYCHECK
```

These checks confirm that the expected files are present, not that your GPU has enough memory or that model inference succeeds. In `memcore.py`, the Qwen3-8B model is loaded with `transformers` and the embedding model with `SentenceTransformer` (on CPU). The Qwen3-8B weights are loaded in float16 on CUDA in this implementation, which has substantial GPU memory requirements.

### Run a single LoCoMo conversation

From the repository root, enter the actual script directory and use the downloaded model/dataset paths:

```bash
cd src/experiments
python pilot.py \
  --architecture paper \
  --evaluation-mode full-memory \
  --data ../../data/locomo/data/locomo10.json \
  --model ../pretrained_models/Qwen3-8B \
  --embed-model ../pretrained_models/Qwen3-Embedding-0.6B \
  --output ../../outputs/memcore_reproduction/sample_0_tracking_off \
  --sample 0 \
  --sessions 0 \
  --max-questions 0 \
  --memory-tokens 0 \
  --max-iterations 3 \
  --lifecycle-tracking off \
  --lifecycle-visibility off \
  --lifecycle-ranking off
```

In this evaluation mode, the entire selected conversation is ingested into external memory before questions are asked. The model receives **no original conversation as recent context** in the full-memory evaluation. A no-memory condition is evaluated alongside the memory-enabled condition.

> **Naming note:** In the experiment outputs, `memcore_off` means *memory enabled with optional lifecycle tracking/ranking disabled*. It does **not** mean that MemCoRe retrieval is disabled. The condition without retrieval is `no_memory`.

### Run the complete benchmark on Slurm

`src/experiments/run_memcore_full.sh` evaluates all ten conversations sequentially and aggregates the results. **Before submitting**, edit its `#SBATCH` account, allocation, email, cache directory, and all original Sockeye-specific absolute paths (`--data`, `--model`, `--embed-model`, `--output`, and aggregation `--root`) to point to your installation. The script assumes it runs from `src/experiments` because it invokes `python pilot.py` without an absolute script path.

```bash
# If still at the repository root:
cd src/experiments
mkdir -p logs
sbatch run_memcore_full.sh
```

Do not submit the script unchanged on another machine: its hard-coded `/scratch/st-li1210-1/yijun/ChatBot/...` locations will not refer to your cloned repository. On machines without Slurm, run the single-conversation command above for each sample ID `0` through `9`.

You can also run `pilot.py` separately for sample IDs `0` through `9`, writing each result to:

```text
../../outputs/memcore_reproduction/sample_<ID>_tracking_off/
```

Once all ten samples have completed, aggregate the results:

```bash
python aggregate_results.py \
  --root ../../outputs/memcore_reproduction \
  --tracking off
```

The aggregation script verifies that all ten samples have results for both conditions and that the evaluation covers **1,986 questions**. It writes `aggregate_tracking_off.json` to the results directory.

### Evaluation artifacts

The evaluation pipeline writes per-question predictions and evidence information to `answers.json`, alongside conversation-level metric summaries. The aggregated JSON reports answer F1 overall and by question category. Each retrieved memory note maintains source-turn IDs, enabling comparisons with LoCoMo's evidence annotations.

## Results

The following results are from the **latest repeated run of the `1 + degree` configuration**, evaluated on 10 LoCoMo conversations (1,986 questions). Published MemCoRe numbers are included as a reference point, but differences in implementation and evaluation details limit direct comparability.

### Answer accuracy (F1, %)

| LoCoMo category | Published MemCoRe | This implementation | No-memory baseline |
| --- | ---: | ---: | ---: |
| Multi-hop | 28.24 | 13.67 | 0.07 |
| Temporal | 38.39 | 4.81 | 0.04 |
| Open-domain | 15.43 | 3.92 | 1.06 |
| Single-hop | 42.09 | 19.68 | 0.17 |
| Adversarial | 43.79 | 93.05 | 100.00 |
| **Overall** | **38.62** | **32.14** | **22.60** |

### Evidence retrieval

| Metric | Published MemCoRe | This implementation |
| --- | ---: | ---: |
| Evidence recall | 62.22% | 51.34% |
| Hit rate | 67.12% | 56.48% |

**Metric definitions:** *Hit rate* is the fraction of questions with annotated evidence for which at least one ground-truth source turn appears in the retrieved notes. *Evidence recall* measures the mean fraction of annotated evidence source turns recovered for eligible questions. Questions without annotated evidence are excluded from these retrieval metrics. The no-memory baseline has no retrieval metrics (N/A).

### Key findings

1. **External memory improves factual answering.** Overall F1 increased from 22.60% without retrieval to 32.14% with memory. Gains were concentrated in factual questions, particularly single-hop and multi-hop categories.
2. **Retrieval remains a bottleneck.** The system did not recover all required evidence, and its evidence recall and hit rate were below the values reported in the original paper.
3. **Temporal reasoning is particularly weak.** Temporal F1 was 4.81%, suggesting that dates, chronology, note preservation, retrieval, or downstream reasoning deserve closer examination. Aggregate results alone cannot distinguish these causes.
4. **Adversarial scores require caution.** This implementation's local evaluator gives adversarial credit only when predictions contain particular abstention phrases (such as “no information available” or “not mentioned”). Consequently, its adversarial scores are not directly comparable with scoring systems that recognize a wider range of valid abstentions.
5. **Repeated runs vary.** Two runs using the same intended `1 + degree` normalization produced approximately 31.97% and 32.14% overall F1. LLM-dependent ingestion and answer generation can introduce variation; differences should not be attributed solely to the normalization formula.

## Known limitations and future work

This is a research reproduction, not a production-ready assistant. Important limitations include ambiguous merge/link decisions, possible loss of temporal detail during compression, incomplete recovery of supporting evidence, strict adversarial-answer scoring, and limited reproducibility across independently rebuilt memory graphs. The model parameters are **not** updated during normal conversation ingestion; the memory is external.

Potential next steps include stage-wise retrieval ablations (topic, keyword, graph expansion, iterative refinement), fixed-memory graph comparisons, manual inspection of failed evidence chains, improved date/provenance preservation, and more robust evaluation of abstentions. Longer-term research may investigate rehearsal and consolidation of frequently used external memories.

## References and acknowledgments

- **MemCoRe:** Zhang et al. (2026), *Recovering Evidence from Progressively Compressed Factual Knowledge for Agent Memory*. [arXiv:2602.07885](https://arxiv.org/abs/2602.07885)
- **LoCoMo:** Maharana et al. (2024), *Evaluating Very Long-Term Conversational Memory of LLM Agents*. [ACL Anthology](https://aclanthology.org/2024.acl-long.747/) · [Dataset repository](https://github.com/snap-research/locomo)
- **Models:** [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

This project was conducted as an ENGR 501 student research project at the University of British Columbia Okanagan. The MemCoRe architecture and LoCoMo benchmark are credited to their respective authors.

## License

A license has not been specified here. Add a `LICENSE` file and corresponding section when the repository's distribution terms are decided. Model and dataset licenses are governed by their original providers.
