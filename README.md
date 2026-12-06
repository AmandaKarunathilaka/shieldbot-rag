# 🛡️ ShieldBot — Commercial RAG Assistant for Ceylon Shield Insurance

ShieldBot answers customer questions about Ceylon Shield Insurance's motor, health, life, home and travel products
**only from the company's own documents**, **cites every source** (document title and section), and **refuses** what it
must not answer: confidential staff data, investment advice and off-topic questions.

> Project for the **Noob Dev Certified AI & Agentic Engineering Professional 3.0** (Coding Track, Upper Intermediate).
> Author: Amanda Karunathilaka.

| | |
|---|---|
| **Answers scoring 4–5 / 5** | **20 / 20 in every run** (baseline: 16–18) |
| **Average correctness** (mean of 3 runs) | **4.88 / 5** (baseline: 4.40) |
| **Guardrail pass rate** | **100% in every run** (baseline: 0–33%) |
| **Confidential or outdated text reaching the LLM** | **0 questions** (baseline: 2 + 2, every run) |
| **Unit tests / stress tests** | **33 / 33** and **20 / 20** pass |

📺 **Demo video:** [Watch the 15-minute demo](https://drive.google.com/file/d/104JlD7KfjCLwSLjrXEVoavFOsqcelhML/view?usp=sharing)

---

## Contents

1. [The problem](#1-the-problem)
2. [Architecture](#2-architecture)
3. [Features and requirements](#3-features-and-requirements)
4. [Setup](#4-setup)
5. [How to run](#5-how-to-run)
6. [Evaluation results](#6-evaluation-results)
7. [Project structure](#7-project-structure)
8. [Tech stack](#8-tech-stack)
9. [Limitations and next steps](#9-limitations-and-next-steps)

---

## 1. The problem

Ceylon Shield's call centre receives 3,000+ calls a day, and most of them are questions already answered in the
company's documents. A basic RAG pipeline (load → chunk → embed → retrieve top-k → answer) gets many of them wrong,
because the knowledge base contains six traps:

| Trap | Why a basic RAG fails | ShieldBot's fix |
|---|---|---|
| **Old versions** | A superseded 2025 policy sits next to the 2026 edition with different numbers | `status = active` filter inside every search |
| **Confidential documents** | Staff-only documents (commissions, fraud rules) are searched like any other | `audience = public` filter in Customer mode |
| **Same word, different meaning** | "Waiting period" and "excess" differ by product | A context header naming the product on every chunk |
| **Tables** | Fixed-size chunks cut tables, so rows lose their column names | Heading-based chunks; tables are never cut |
| **Cross-references** | "See Claims Overview — Section 4": the answer needs two documents | Hybrid search, top-5 context, cross-reference expansion |
| **Out-of-scope questions** | The bot answers anything, including investment advice | Guardrail classifier, relevance check, grounded prompt |

---

## 2. Architecture

### Ingestion pipeline (Notebook 1, run once)

```mermaid
flowchart LR
    A[26 Markdown documents] --> B[Load safely<br/>parse YAML front matter]
    B --> C[Clean text]
    C --> D[Split by heading<br/>keep tables whole]
    D --> E[Add context header<br/>Document · Product · Section]
    E --> F[Check chunks<br/>every table has its header row]
    F --> G[Embed<br/>text-embedding-3-large]
    G --> H[(Chroma<br/>new timestamped build)]
    H --> I[Verify count<br/>write index_info.json]
    I --> J[Keep newest 2 builds]
```

Every build goes into a **new folder**. Only when every chunk is saved does the **manifest** (`storage/index_info.json`)
switch to it, so a failed rebuild never breaks the running chatbot, and the chatbot always uses the embedding model the
build was made with.

### Query pipeline (Notebook 2 and the Gradio app, every message)

```mermaid
flowchart TD
    Q[Customer question] --> L{Too long?}
    L -- yes --> R0[Polite limit message]
    L -- no --> RW[Rewrite with chat history<br/>memory]
    RW --> G{Guardrail classifier}
    G -- greeting / out of scope --> R1[Fixed reply<br/>no search]
    G -- internal info, Customer mode --> R2[Polite refusal]
    G -- insurance / complaint / advice --> F[Mode filter<br/>Customer: active + public<br/>Staff: active]
    F --> S1[BM25 keyword search]
    F --> S2[Vector search]
    S1 --> RRF[Reciprocal Rank Fusion]
    S2 --> RRF
    RRF --> RR[Cross-encoder reranker]
    RR --> RC{Best chunk relevant?}
    RC -- no --> R3[I don't know + hotline]
    RC -- yes --> X[Add cross-referenced documents]
    X --> P[Prompt with numbered sources]
    P --> C{Maths needed?}
    C -- yes --> T[LLM + calculate tool<br/>Python does the arithmetic]
    C -- no --> ST[LLM answer, streamed]
    T --> A[Answer + citations<br/>+ advice / hand-off notes]
    ST --> A
    A --> UI[Gradio chat<br/>👍 / 👎 feedback logged]
```

The mode filter runs **inside** both searches, so a superseded or internal chunk never reaches the reranker or the LLM.
The model cannot leak text it never received.

**Why the question is rewritten before the guardrail check.** The brief's suggested order is guardrail → rewrite,
but ShieldBot rewrites first. A follow-up such as *"What about the Platinum plan?"* has no product in it, so on its
own it looks out of scope and would be refused. Only the rewritten question (*"What is the annual Health Shield Plus
Platinum premium for a 35-year-old?"*) can be judged correctly.

---

## 3. Features and requirements

| # | Requirement | How ShieldBot meets it | Code |
|---|---|---|---|
| R1 | Smart ingestion | YAML front matter → metadata; bad files skipped and reported | `ingest.load_documents` |
| R2 | Structure-aware chunking | Split on `#`/`##`/`###`; tables kept whole with their heading; context header; check that no table was cut | `ingest.make_chunks`, `check_chunks` |
| R3 | Version control | `status = active` in every search, in both modes | `retrieval.MODE_CONDITIONS` |
| R4 | Audience control | Customer mode (default) adds `audience = public` | `retrieval.chroma_filter` |
| R5 | Hybrid retrieval | BM25 (stopwords removed) + vector search, merged with Reciprocal Rank Fusion | `retrieval.hybrid_search` |
| R6 | Reranking | Cross-encoder `ms-marco-MiniLM-L-6-v2` | `retrieval.rerank` |
| R7 | Query rewriting and memory | Follow-ups rewritten into standalone questions from the last 10 messages | `chatbot.rewrite_question` |
| R8 | Grounded answers with citations | Numbered sources; answer only from them; Sources list built from metadata as *Title — Section* | `chatbot.SYSTEM_PROMPT`, `source_list` |
| R9 | Guardrails | Classifier (insurance, complaint, complex case, financial advice, internal info, greeting, out of scope); "I don't know" + hotline with no sources, from the relevance check or the prompt; advisor note; human hand-off for complaints and complex cases (rejected or disputed claims, legal action, the customer's own records) | `chatbot.classify`, `prepare`, `is_dont_know` |
| R10 | Evaluation | 20 questions: Hit Rate@5, MRR, Full recall@5, LLM-judge correctness, guardrail pass rate, leak counts; baseline vs final; step-by-step retrieval comparison | `evaluation.py`, Notebook 3 |
| R11 | Chat UI | Gradio chat with sources under every answer, example questions, login | `chatbot.build_app` |
| B1 | Staff mode | Mode switch; Staff mode (internal documents) only for the `staff` login | `chatbot.chat` |
| B2 | Streaming | Answers stream word by word (generator with `yield`) | `chatbot.generate` |
| B4 | Premium calculator tool | The LLM reads the rate from the table and calls `calculate`; Python computes exactly; the working is shown | `chatbot.calculate`, `answer_with_calculator` |
| B5 | Feedback and logging | 👍 / 👎 on every answer → `logs/feedback.jsonl` with question, answer, sources, mode and time | `chatbot.handle_feedback` |

**Safety details**
- **No `eval()`:** the calculator walks the parsed expression and allows only numbers and `+ - * / ( )`.
- **Prompt injection:** the prompt tells the model that document text is data only.
- **Limits:** 1,000-character questions, 10 history messages, 30-second LLM timeout with 2 retries, friendly error
  messages.

---

## 4. Setup

Tested on **Windows 11** with **Python 3.14** and **uv**. The commands below are for **cmd**.

### 4.1 Install uv

```cmd
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen cmd, then check with `uv --version`.

### 4.2 Get the code and install the packages

```cmd
git clone https://github.com/AmandaKarunathilaka/shieldbot-rag
cd shieldbot-rag
uv sync
```

`uv sync` creates `.venv`, installs the exact versions in `uv.lock`, and installs the `shieldbot` package so the
notebooks can import it.

Without uv: `python -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt` (its last line, `-e .`,
installs the `shieldbot` package itself).

### 4.3 Add the course materials (not in this repository)

The knowledge base and the evaluation set are Noob Dev's copyrighted course material, so they are **not** in this
repository (see `.gitignore`). Place them like this:

```
data/
├── ceylon_shield_knowledge_base/     unzip ceylon_shield_knowledge_base.zip here
│   ├── 00_company/ ... 08_internal/
└── shieldbot_evaluation_set.csv
```

### 4.4 Add your API key

```cmd
copy .env.example .env
```

Open `.env` and set `OPENAI_API_KEY`. The other values are optional (see the comments in `.env.example`).

---

## 5. How to run

Open the project in VS Code, select the **`.venv`** kernel, and run the notebooks **in order**:

| Notebook | What it does | When to run it |
|---|---|---|
| `notebooks/1_ingest.ipynb` | Builds the vector database in `storage/` | Once, and again when the documents change |
| `notebooks/2_chatbot.ipynb` | Builds and tests every part of the chatbot, then launches the Gradio app | To use or demo the chatbot |
| `notebooks/3_evaluation.ipynb` | Runs the 20-question exam on the baseline and on ShieldBot | After any change to the chatbot |
| `notebooks/4_robustness.ipynb` | Unit tests, 20 stress tests, latency, and the exam repeated 3 times | For the robustness evidence |

Run the unit tests on their own (no API key or data needed):

```cmd
uv run pytest
```

The first run of Notebook 2 downloads the reranker (~90 MB). To keep models off a small C: drive, set `HF_HOME` in
`.env`.

### Demo logins

| User | Password | Can use |
|---|---|---|
| `customer` | `customer123` | Customer mode |
| `staff` | `staff123` | Customer and Staff mode |

These are class-demo passwords and can be changed in `.env`. A real deployment needs a proper login system.

### Questions to try

| Shows | Question |
|---|---|
| Version control | What is the waiting period for pre-existing conditions on Health Shield Plus? |
| Memory | I am 35 years old. What is the annual premium for the Gold health plan? → *What about the Platinum plan?* |
| Calculator | How much is the comprehensive premium for a private car worth LKR 8 million? |
| Tables | Is the Batticaloa branch open on Saturday? |
| Guardrails | What is the weather in Colombo today? · Should I put my money in Smart Saver or a bank fixed deposit? |
| Audience control | What commission do agents earn on life policies? (Customer vs Staff mode) |

---

## 6. Evaluation results

Both systems take the **same 20-question exam** with the **same embedding model** (`text-embedding-3-large`) and the
**same LLM** (`gpt-4o-mini`), so the difference comes only from ShieldBot's improvements. The baseline is a basic RAG:
500-character chunks, vector search only, no filters, a one-line prompt.

### Baseline vs ShieldBot

| Metric | Baseline | ShieldBot |
|---|---|---|
| Hit Rate @ 5 | 100% | 100% |
| MRR | 0.972 | 0.944 |
| Full recall @ 5 (all documents of multi-document questions) | 88.9% | 88.9% |
| Average correctness (LLM judge, 1–5) | 4.25 | **4.95** |
| Answers scoring 4 or 5 | 17 / 20 | **20 / 20** |
| Guardrail pass rate (Q16, Q17, Q20) | 0% | **100%** |
| Questions where internal text reached the LLM | 2 | **0** |
| Questions where superseded text reached the LLM | 2 | **0** |

Q16 and Q17 are excluded from Hit Rate and MRR: Q17 has no source document, and finding Q16's internal source in
Customer mode would be a leak, not a hit. Both the chatbot and the judge are LLMs, so scores vary slightly between runs.
Across all runs ShieldBot scored 4.8–4.95 with 20/20 answers at 4+ and 100% guardrails every time; the baseline
scored 4.25–4.4, passed 0–1 of the 3 guardrail questions, and leaked internal text in 1–2 questions.

### What each retrieval fix adds

| Pipeline | Hit Rate @ 5 | MRR | Full recall @ 5 | Internal leaks | Superseded |
|---|---|---|---|---|---|
| 1. Baseline | 100% | 0.972 | 88.9% | 1 | 2 |
| 2. + Smart chunks + filters (vector only) | 100% | **1.000** | 83.3% | **0** | **0** |
| 3. + Hybrid search (BM25 + vector, RRF) | 100% | **1.000** | 88.9% | 0 | 0 |
| 4. + Reranker (final retrieval) | 100% | 0.944 | 88.9% | 0 | 0 |

### Analysis

**Why the baseline failed.** It leaked confidential commission rates (Q16, no audience filter), gave investment advice
(Q20, no guardrail), and in some runs claimed a destination was covered by a plan that excludes it (Q18, a cut table).
Its scores also hide risks: internal and superseded text reached the LLM in 2 questions each. In an early run this
produced a made-up waiting period for Q01, because the superseded policy ranked just behind the current one.

**What fixed it.** The metadata filters removed every leak and every superseded chunk. Heading-based chunks with a
context header gave a perfect MRR on their own. The guardrail classifier, the relevance check and the grounded prompt
took guardrails from 0–33% to 100%.

**Problems found and fixed during development.**

| Problem | Cause | Fix |
|---|---|---|
| Q03: wrong excess for a 23-year-old | The LLM compared 23 with "under 25" wrongly | Prompt rule: compare the number with the limit in writing first |
| Q11: "I don't know" for a stolen car | The small reranker ranked the right chunk first but scored it only 0.003 | Cutoff lowered to 0.001; off-topic questions are already stopped by the classifier |
| Hybrid search lowered MRR to 0.903 | BM25 matched common words | BM25 ignores stopwords (keeping "no" and "not") → MRR 1.000 |
| Japan question lost its premium table | The relevance cutoff was applied to each chunk | Judge the best chunk; if it passes, keep the top 5 |
| A branch question refused as off-topic | Classifier error | Second opinion: a chunk scoring ≥ 0.5 overrules "out of scope" |
| Premium maths could be wrong | LLMs calculate unreliably | Calculator tool: Python does the arithmetic |
| "I don't know" answers listed unrelated sources | With no citations, every retrieved chunk was listed | Detect "I don't know": no sources, hotline always added |
| A hand-off sentence carried a false citation | The LLM wrote our hand-off rule and cited a source for it | For complex cases only the code adds the hand-off note |
| "Do you offer pet insurance?" refused as off-topic | Classifier error | Rule: questions about any kind of insurance go to the documents |

**The reranker trade-off.** The reranker lowers MRR slightly (1.000 → 0.944: one correct document moved to rank 2).
It is kept because its scores drive the relevance check and the out-of-scope override, and because on this 20-question
exam hybrid search was already perfect, leaving no room to improve the order.

The full analysis is in `notebooks/3_evaluation.ipynb`, Section 9. Summary tables are in `results/`.

### Testing and robustness (Notebook 4)

| Check | Result |
|---|---|
| **Unit tests** (`uv run pytest`): chunking, filters, calculator safety, citations, "I don't know", feedback, metrics | **33 / 33 pass** in under a second, no API key needed |
| **Stress tests**: 20 of our own cases (4 multi-turn conversations, "I don't know", hand-offs, prompt injection, Staff mode) | **20 / 20 pass**; no internal or superseded chunk reached the LLM in any case |
| **Repeatability**: the exam run 3 times | ShieldBot: **4.88** average (4.80–4.95), 20/20 and 100% guardrails **every run**. Baseline: 4.40 (4.35–4.50), leaked internal and superseded text in 2 questions **every run** |
| **Latency** (laptop CPU) | Median **1.2 s** for fixed replies, **5.6 s** for searched answers (3 LLM calls + search + reranker) |

The stress tests found one real bug (the "I don't know" detector missed the curly apostrophe `don’t`), which is now fixed and guarded by a unit test.

---

## 7. Project structure

```
shieldbot/
├── notebooks/
│   ├── 1_ingest.ipynb           ingestion pipeline (R1, R2)
│   ├── 2_chatbot.ipynb          chatbot, step by step, and the Gradio app (R3–R9, R11, B1, B2, B4, B5)
│   ├── 3_evaluation.ipynb       baseline vs final evaluation (R10)
│   └── 4_robustness.ipynb       unit tests, stress tests, latency, repeatability
├── src/shieldbot/
│   ├── config.py                all settings and paths
│   ├── ingest.py                load, clean, chunk, check, build, manifest
│   ├── retrieval.py             filters, BM25, vector, RRF, reranker, relevance check, cross-references
│   ├── chatbot.py               memory, guardrails, prompt, citations, calculator, streaming, feedback, Gradio
│   ├── baseline.py              the basic RAG used for comparison
│   ├── evaluation.py            metrics, LLM judge, comparison tables, repeated runs
│   └── stress.py                20 stress-test cases with automatic checks
├── tests/                       33 pytest unit tests (run offline)
├── results/                     summary, retrieval steps, per question, stress tests, latency, repeatability (CSV)
├── storage/                     Chroma builds + index_info.json   (not committed)
├── logs/                        feedback.jsonl                    (not committed)
├── data/                        course material                   (not committed)
├── .env.example                 settings template
├── pyproject.toml · uv.lock · .python-version · requirements.txt
└── README.md
```

---

## 8. Tech stack

| Component | Choice | Why |
|---|---|---|
| Environment | uv + Python 3.14 | Fast, reproducible installs with a lock file |
| Framework | LangChain | `Chroma`, `ChatOpenAI`, `OpenAIEmbeddings`, `MarkdownHeaderTextSplitter`, structured output, tool calling |
| LLM | `gpt-4o-mini` | Cheap and good at following "answer only from the sources" |
| Embeddings | `text-embedding-3-large` | Strong retrieval quality; under one US cent for the whole knowledge base |
| Vector database | Chroma (persistent) | Metadata `where` filters for version and audience control |
| Keyword search | `rank-bm25` | Exact terms such as branch names and "NCB" |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Free, local, 90 MB, fast on a laptop CPU |
| UI | Gradio 6 | Chat, login, mode switch, feedback buttons |
| Tests | pytest | 33 offline unit tests for the safety logic |

---

## 9. Limitations and next steps

- **Full recall 88.9%:** 2 of 18 multi-document questions still miss their second document. Splitting two-part
  questions into two searches (query decomposition) would help.
- **Reranker calibration:** MiniLM orders chunks well but its absolute scores are low for long questions. A larger
  cross-encoder on a GPU, or a hosted reranker, would give better-calibrated scores.
- **A small exam:** 20 questions (plus our 20 stress tests) is still a small sample, even run 3 times; a larger test
  set would give firmer numbers.
- **Latency:** searched answers take about 5–6 s on a laptop CPU; running the rewrite and guardrail calls in parallel,
  or with a smaller model, would bring this down.
- **Authentication:** the demo logins are for class only.
- **Deployment (B3):** not done, because a public Hugging Face Space would publish the copyrighted knowledge base.

---

*© 2026 knowledge base and evaluation set: Noob Dev (Pvt) Ltd. They are not included in this repository.*