# Stage 07: Retrieval-Augmented Generation

Give each answer permitted source evidence, and when an answer goes wrong, find out
whether the search or the answer-writing step is to blame.

**Previous:** [Stage 06 · LLM Fine-Tuning](../06-llm-finetuning/README.md)

**Current:** Stage 07 · RAG

**Next:** [Stage 08 · LLM Evaluation](../08-llm-evaluation/README.md)

## Stage Boundary: Learned Behavior Is Not Request-Time Evidence

Stage 06 changed **learned behavior**: fine-tuning altered how the model tends to respond. Stage 07
adds **request-time evidence**: retrieval selects current, authorized passages for this particular
question. One cannot substitute for the other.

| Bridge case | What you observe | What it means |
| --- | --- | --- |
| Good model, bad retrieval | A capable model gives a fluent, well-formed answer from the wrong passage | The answer can be wrong even when generation behavior is healthy; repair retrieval before retraining the model |
| Same model, oracle context | Supplying the labeled gold passage repairs the answer | The oracle-context gain localizes the bottleneck to retrieval; it is diagnostic evidence, not a deployable retrieval strategy |
| Same model, oracle context, no repair | The answer stays unsupported or incorrect | Retrieval was not the controlling defect; inspect context use, answer construction, or the evaluator |

## Setup

Creates this chapter's `.venv`, installs the packages and registers the `learning-07-rag`
notebook kernel, then assigns that kernel to all three notebooks. Run once, then pick that kernel.
[setup.ps1](setup.ps1) (Windows) · [setup.sh](setup.sh) (Linux/macOS) · [requirements.txt](requirements.txt)

## Main lessons, in order

This three-notebook sequence separates retrieval theory, pipeline implementation, and
retriever-versus-generator failure localization.

### 01A — When one search signal lies

Matching words and matching meaning each miss useful passages in different ways. Shows where
each one fails, then combines their result lists so one signal covers the other's blind spot.
[Notebook](01a-hybrid-retrieval-theory.ipynb)

### 01B — Build the authorized search pipeline in PyTorch

Builds a two-signal search pipeline, combines result ranks, reorders the best candidates, and
enforces which passages the caller is allowed to see before anything reaches an answer.
[Notebook](01b-hybrid-retrieval-lab.ipynb)

Short handwritten notes shared by 01A and 01B: how to combine search signals without confusing
"relevant" with "allowed to read".
[Theory notes](notes/01-hybrid-retrieval-theory.md)

### 02 — Which step caused the bad answer?

Hands the model the known-good passage to tell a search failure apart from an answer-writing
failure, and keeps one evidence record per question for the next stage.
[Notebook](02-rag-failure-localization-and-evaluation.ipynb)

How swapping in controlled sources points to the layer responsible for a bad answer.
[Theory notes](notes/02-rag-failure-localization-and-evaluation-theory.md)

There are no optional lessons in this chapter.

The theory notebook owns lexical-versus-dense failures, RRF intuition, candidate ceilings,
Recall@K/MRR, authorization ordering, and support boundaries. The lab owns the PyTorch encoder,
fusion sweeps, reranking, degraded mode, telemetry, and manifests. The final notebook owns
per-query RAG diagnosis and oracle-context ablation; general judge bias, hallucination detection,
and calibration remain in [`../08-llm-evaluation/`](../08-llm-evaluation/).

## Handoff to Stage 08: Preserve the Evidence Chain

Do not hand Stage 08 one blended "RAG score." Preserve the causal chain:

| Evidence link | Question the next stage must answer |
| --- | --- |
| Retrieval recall | Did the required evidence enter the candidate set? |
| Context support | Does the selected context support the answer's atomic claims? |
| Claim attribution | Which source supports each claim, and which claims remain unsupported or contradictory? |
| Confidence and risk routing | Given calibrated confidence and claim risk, may the system answer, abstain, or require review? |

Healthy downstream signals cannot average away a broken upstream link. Stage 08 turns these
per-query records into versioned evaluators and decision thresholds.

## Code layout

The small fixed set of policy passages and test questions, word splitting, seeding, and the
shared teaching caveat used by all three notebooks. The notebooks keep each teaching mechanism
visible rather than hiding the pipeline behind an end-to-end helper.
[lib/rag_shared.py](lib/rag_shared.py)

Diagrams and animations shown in the lessons and notes.
[images/](images/)

## Continue Into Operations

This chapter owns retrieval, citation, refusal, authorization, and retriever-versus-generator
diagnosis. Continue with:

- [FDE: Data Onboarding and Contracts](../12-role-based-tracks/fde/03-data-onboarding-and-contracts/README.md)
	for source ownership, parsing, quality, ACL, lineage, sync, and deletion decisions;
- [RAG Knowledge Pipeline](../../projects/rag-knowledge-pipeline/README.md) for the independently
	deployable local ingest, vectorization, and serving boundaries;
- [Databricks Index Operations](../../projects/rag-knowledge-pipeline/databricks/indexing/OPERATIONS.md)
	for the remote governed-record and Direct Vector Access source assets;
- [Riverside architecture](../../projects/riverside-ai-platform/docs/architecture.md) for the
	contract boundary between the Databricks data plane and Azure serving composition.

The local project and remote Databricks source assets are distinct paths. The remote assets exist,
but workspace identity, Unity Catalog, Delta merge, vector filtering, deletion, latency, and cost
remain **live-unvalidated** in Azure Databricks.
