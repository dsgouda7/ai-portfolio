# Stage 11 — AI Infrastructure

Locate memory, computation, queue, and ownership limits before changing a training or serving system.

**Previous:** [Stage 10 — Agentic AI](../10-agentic-ai/) · **Current:** Stage 11 — AI Infrastructure · **Next:** [Stage 12 — Role-Based Tracks](../12-role-based-tracks/)

**What this covers:** The engineering that makes large language models practical at scale — GPU hardware architecture, training infrastructure, and inference systems.

**Target learner:** Someone who has finished Stages 04-09 and understands Transformers, training, fine-tuning, RAG, evaluation, and LLM gateways at a mechanistic level, and now wants to understand *why* these systems behave the way they do at the hardware level and how to optimize them in production.

**Prerequisites:** [Stage 04 — Transformers](../04-transformers/) through [Stage 09 — LLM Gateway](../09-llm-gateway/).

---

## Lessons in order

All ten lessons are required; there are no optional lessons in this stage. Each
folder has its own `requirements.txt` and setup scripts.

### 01 — GPU hardware foundations

An $80k/month model bill: which graphics card is worth buying? Compares arithmetic
speed with memory movement to show which hardware limit a workload actually hits
(memory hierarchy, roofline model, warps, coalesced reads).
[Notebook](01-gpu-hardware/gpu-hardware-foundations.ipynb)

### 02 — Mixed precision and memory math

Which models fit on one A10G, and at what precision? Adds up model memory and
compares number formats (fp16, bf16, loss scaling, gradient checkpointing) before
deciding what fits on a card.
[Notebook](02-mixed-precision/mixed-precision-and-memory.ipynb)

### 03 — PyTorch profiling

A training step takes 45 seconds: where does the time go? Reads an operation
timeline to find the real bottleneck, compute-bound or memory-bound, before trying
a speedup such as `torch.compile`.
[Notebook](03-profiling/pytorch-profiling.ipynb)

### 04 — FlashAttention internals

Why does attention eat 60% of the step at sequence length 512? Processes the
score table in small tiles instead of moving one huge table through slow memory
(tiling, online softmax, SDPA dispatch).
[Notebook](04-flash-attention/flash-attention-internals.ipynb)

### 05 — Distributed training

A 70B model and four A100s: which way to split the work? Compares dividing the
examples, the model state and the computation across devices (DDP, FSDP, tensor
and pipeline parallelism) while counting the communication cost.
[Notebook](05-distributed-training/distributed-training.ipynb)

### 06 — Quantization in depth

How do you fit the model on a 16 GB laptop without breaking it? Stores model
numbers with fewer bits (int8, GPTQ, AWQ, GGUF, NF4) and measures what that costs
in accuracy and saves in memory.
[Notebook](06-quantization/quantization-in-depth.ipynb)

### 07 — Inference systems and real GPU serving

Toy mechanisms are not a capacity forecast. First reuses earlier token
calculations and shares serving work across requests in a small model; then
serves a pinned public model with vLLM and measures real cache memory, context
limits, concurrency and prefix reuse (Linux/NVIDIA required; GPU results are not
validated in source).
[Folder guide](07-inference-systems/README.md) · [Mechanisms notebook](07-inference-systems/inference-systems.ipynb) · [Real GPU serving lab](07-inference-systems/real-llm-serving-lab.ipynb) · [Theory notes](07-inference-systems/notes/real-llm-serving-lab-theory.md)

### 08 — Custom kernels with Triton

Already at 87% of peak memory bandwidth: can you write the kernel in Python?
Writes small GPU programs and measures how block sizes, fused steps and
autotuning change memory movement and run time.
[Notebook](08-triton-kernels/triton-kernels.ipynb)

### 09 — Systems composition

Three replicas, same slow p95: which boundary is withholding capacity? Finds
whether a gateway gate, an unowned queue or a missing scaling signal stops added
replicas from shortening long waits.
[Folder guide](09-systems-composition/README.md)

### 10 — Azure operational LLM serving

Turns a fine-tuned adapter into a bounded service and tests its contract locally
(readiness, admission, deadlines, retries, duplicate requests, telemetry,
blue/green release) before mapping it to Azure services.
[Folder guide](10-azure-operational-llm-serving/README.md)

Chapter 07's [real GPU lab](07-inference-systems/real-llm-serving-lab.ipynb) serves an
unchanged pretrained model; fine-tuning is not a prerequisite. It is authored for
Linux/WSL and NVIDIA hardware, with GPU results explicitly unvalidated on the
authoring machine. Its portable HTTP/protocol tests are fixtures, not GPU benchmarks.

Chapter 09 is the required systems-composition bridge between isolated inference mechanisms and an
operational service. Its deterministic queue fixture demonstrates mechanics, not production
capacity.

Chapter 10 is an authored, locally executed Azure-shaped bridge. It uses substituted model work and does not
emulate Azure control planes; Azure ML, APIM, Entra, Monitor, networking, quota, autoscaling,
regional capacity, and cost remain **live-unvalidated**.

---

## Entry Points

- **Start at Ch1** if you want to understand GPU hardware from scratch
- **Start at Ch2** if you already understand GPU architecture and want memory optimization
- **Start at Ch6** if you just want to deploy a model on consumer hardware
- **Start at Ch9** if you can already explain inference mechanics and need to compose gateway,
  server, scaling, telemetry, and rollback ownership
- **Start at Ch10** only when you can produce the Chapter 09 composition evidence or equivalent:
  a queue diagnosis, an admission/backpressure decision, scaling signals tied to the complaint, and
  a compatible deployment/rollback identity

### What a shortcut skips, and what earns it

A shortcut changes your reading order, not the required capability or the canonical Stages 01–11 foundation. Retain the readiness evidence with its command or method, input/release identity, environment, date, reviewer, limitations, and revalidation trigger. An expected-output table or copied source is not a run.

| Entry | Material you are not replaying | Evidence to show before taking the shortcut | If evidence is missing |
|---|---|---|---|
| Ch1 | Nothing within this stage | Explain attention, training versus inference, held-out quality, and gateway request controls from the stated Stage 04–09 prerequisites | Return to the owning foundation stage |
| Ch2 | Ch1 hardware, memory hierarchy, and bandwidth/compute limits | Use one named device/workload to explain whether bytes moved or arithmetic is the binding limit; distinguish measured timing from a roofline estimate | Read Ch1 |
| Ch6 | Ch1–05 hardware, precision, profiling, attention IO, and distributed training | Supply a dtype/byte memory calculation, a separate runtime/cache reserve, and a fixed held-out quality baseline for the target runtime; training-scale topics remain owed if your work needs them | Read Ch1–03 for missing memory or measurement evidence; Ch4–05 for attention or training claims |
| Ch9 | Ch1–08 device and inference mechanisms, not their evidence obligations | Explain prefill versus decode, KV-cache memory, TTFT versus TPOT, and a bounded gateway retry/deadline policy; attach a named workload measurement or explicitly labeled fixture demonstration | Read Ch7 and the Stage 09 gateway lab; use Ch1–03 when hardware measurements are missing |
| Ch10 | Ch1–08 mechanisms and a replay of Ch9 only when equivalent composition evidence already exists | Retain the queue diagnosis, admission decision, complaint-linked scaling signal, and compatible release/rollback identity listed above; identify which live-serving tests remain unrun | Complete Ch9; a local fixture never waives the live Azure gates |

Passing a shortcut check authorizes the named learning exercise only. CPU fallbacks, reference timings, modeled capacity, and local fixture results keep those labels; none certifies a GPU deployment or production service.

---

## Conceptual and Operational Links

The conceptual owners remain in the learning tracks: [fine-tuning](../06-llm-finetuning/README.md)
owns adaptation evidence, [LLM gateways](../09-llm-gateway/README.md) own application-facing
request control, and Chapters 06-07 here own artifact and inference mechanics.

Use these operational surfaces after the concepts:

- [Systems Composition](09-systems-composition/README.md) for the required ownership and
	queue/admission bridge;
- [Azure Operational LLM Serving](10-azure-operational-llm-serving/README.md) for the local,
	failure-first serving bridge;
- [Riverside AI Platform documentation](../../projects/riverside-ai-platform/docs/README.md) for
	the Azure production profile and explicit live-validation boundary;
- [Riverside Azure ML assets](../../projects/riverside-ai-platform/azureml/README.md) and
	[APIM gateway assets](../../projects/riverside-ai-platform/apim/README.md) for inspectable
	deployment surfaces, not proof of deployment;
- [AI Engineer route](../12-role-based-tracks/ai-engineer/README.md) for the broader data-to-feedback production loop,
	or the [FDE route](../12-role-based-tracks/fde/README.md) for customer rollout and operational handoff.

---

## Setup

```bash
cd learning/11-ai-infrastructure
pip install torch>=2.0 numpy matplotlib transformers
# Chapter-specific: see each chapter's requirements.txt
```

The mechanism notebooks provide CPU/reference paths with their evidence limits.
The real GPU serving lab deliberately requires Linux/WSL and a CUDA-visible NVIDIA
GPU: use its separate `setup-serving.sh` and `.venv-serving`. It fails explicitly
on unsupported hardware instead of substituting reference timings for live results.
