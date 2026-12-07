# Systems Composition: From Model Server to Reliable Service

Find which boundary prevents added replicas from improving long waits.

**Previous:** [Inference Systems](../07-inference-systems/inference-systems.ipynb) and [LLM Gateway](../../09-llm-gateway/README.md)  
**Current:** Required systems-composition bridge  
**Next:** [Azure Operational LLM Serving](../10-azure-operational-llm-serving/README.md)

For actual pretrained-model measurements, first use the
[real GPU serving lab](../07-inference-systems/real-llm-serving-lab.ipynb).
It distinguishes per-request context limits, shared KV capacity, and the number
of actively scheduled sequences. None of those alone bounds the waiting HTTP queue:
that unresolved problem motivates the composition work here.

Adding replicas sounds like a serving fix. It is not a fix when an upstream concurrency gate still
serializes requests, when queues grow without admission control, or when no layer owns the signal
that should trigger scaling.

This short chapter composes the mechanisms that earlier chapters taught separately:

```text
model artifact
-> model server
-> replica and process topology
-> scheduling and batching
-> KV-memory capacity
-> admission and backpressure
-> autoscaling
-> gateway interaction
-> observability and SLOs
-> deployment and rollback
```

## Chapter Contract

| Contract | Requirement |
|---|---|
| Failure being repaired | Replica count changes, but tail latency and queue growth do not improve |
| Prerequisites | Stage 09 gateway contracts and Stage 11 inference-system mechanics |
| Predict | Decide whether three replicas help while gateway concurrency remains one |
| Implement | Run the deterministic queue fixture under four topology and admission policies |
| Inspect | Compare accepted work, p50/p95 latency, queue wait, throughput, and utilization |
| Prove | Show that replica count is ineffective behind a serializing gate, then bound accepted queue wait |
| Evidence class | `LOCAL_FIXTURE`: mechanics demonstrated; production capability and live behavior remain unvalidated |

## What's in this folder

### The lab: when more replicas do not fix tail latency

Does adding two more replicas help when the gateway still lets only one request
through at a time? Runs a small, repeatable burst of requests through four queue
and admission policies and compares the waits, so you can see when extra replicas
sit idle behind a one-at-a-time gate.
[Notebook](systems-composition-lab.ipynb)

### Theory notes

The same story in short prose, without code: why who owns the queue, the
admission limit, and the scaling signal must agree before extra replicas can help.
[Theory notes](notes/systems-composition-theory.md)

The lab uses a deterministic synthetic burst and Python's standard library. It does not benchmark a
real model server, reproduce continuous batching, predict a cloud autoscaler, or establish a
production SLO.

## Completion Evidence

Retain:

- your prediction for the constrained three-replica case;
- the four-scenario metric table;
- the ownership decision for gateway, model server, platform, and release control;
- the transfer run with one changed burst size;
- one sentence explaining which conclusion the fixture supports and which production claim it does
  not support.

Only then continue to the Azure-shaped operational chapter, where the same ownership boundaries are
exercised through readiness, deadlines, idempotency, telemetry, and release gates.
