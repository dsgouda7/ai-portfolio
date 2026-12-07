# Agentic AI Platform System Design

An optional architecture reference that sits beside the Stage 10 notebooks. The notebooks prove
each mechanism on OrderFlow fixtures; these documents zoom out to the platform around them: who
may approve a side effect, where state lives, and how a failed run is explained and undone.

Read the whole-platform overview first, then deepen the component you need. None of these
documents is a prerequisite for the main route, and none of them is executed evidence.

Diagrams use AI-generated component illustrations with text-first layouts, descriptive alt text,
and checked labels and connections. They explain architecture, not measured deployment results.

**Back to:** [Stage 10 — Agentic AI](../README.md)

## Start here

The master map of the platform. Separates what a model proposes from what the surrounding system
may authorize and record, and links every capability to the component document that designs it.
[Designing an Agentic AI Platform](system-design.md)

## Component deep-dives

What makes a system "agentic": a fixed workflow versus a model-directed one, and which components
keep control either way.
[01 — Foundations of Agentic Systems](01-foundations-of-agentic-systems.md)

How an agent definition becomes a versioned, running execution, with explicit lifecycle and
rollout boundaries.
[02 — Agent Lifecycle & Runtime](02-agent-lifecycle-and-runtime.md)

Registering reusable tools, MCP servers, and skills so discovery cannot bypass version checks or
action permissions.
[03 — Tool, MCP & Skill Registry](03-tool-mcp-and-skill-registry.md)

Changing model providers without scattering provider-specific behavior through every prompt and
tool.
[04 — Model Gateway & LLM Providers](04-model-gateway-and-llm-providers.md)

Persisting plans, observations, approvals, and versions so a run can be explained and replayed
after a restart.
[05 — State Management & Memory](05-state-management-and-memory.md)

Detecting repeated behavior and enforcing time, token, and spending limits even when the model does
not stop itself.
[06 — Non-Determinism, Loops & Termination](06-non-determinism-loops-and-termination.md)

Evaluating a multi-step path when the final answer alone cannot reveal a wrong decision or tool call.
[07 — Agent Evaluation Frameworks](07-agent-evaluation-frameworks.md)

Tracking whether an agent is making useful decisions, not merely whether its service is online.
[08 — Observability, Tracing & Agent Health](08-observability-tracing-and-health.md)

How specialists exchange messages, converge on a result, and keep attribution for each decision.
[09 — Multi-Agent Communication Patterns](09-multi-agent-communication-patterns.md)

Handling partial tool failures with recorded compensating actions when earlier side effects cannot
simply be undone.
[10 — Recoverability, Rollbacks & the Saga Pattern](10-recoverability-rollbacks-and-saga.md)

Enforcing action permissions and audit trails even when untrusted text tries to redirect the agent.
[11 — Governance, Guardrails & Security](11-governance-guardrails-and-security.md)

Bounding concurrent executions while keeping customer data, cost limits, and operational evidence
separate.
[12 — Production Scale & Capacity](12-production-scale-and-capacity.md)

How two workflow frameworks represent control, state, and execution responsibilities in code.
[13 — Semantic Kernel vs. LangGraph](13-semantic-kernel-vs-langgraph.md)

## Folders

The architecture infographics embedded in the documents above.
[img/](img/)
