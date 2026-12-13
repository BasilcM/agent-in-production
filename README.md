# agent-in-production

A small, complete, **production-shaped AI agent**: the agent loop, typed tools, model routing, an MCP server, a stateless API behind a load balancer, queue workers, and Kubernetes autoscaling with HPA and KEDA.

It's the companion code for the article series **"AI Agents, From Vibe Code to Production"** by [Basil Chacko Mathew](https://basilchackomathew.com):

1. Vibe coding built the demo. Who's building the system?
2. Build an AI agent from scratch (no framework)
3. Choosing models for agents
4. Architecting an agent ecosystem: MCP, A2A and multi-agent patterns
5. Shipping agents to production: load balancing and autoscaling

Everything runs offline with a scripted model, so you can try it without an API key, then switch to Claude or any OpenAI-compatible endpoint (OpenAI, vLLM, Ollama, OpenRouter) with one env var.

```
            ┌──────────────┐        ┌────────────────────┐
 clients ──▶│ load balancer │──────▶ │ API x N (stateless)│── POST /v1/chat ──▶ agent (sync, ≤30 s)
            └──────────────┘        └─────────┬──────────┘
                                              │ POST /v1/tasks
                                              ▼
                                     ┌─────────────────┐   backlog   ┌──────────┐
                                     │ Redis Streams    │───────────▶ │  KEDA    │
                                     │ (queue + state)  │             └────┬─────┘
                                     └────────┬────────┘                   │ replicas
                                              ▼                            ▼
                                     ┌─────────────────────────────────────────┐
                                     │ workers x M  (8 tasks each, async)       │──▶ LLM provider(s)
                                     └─────────────────────────────────────────┘    tools / MCP
```

## Quick start

```bash
pip install -r requirements.txt
pytest -q                                   # 13 tests, no network needed

# run one API + one worker against a local Redis
redis-server --daemonize yes
uvicorn api.main:app --port 8000 &
python -m worker.main &

curl -s localhost:8000/v1/chat -H "Authorization: Bearer dev-key" \
  -H "Content-Type: application/json" -d '{"message":"what is 19*23"}'
# {"answer":"The answer is 437.","status":"done","steps":2,"model":"claude-haiku-5-5",...}
```

Use a real model:

```bash
export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-ant-...
# or any OpenAI-compatible server:
export LLM_PROVIDER=openai OPENAI_BASE_URL=http://localhost:11434/v1 MODEL_FAST=qwen3.5:9b
```

Compare models on your own tasks (Part 3):

```bash
python scripts/eval.py --provider anthropic --models claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5
```

## Full stack with Docker Compose

nginx load balancer → 3 API replicas → Redis Streams ← workers:

```bash
docker compose -f deploy/compose/docker-compose.yml up --build
docker compose -f deploy/compose/docker-compose.yml up -d --scale worker=6
python scripts/loadtest.py --url http://localhost:8080 --tasks 400
```

Measured on a small 2-vCPU VM running the same topology (nginx `least_conn` → 3 API replicas → Redis Streams → workers), with the scripted model at 1.5 s per call (2 model calls per task) and 8 concurrent tasks per worker:

| Workers | Throughput | p50 task latency | p95 task latency |
|---|---|---|---|
| 2 | 5.3 tasks/s | 39 s | 72 s |
| 6 | 14.5 tasks/s | 15 s | 24 s |

Crash test: 3 workers killed with `SIGKILL` and 1 stopped with `SIGTERM` mid-run, 200 of 200 tasks still finished (orphaned tasks reclaimed with `XAUTOCLAIM`).

## Kubernetes

```bash
helm install keda kedacore/keda -n keda --create-namespace
kubectl apply -f deploy/k8s/config.yaml -f deploy/k8s/api.yaml -f deploy/k8s/worker.yaml
```

- **API**: rolling updates with zero unavailable, readiness/liveness probes, `preStop` drain, zone spreading, PDB, HPA on CPU + in-flight requests.
- **Workers**: KEDA `ScaledObject` on Redis Streams consumer-group lag, long termination grace period so running tasks finish.

## Layout

```
agent/
  core.py        the agent loop with step / token / time budgets
  tools.py       typed tool registry: schemas, validation, timeouts, approvals
  providers.py   Anthropic, OpenAI-compatible and scripted providers
  router.py      cheap-first model routing with escalation on retry
  queue.py       Redis Streams queue, idempotency, backlog metric
api/main.py      FastAPI: auth, rate limit, sync chat, async tasks, metrics, probes
worker/main.py   consumer-group worker: concurrency, retries, DLQ, crash recovery, graceful stop
mcp_server.py    the same tools exposed over MCP
deploy/          docker compose + nginx, Kubernetes manifests (HPA, KEDA, PDB, Ingress)
scripts/         load test, model eval (compare models on your own tasks)
evals/           sample eval tasks (JSONL)
tests/           pytest suite
```

## What this is not

A teaching reference, not a framework. Before real traffic, add: persistent conversation memory, real auth (OIDC/JWT), tracing (OpenTelemetry), evals in CI, secrets from a secret manager, and a security review of every tool.

MIT licensed.
