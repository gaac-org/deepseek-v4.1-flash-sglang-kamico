# Open Agentic Session Protocol (OASP) — Formal Specification

- **Document Identifier:** `OASP-SPEC-1.0-DRAFT`
- **Protocol Version String:** `oasp/1.0-draft`
- **Status:** Draft Standard *(protocol contract remains draft until at least two independent inference engines pass Milestone 1 conformance)*
- **Date:** 2026-12-12
- **Editors:** OminiX AI Infrastructure Working Group
- **Machine-Readable Artifacts:**
  - JSON Schema (Draft 2020-12): [`oasp-1.0-draft.schema.json`](./oasp-1.0-draft.schema.json)
  - Milestone 1 Conformance Suite: [`conformance-phase1.json`](./conformance-phase1.json)

---

## Abstract

The **Open Agentic Session Protocol (OASP)** is a JSON-RPC 2.0 session, memory, and scheduling protocol connecting **agent runtimes** (orchestrators, coding agents, multi-agent fleets, voice pipelines) to **local and LAN/RDMA inference engines and gateways**. Existing open protocols cover Agent-to-UI (**OUP / AG-UI**), Agent-to-Tools (**MCP**), and Agent-to-Agent (**A2A**), while the Agent-to-Inference boundary has remained limited to stateless completion RPCs (`/v1/chat/completions`) or opaque linear response chains (`/v1/responses`).

OASP defines four protocol primitives for same-host IPC and local-network inference clusters: hierarchical key-value (KV) cache context handles, priority and deadline-scheduled tasks, explicit-boundary correlated task groups, and server-pushed engine telemetry, all governed by principal-scoped access control.

---

## 1. Conformance Notation and Versioning (Normative)

The key words **"MUST"**, **"MUST NOT"**, **"REQUIRED"**, **"SHOULD"**, **"SHOULD NOT"**, **"RECOMMENDED"**, **"NOT RECOMMENDED"**, **"MAY"**, and **"OPTIONAL"** in this document are to be interpreted as described in BCP 14 ([RFC 2119](https://www.rfc-editor.org/rfc/rfc2119), [RFC 8174](https://www.rfc-editor.org/rfc/rfc8174)) when, and only when, they appear in all capitals, as shown here.

Sections marked **(Normative)** define conformance requirements. Sections and appendices marked **(Informative)** provide background, examples, or implementation reports and do not impose conformance obligations.

### 1.1 Protocol Versioning Policy

1. The client and server MUST declare a `protocol` version string (`"oasp/1.0-draft"` for this draft) in every `oasp/hello` handshake.
2. Implementations MUST gate additive extensions within a major protocol line behind capability profile identifiers negotiated in `oasp/hello` (§5).
3. Implementations MUST NOT advertise the `"oasp/1.0"` protocol string until at least two independent inference engine implementations pass all `oasp.core.v1` test cases in the Milestone 1 conformance suite (`conformance-phase1.json`). Any implementation advertising an L1 profile (`oasp.sched.v1` or `oasp.group.v1`) MUST also pass all test cases tagged with that profile.
4. Experimental extensions MUST carry a `-exp` suffix in their profile identifier (for example, `oasp.ctx.compose.v1-exp`) and MUST NOT be required for core conformance.

### 1.2 Progressive Conformance Profiles

Clients declare requested profiles in `oasp/hello`. Servers MUST return the supported subset in `accepted_profiles`.

| Profile ID | Tier | Normative Scope |
|---|---|---|
| `oasp.core.v1` | **L0 (Core)** | Handshake (`oasp/hello`), context tree handles (`ctx.fork`, `ctx.inspect`, `ctx.drop`), idempotent task submission (`task.submit`, `task.cancel`), bounded replay (`task.attach`, `-32013`), streaming `task/event`, and principal ACL enforcement (`-32003`) (§3–§8.1, §8.4, §13). |
| `oasp.sched.v1` | **L1 (Scheduling)** | Workload classes, priorities (`0..=255`), split TTFT and completion deadlines, `task.reprioritize`, KV residency leases and hints (`ctx.pin`, `ctx.unpin`, `ctx.hint`), preemption modes, starvation floor (`wrr_floor`), and `engine/state` telemetry (§7.2, §8.2–§8.3, §10.1, §11). |
| `oasp.group.v1` | **L1 (Groups)** | Explicit-boundary task groups (`group.create`, `group.seal`, `group.status`, `group.cancel`), `all`/`quorum`/`race` policies, late-submit rejection (`-32014`), unreachable-quorum failure, `straggler_boost`, and single-flight prefix coalescing (§9). |
| `oasp.cluster.v1` | **L2 (Cluster)** | Multi-replica `kv/residency` notifications, KV-locality placement, and mid-decode `task.pause` / `task.resume` with host-memory state checkpointing (§8.5, §10.2, §11.3). |
| `oasp.multimodal.v1` | **L2 (Multimodal)** | Unified `modality` (`llm`, `vlm`, `asr`, `tts`, `embed`), WebSocket binary frames, local media references (`shm://`, `file://`, `blob://`), and cross-modality GPU arbitration (§3.3–§3.4). |
| `oasp.ctx.compose.v1-exp` | **Experimental** | Non-prefix modular KV block composition (`ctx.compose`) with disclosed selective attention recomputation (§7.3). |

---

## 2. Terminology and Architectural Model

### 2.1 Terminology and Abbreviations (Normative)

- **Client:** An agent runtime, orchestrator, CLI, or SDK initiating an OASP connection and issuing JSON-RPC requests.
- **Server:** An OASP listener terminating a client connection—either an Inference Engine directly or a Gateway fronting one or more engines.
- **Inference Engine:** A serving process executing model prefill, decode, KV-cache tiering, and hardware-level scheduling on local or clustered accelerators.
- **Gateway:** An optional coordination proxy handling principal authentication, access control, multi-replica placement, and OpenAI HTTP compatibility.
- **Principal (`principal_id`):** An authenticated caller identity derived from OS peer credentials or transport authentication, used for handle ownership, ACL checks, and privilege ceilings.
- **Handle:** A server-assigned opaque identifier (`ctx_id`, `task_id`, or `group_id`) valid within a single `engine_epoch_id`.
- **Admission Window:** A single scheduler admission decision cycle in which one waiting task is selected for execution.
- **Abbreviations:**
  - **ACL:** Access Control List.
  - **BPE:** Byte-Pair Encoding (subword tokenization).
  - **EDF:** Earliest-Deadline-First scheduling.
  - **IPC:** Inter-Process Communication.
  - **KV:** Key-Value (Transformer attention cache).
  - **mTLS:** Mutual Transport Layer Security.
  - **NDJSON:** Newline-Delimited JSON.
  - **RDMA:** Remote Direct Memory Access.
  - **RoPE:** Rotary Position Embedding.
  - **SJF:** Shortest-Job-First tie-breaking.
  - **TP:** Tensor Parallelism.
  - **TTFT:** Time to First Token (latency from `task.submit` receipt to first emitted token or prefill completion).
  - **UDS:** Unix Domain Socket.
  - **WRR:** Weighted Round-Robin.

### 2.2 Four-Boundary Agent Ecosystem (Informative)

| Boundary | Open Standard | Primary Responsibility |
|---|---|---|
| Agent ↔ UI | **OUP / AG-UI** | Streaming user interfaces, approval prompts, transcript replay |
| Agent ↔ Tools | **MCP** | Tool discovery, sandboxed execution, external resource access |
| Agent ↔ Agent | **A2A** | Cross-agent delegation, artifact exchange, peer handoff |
| **Agent ↔ Inference** | **OASP** *(this spec)* | **KV context trees, priority and deadline scheduling, correlated task groups, multimodal arbitration, engine telemetry** |

### 2.3 Split Control Plane (Informative)

OASP separates cluster coordination from hardware execution:

- **Inference Engines** own low-latency hardware scheduling: priority and EDF queue ordering, starvation floors, chunk-level prefill preemption, L1/L1.5/L2 KV slab tiering, single-flight prefix coalescing, and tensor-parallel collectives.
- **Gateways** own principal authentication, handle ACLs, privilege ceilings, cross-replica KV-locality placement (`kv/residency` and `engine/state`), multi-replica group coordination, cross-modality arbitration, and OpenAI HTTP compatibility adapters (§12).

A client MAY connect directly to an inference engine over a protected same-host UDS, or to a cluster gateway over UDS or WebSocket.

---

## 3. Transport Bindings and Wire Framing (Normative)

### 3.1 JSON-RPC 2.0 Message Framing

All OASP control messages MUST conform to **JSON-RPC 2.0** (`"jsonrpc": "2.0"`):

- **Requests** MUST contain `"jsonrpc": "2.0"`, `"id"` (string or integer), `"method"`, and `"params"` (object). The server MUST reply with a matching `"id"` and either `"result"` or `"error"`.
- **Notifications** MUST contain `"jsonrpc": "2.0"`, `"method"`, and `"params"`, and MUST omit `"id"`. The server MUST NOT send a response to a notification.
- Clients and servers MUST support **full-duplex multiplexed pipelining**: multiple requests MAY be in flight concurrently over a single connection, and notifications (`task/event`, `group/event`, `engine/state`, `kv/residency`) MAY interleave with RPC responses.

### 3.2 Same-Host Unix Domain Socket (`oasp+uds`)

- **Default paths:** Implementations SHOULD default to a deployment-configured path such as `unix:///run/oasp/oasp.sock` (system service) or `unix://$XDG_RUNTIME_DIR/oasp.sock` (user session).
- **Framing:** Compact single-line **NDJSON**. Each JSON-RPC 2.0 object MUST be serialized without unescaped newlines and terminated by a single LF (`0x0A`) byte.
- **Maximum frame size:** Implementations SHOULD support frames of at least `16 MiB` and MUST advertise any stricter limit in `oasp/hello`.
- **Filesystem permissions:** The server MUST set socket file permissions to `0600` (owner-only) or `0660` (trusted service group). The server MUST NOT create world-readable or world-writable (`0666`) sockets.

### 3.3 LAN and Cluster WebSocket (`oasp+ws`)

- **Endpoint path:** `ws://<host>:<port>/v1/oasp/ws` (trusted LAN) or `wss://<host>:<port>/v1/oasp/ws` (TLS).
- **Subprotocol:** Clients SHOULD offer `Sec-WebSocket-Protocol: oasp.v1`, and servers SHOULD echo it when offered.
- **TCP options:** Clients and servers SHOULD enable `TCP_NODELAY`.
- **Framing:** Each JSON-RPC 2.0 message MUST occupy one complete WebSocket **Text** frame. Implementations supporting `oasp.multimodal.v1` MAY transmit raw audio or image payloads in WebSocket **Binary** frames prefixed by a 16-byte binary `blob_id` header referenced from JSON-RPC `params`.

### 3.4 Zero-Copy Local Media References (`oasp.multimodal.v1`)

Multimodal tasks on the same host MAY pass media references instead of inline base64 payloads:

- `shm://<name>?len=<bytes>`: POSIX shared memory object owned by the calling principal.
- `file://<abs_path>`: Regular file inside a server-allowlisted directory. The server MUST canonicalize the path and reject traversal outside allowlisted directories with `-32003` (`permission_denied`).
- `blob://<blob_id>`: Binary WebSocket frame previously transmitted on the same connection.

---

## 4. Security, Principals, Ownership, and Privilege Ceilings (Normative)

Because `ctx_id`, `task_id`, and `group_id` handles are server- or cluster-scoped and direct same-host connections bypass HTTP gateways, every server MUST resolve a caller **`principal_id`** and enforce handle ACLs and scheduling ceilings.

### 4.1 Principal Resolution

1. **Same-Host UDS:** The server MUST resolve peer credentials via OS kernel primitives (`SO_PEERCRED` on Linux; `LOCAL_PEERCRED` or `getpeereid` on macOS/BSD) and construct `principal_id = "unix:uid:<uid>"`.
2. **Gateway WebSocket or HTTP:** The server MUST derive `principal_id` from an authenticated credential (for example, Bearer token subject `"token:<id>"` or mTLS certificate SAN `"mtls:<subject>"`). In explicitly configured single-tenant loopback mode, the server MAY assign `"local-default"`.
3. **Direct Engine Exposure:** An inference engine listener without gateway authentication MUST bind only to loopback (`127.0.0.1` / `::1`) or a `0600`/`0660` UDS socket. Any listener bound to a non-loopback interface MUST enforce gateway authentication or an authenticated mTLS proxy.

### 4.2 Handle Ownership and Access Control Lists

1. Every `ctx_id`, `task_id`, and `group_id` MUST record its creating `owner_principal_id`.
2. Callers MAY attach an explicit ACL at creation time:
   ```json
   {
     "acl": {
       "share_with": ["token:worker-pool-a", "unix:uid:502"]
     }
   }
   ```
3. On any call to `ctx.inspect`, `ctx.pin`, `ctx.unpin`, `ctx.hint`, `ctx.drop`, `ctx.fork(parent_ctx_id=...)`, `task.attach`, `task.cancel`, `task.reprioritize`, `task.pause`, `task.resume`, `group.seal`, `group.status`, `group.cancel`, or `task.submit(ctx_id=..., group_id=...)`, the server MUST verify that the caller is:
   - the handle's `owner_principal_id`, OR
   - listed in the handle's `acl.share_with`, OR
   - a server-configured `oasp.admin` principal.
4. The server MUST reject unauthorized access with JSON-RPC error **`-32003` (`permission_denied`)**.

### 4.3 Scheduling and KV Privilege Ceilings

Each principal is governed by server-configured ceilings:

- `max_class`: Highest permitted workload class (`background < batch < agent < control < interactive`).
- `max_priority`: Maximum numeric priority (`0..=255`).
- `max_pinned_tokens`: Aggregate pinned KV token quota across active `ctx.pin` leases for the principal.
- `max_concurrent_tasks`: Maximum concurrent active tasks for the principal.
- `ceiling_policy`: `"clamp"` *(RECOMMENDED default)* or `"reject"`.

When a `task.submit` or `task.reprioritize` request exceeds `max_class` or `max_priority`:

- Under `"reject"`, the server MUST fail the request with **`-32003` (`permission_denied`)**.
- Under `"clamp"`, the server MUST cap the granted class and priority to the principal's ceilings, set `"clamped": true` in `effective_schedule`, and return the granted `{ "class", "priority", "preemptible", "clamped" }` object in the RPC result.

When `ctx.pin` would exceed `max_pinned_tokens`, the server MUST fail the request with **`-32003` (`permission_denied`)**.

---

## 5. Session Handshake: `oasp/hello` (Normative)

The client MUST send `oasp/hello` as the first request on every new connection before invoking any stateful method.

### 5.1 Request (`oasp/hello`)

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "oasp/hello",
  "params": {
    "protocol": "oasp/1.0-draft",
    "client": {
      "name": "octos",
      "version": "2.2.0"
    },
    "profiles": [
      "oasp.core.v1",
      "oasp.sched.v1",
      "oasp.group.v1"
    ],
    "binary_transports": ["ws_binary", "file_ref"],
    "telemetry": {
      "engine_state_interval_ms": 500,
      "kv_residency_push": true
    }
  }
}
```

### 5.2 Response (`oasp/hello`)

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "protocol": "oasp/1.0-draft",
    "engine_epoch_id": "ep_1796256800_9c2b7b",
    "principal_id": "unix:uid:501",
    "server": {
      "name": "ominix-api",
      "version": "1.2.0"
    },
    "accepted_profiles": [
      "oasp.core.v1",
      "oasp.sched.v1",
      "oasp.group.v1"
    ],
    "limits": {
      "replay_capacity_events": 2048,
      "replay_ttl_ms": 300000,
      "idempotency_ttl_ms": 900000,
      "max_class": "interactive",
      "max_priority": 255
    },
    "models": [
      {
        "id": "deepseek-v41",
        "modality": "llm",
        "context_window": 131072,
        "kv_tiers": ["l1", "l1.5", "l2"],
        "preemption_modes": ["pause_in_slot"],
        "supports_constraints": []
      }
    ],
    "engine_state": {
      "ts_ms": 1796256800123,
      "replicas": [
        {
          "id": "ds4f-0",
          "models": ["deepseek-v41"],
          "active_slots": 0,
          "max_slots": 8,
          "prefill_queue_tokens": 0,
          "starvation_policy": "wrr_floor",
          "preemption_mode": "pause_in_slot",
          "overload": false
        }
      ]
    }
  }
}
```

### 5.3 Epoch Semantics

The server MUST generate a new `engine_epoch_id` whenever the serving process restarts or drops its in-memory handle table. Upon observing a changed `engine_epoch_id` after reconnecting, the client MUST invalidate cached `ctx_id`, `task_id`, and `group_id` handles from prior epochs and reconstruct contexts via `ctx.fork`.

---

## 6. Durability, Idempotency, and Bounded Replay (Normative)

### 6.1 Disconnect vs. Process Restart Durability

OASP distinguishes **transport disconnect** from **engine process restart**:

| State / Object | Survives Socket Disconnect? | Survives Engine Restart? | Required Recovery Behavior |
|---|---|---|---|
| Active or recent `task_id` and event ring buffer | **YES** (for `replay_ttl_ms`, default `300,000 ms`, capped at `replay_capacity_events`, default `2,048`) | **NO** (new `engine_epoch_id`) | Reconnect and invoke `task.attach(task_id, after_seq)`. Treat `-32013` or a new epoch as reset. |
| `idempotency_key` deduplication table | **YES** (for `idempotency_ttl_ms`, default `900,000 ms`) | **NO** | Retrying `ctx.fork`, `task.submit`, or `group.create` with the same `(principal_id, method, idempotency_key)` returns the original handle with `"deduplicated": true`. |
| In-memory `ctx_id` (L1 / L1.5) and `group_id` | **YES** | **NO** | Recreate via `ctx.fork`; matching prefixes restore automatically from L2 NVMe when available. |
| Content-addressed L2 NVMe KV slabs | **YES** | **YES** (re-indexed at startup) | Restored on prefix match after restart (`kv_tier: "l2"` or engine-specific `"l2_striped_ssd"`). |

### 6.2 Submission Idempotency

1. `ctx.fork`, `task.submit`, and `group.create` accept an OPTIONAL string `idempotency_key` (RECOMMENDED: UUIDv4 or client-unique monotonic token, maximum 128 bytes).
2. The server MUST scope deduplication by `(principal_id, method, idempotency_key)`. Keys from different principals MUST NOT collide.
3. If a request with an identical `(principal_id, method, idempotency_key)` arrives within `idempotency_ttl_ms`, the server MUST NOT create a duplicate context, task, or group; it MUST return the original handle identifier with `"deduplicated": true`.
4. For `task.submit`, deduplication MUST also subscribe the calling connection to live `task/event` notifications for that `task_id`. The client MAY additionally call `task.attach(task_id, after_seq)` to replay missed events.

### 6.3 Atomic Replay-to-Live Handoff (`task.attach`)

Every `task/event` emitted for a `task_id` MUST carry a strictly monotonic 1-based integer `seq` (`1, 2, 3, ...`). The server MUST retain at least the most recent `replay_capacity_events` events for `replay_ttl_ms` after task completion.

When the server receives `task.attach({ "task_id": T, "after_seq": S })`:

1. The server MUST verify handle existence (`-32011`) and principal ACL authorization (`-32003`).
2. Under the task lock, let `earliest` be the smallest retained `seq` (or `latest + 1` if the buffer is empty) and `latest` be the largest emitted `seq`.
3. **Cursor expiration check:** If `latest > 0` and `((S > 0 && S + 1 < earliest) || (S == 0 && earliest > 1))`, the server MUST reject the call with **`-32013` (`replay_cursor_expired`)** and `"data": { "earliest_seq": earliest, "latest_seq": latest }`.
4. **Atomic registration:** Otherwise, **before releasing the task lock**, the server MUST register the connection as a subscriber with live-delivery watermark `min_live_seq = latest` and snapshot all retained events with `S < seq <= latest`.
5. The server MUST send the `task.attach` JSON-RPC result (`{ "task_id", "state", "replayed", "earliest_seq", "latest_seq" }`), emit the snapshotted events in strictly increasing `seq` order, and thereafter forward live events with `seq > latest`.

Provided the client reconnects within the same `engine_epoch_id` and before `after_seq` expires from the bounded replay buffer (`replay_capacity_events` and `replay_ttl_ms`), this handoff guarantees **zero dropped events and zero duplicated events**.

---

## 7. Context Management: `ctx.*` (Normative)

A `Context` (`ctx_id`) is an immutable KV-cache prefix handle organized in a parent-child tree, representing a tokenized sequence of system instructions, messages, and tool schemas.

### 7.1 `ctx.fork` (alias `ctx.create`)

Creates a context handle, optionally extending an existing `parent_ctx_id`.

- **Params:**
  - `parent_ctx_id` *(string, OPTIONAL)*: Parent context handle to inherit items, model, and tools from.
  - `items` *(array of message or item objects, OPTIONAL)*: Items appended to the parent (REQUIRED when `parent_ctx_id` is omitted). Item objects follow OpenAI Responses/Chat message conventions (`{ "role", "content" }` or `{ "type", ... }`).
  - `model` *(string, OPTIONAL)*: Target model identifier (inherited from parent if omitted).
  - `instructions` *(string, OPTIONAL)*: System instructions prepended when creating a root context.
  - `tools` *(array, OPTIONAL)*: Tool definitions bound into the prompt template.
  - `reasoning_effort` *(string, OPTIONAL)*: `"none" | "low" | "medium" | "high" | "max"`.
  - `warm` *(string, OPTIONAL, default `"none"`)*: `"eager"` (prefill KV immediately without decode), `"lazy"` (register handle only; prefill on first task), or `"none"`.
  - `pin` *(object, OPTIONAL)*: `{ "tier": "l1" | "l1.5" | "l2", "ttl_ms": integer }`.
  - `semantic_boundaries` *(array, OPTIONAL)*: Client-provided structural boundary hints (`[{ "boundary_id", "prefix_token_estimate" }]`).
  - `idempotency_key` *(string, OPTIONAL)*: Deduplication key (§6.2).
  - `acl` *(object, OPTIONAL)*: `{ "share_with": [principal_id, ...] }`.
  - `metadata` *(object, OPTIONAL)*: Opaque caller metadata.
- **Normative Warm-Up Rule:** When `warm` is `"eager"`, the server MUST exclude the final token if its byte sequence can merge with a following child-fork token under the model's Byte-Pair Encoding (BPE) vocabulary, preventing boundary tokenization mismatches on subsequent child forks.
- **Result:**
  ```json
  {
    "ctx_id": "ctx_91",
    "parent_ctx_id": "ctx_40",
    "owner_principal_id": "unix:uid:501",
    "deduplicated": false,
    "token_count": 14208,
    "cached_tokens": 14190,
    "tier": "l1",
    "replica_id": "ds4f-0",
    "semantic_checkpoint": {
      "restored_boundary_id": "b_tools",
      "restored_prefix_tokens": 14190,
      "re_prefill_tokens": 18
    }
  }
  ```

### 7.2 Context Control Methods (`ctx.inspect`, `ctx.pin`, `ctx.unpin`, `ctx.hint`, `ctx.drop`)

| Method | Required Params | Optional Params | Result and Normative Behavior |
|---|---|---|---|
| `ctx.inspect` | `ctx_id` | — | The server MUST return `{ ctx_id, parent_ctx_id, owner_principal_id, model, token_count, tier, replica_id, pinned_until_ms, children_count, created_at_ms }`. |
| `ctx.pin` | `ctx_id`, `ttl_ms` | `tier` (`"l1" \| "l1.5" \| "l2"`) | Protects backing KV slabs from LRU eviction until `now + ttl_ms`. The server MUST enforce the caller's `max_pinned_tokens` quota (`-32003`) and return `{ ok, ctx_id, tier, pinned_until_ms }`. |
| `ctx.unpin` | `ctx_id` | — | Releases the active pin lease and returns `{ ok, ctx_id }`. |
| `ctx.hint` | `ctx_id`, `state` | `eta_ms`, `target_tier` | Cooperative residency hint: `"tool_wait"` (suggests L1 → L1.5 demotion during external tool execution), `"prefetch"` (triggers asynchronous L2/L1.5 → L1 promotion `eta_ms` before the next turn), `"active"`, or `"cold"`. Clients MAY send `ctx.hint` as a notification. The server MUST emit `kv/residency` when `kv_residency_push` is enabled and the tier changes. |
| `ctx.drop` | `ctx_id` | `cascade` (`bool`, default `false`) | Releases the context handle and decrements backing KV references. When `cascade` is `true`, the server MUST recursively drop all descendant contexts owned by or shared with the caller and return `{ deleted, dropped_ids, freed_tokens_est }`. |

### 7.3 Experimental `ctx.compose` (`oasp.ctx.compose.v1-exp`)

`ctx.compose({ "blocks": [ctx_a, ctx_b, ...], "model": "...", "recompute_ratio": 0.15 })` is reserved as an **experimental** extension for non-prefix modular block reuse. Because Rotary Position Embedding (RoPE) rebasing alone degrades output quality when later blocks fail to attend to earlier blocks, experimental implementations MUST document whether they perform selective cross-block attention recomputation (for example, CacheBlend, arXiv:2405.16444) and MUST NOT claim exact full-attention equivalence.

---

## 8. Task Execution and Lifecycle: `task.*` (Normative)

A `Task` (`task_id`) is a schedulable unit of inference execution with an explicit workload class, numeric priority, split deadlines, cache policy, and monotonic lifecycle events.

### 8.1 `task.submit`

**Request:**
```json
{
  "jsonrpc": "2.0",
  "id": 42,
  "method": "task.submit",
  "params": {
    "idempotency_key": "req-9b2f7c10-6a8d-4f19-8a31-2f109840c001",
    "modality": "llm",
    "model": "deepseek-v41",
    "ctx_id": "ctx_91",
    "delta": [
      {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "{\"q4_arr\":\"$48.2M\"}"
      }
    ],
    "group_id": "grp_7",
    "schedule": {
      "class": "agent",
      "priority": 160,
      "ttft_deadline_ms": 1500,
      "completion_deadline_ms": 12000,
      "deadline_policy": "drop_if_missed",
      "preemptible": true,
      "preemption_mode": "pause_in_slot"
    },
    "cache": {
      "read": true,
      "write": true,
      "pin_ttl_ms": 60000,
      "on_complete": "keep"
    },
    "generation": {
      "max_output_tokens": 1024,
      "temperature": 0.0,
      "reasoning_effort": "none",
      "tools": [],
      "output_constraint": null
    }
  }
}
```

**Admission Result:**
```json
{
  "jsonrpc": "2.0",
  "id": 42,
  "result": {
    "task_id": "tsk_1042",
    "replica_id": "ds4f-0",
    "state": "queued",
    "deduplicated": false,
    "effective_schedule": {
      "class": "agent",
      "priority": 160,
      "preemptible": true,
      "clamped": false
    },
    "estimated_ttft_ms": 185
  }
}
```

### 8.2 Workload Classes and Default Priority Bands

| `schedule.class` | Default Priority (Band) | Default `preemptible` | Default `cache.write` | Scheduling Behavior |
|---|---|---|---|---|
| `interactive` | `220` (`200–255`) | `false` | `true` | Active user chat or live voice turn. Preempts preemptible `batch`/`background` prefills at chunk boundaries; prefers L1 KV pinning. |
| `control` | `190` (`170–199`) | `false` | `false` | Short routers, guardrails, classifiers (`max_output_tokens <= 64`). Shortest-Job-First tie-breaking; skips KV slab writes by default. |
| `agent` | `140` (`110–169`) | `false` | `true` | Autonomous multi-turn tool loop. Uses cooperative L1 ↔ L1.5 tiering via `ctx.hint(tool_wait)`. |
| `batch` | `80` (`40–109`) | `true` | `true` | Parallel subagent fan-out, map-reduce, Best-of-N. Eligible for single-flight prefix coalescing and `straggler_boost`. |
| `background` | `20` (`0–39`) | `true` | `false` | Context compaction, memory extraction, offline evaluation. Yields to higher classes while protected by the starvation floor (§11.2). |

### 8.3 Split Deadline Semantics

All deadline timers MUST start at the **server receipt timestamp (`t_received`)** of `task.submit`:

1. **`ttft_deadline_ms`** *(legacy alias `deadline_ms` when `ttft_deadline_ms` is omitted)*: Targets time to **first emitted token** (or prefill completion). Checked **pre-admission** against `est_queue_wait_ms + est_prefill_ms`.
2. **`completion_deadline_ms`**: Targets **terminal task completion**. Checked pre-admission and post-admission according to `deadline_policy`:
   - `"best_effort"` *(default)*: Used only for Earliest-Deadline-First (EDF) slack priority boosting; the server MUST NOT reject or abort the task due to deadline expiry.
   - `"drop_if_missed"`: If the server estimates prior to admission that `ttft_deadline_ms` or `completion_deadline_ms` cannot be met, the server MUST reject `task.submit` before allocating an execution slot with JSON-RPC error **`-32020` (`deadline_unachievable`)** and `"data": { "phase": "admission", "estimated_ms": ..., "deadline_ms": ... }`. Once admitted, execution completes normally.
   - `"abort_if_missed"`: Applies pre-admission rejection as above, AND the server MUST abort execution at the next chunk or decode boundary if `now > t_received + completion_deadline_ms`, emitting `task/event` with `"type": "task.deadline_missed"`, `"code": -32020`, and `"phase": "decode"`.

### 8.4 Normative Task State Machine

Valid task states are `queued`, `admitted`, `kv_restoring`, `prefilling`, `preempted`, `generating`, and terminal states `completed`, `cancelled`, `deadline_missed`, `failed`.

- State transitions MUST follow:
  - `queued` → `admitted` | `cancelled` | `deadline_missed` | `failed`
  - `admitted` → `kv_restoring` | `prefilling` | `cancelled` | `failed`
  - `kv_restoring` → `prefilling` | `cancelled` | `failed`
  - `prefilling` → `preempted` | `generating` | `cancelled` | `deadline_missed` | `failed`
  - `preempted` → `prefilling` | `cancelled` | `deadline_missed` | `failed`
  - `generating` → `completed` | `cancelled` | `deadline_missed` | `failed`
- Terminal states are absorbing: once a task enters `completed`, `cancelled`, `deadline_missed`, or `failed`, the server MUST NOT emit further state transitions or `task/event` notifications for that `task_id`.

### 8.5 Mid-Flight Control (`task.reprioritize`, `task.cancel`, `task.attach`, `task.pause`, `task.resume`)

- **`task.reprioritize`**: `{ task_id, class?, priority?, ttft_deadline_ms?, completion_deadline_ms? }`. The server MUST atomically update scheduling parameters (subject to §4.3 ceilings) and emit `task/event { "type": "task.reprioritized", ... }`.
- **`task.cancel`**: `{ task_id, reason? }`. The server MUST abort the queued, prefilling, or decoding task at the next chunk or decode step, release execution slot(s), and emit terminal `task/event { "type": "task.cancelled", "reason": ... }`. Calls on an already-terminal task MUST be idempotent and MUST NOT emit duplicate terminal events.
- **`task.attach`**: `{ task_id, after_seq }`. Performs bounded replay and atomic live subscription handoff (§6.3).
- **`task.pause` / `task.resume`** *(L2 `oasp.cluster.v1`)*: Suspends an active task across all tensor-parallel ranks in lockstep (`keep_kv: "l1.5" | "drop"`), frees its execution slot, and restores state on `task.resume` (§11.3).

### 8.6 `task/event` Notification Envelope

Every task lifecycle notification MUST have the structure:

```json
{
  "jsonrpc": "2.0",
  "method": "task/event",
  "params": {
    "task_id": "tsk_1042",
    "seq": 4,
    "ts_ms": 1796256800412,
    "type": "task.delta",
    "kind": "text",
    "delta": "Q4 ARR reached $48.2M."
  }
}
```

Standard `params.type` values: `task.queued`, `task.kv_restoring`, `task.prefilling`, `task.preempted`, `task.resumed`, `task.reprioritized`, `task.delta` (`kind`: `"text" | "reasoning" | "tool_call_start" | "tool_call_args"`), `task.completed` (carries `ctx_id` when `cache.on_complete == "keep"`, `output`, `usage`, `kv_tier`), `task.cancelled`, `task.deadline_missed` (`code: -32020`), `task.failed`.

---

## 9. Correlated Task Groups: `group.*` (Normative)

A `Group` (`group_id`) coordinates correlated tasks under `all` (barrier), `quorum`, or `race` policies with explicit membership boundaries, enabling shared-prefix coalescing, straggler priority elevation, and in-engine sibling cancellation at the next decode step.

### 9.1 Group Methods

| Method | Params | Returns |
|---|---|---|
| `group.create` | `policy` (`"all" \| {"quorum": k} \| "race"`), `expected_members?` (`integer >= 1` or `null`), `idempotency_key?`, `shared_ctx_id?`, `straggler_boost?` (`bool`, default `false`), `max_concurrency?`, `deadline_ms?`, `default_schedule?`, `cancel_on_fail?` (`bool`, default `true`), `acl?` | `{ group_id, policy, expected_members, sealed, shared_ctx_id, deduplicated }` |
| `group.seal` | `group_id` | `{ group_id, sealed: true, total_members, state }` |
| `group.status` | `group_id` | `{ group_id, policy, state, expected_members, sealed, total, active, completed, failed, cancelled, winner_task_ids }` |
| `group.cancel` | `group_id`, `reason?` | `{ group_id, state: "cancelled", cancelled_task_ids }` |

### 9.2 Normative Membership Boundary and Termination Rules

1. **Fixed vs. Open Membership:**
   - When `expected_members: N` (`N >= 1`) is supplied, the server MUST transition the group to `sealed = true` upon admitting the `N`-th member task.
   - When `expected_members` is omitted or `null`, the group starts **open** (`sealed = false`) and remains open until `group.seal(group_id)` is invoked (or until a `race` or `quorum(k)` policy is satisfied early).
2. **No Premature `all` Satisfaction or Straggler Boost:** While `sealed == false`, the server MUST NOT mark a `policy: "all"` group as `satisfied` and MUST NOT trigger `straggler_boost`.
3. **Late Submission Rejection:** The server MUST reject any `task.submit` referencing a `group_id` that is already `sealed`, `satisfied`, `failed`, or `cancelled` (or would exceed `expected_members`) with **`-32014` (`group_closed`)** before queuing work.
4. **Early Satisfaction (`race` and `quorum(k)`):** Let `k = 1` for `"race"` and `k = q` for `{"quorum": q}`. When `completed >= k` (even if `sealed == false`), the server MUST transition the group to terminal state `"satisfied"`, reject subsequent submissions with `-32014`, record `winner_task_ids`, cancel all remaining active sibling tasks at the next chunk or decode step, and emit `group/event { "type": "group.satisfied", "winner_task_ids": [...], "cancelled_task_ids": [...] }`.
5. **Impossible Quorum (`group.failed`):** Once a group is sealed (or fixed with `expected_members = N`), let `required = N` for `"all"`, `k` for `{"quorum": k}`, or `1` for `"race"`. Whenever `completed + active < required`, the server MUST immediately transition the group to terminal state **`"failed"`**, emit `group/event { "type": "group.failed", "reason": "quorum_unreachable", "completed": ..., "required": ... }`, and cancel remaining active members when `cancel_on_fail` is `true`.
6. **Straggler Priority Elevation:** When `straggler_boost` is `true` and the group is sealed with `completed >= ceil(0.75 * total)` and `active >= 1`, the server SHOULD promote remaining active members via `task.reprioritize` (capped by the group owner's `max_priority`).

---

## 10. Closed-Loop Telemetry: `engine/*`, `kv/*` (Normative)

### 10.1 `engine/state` Push and `engine/state.get`

Servers push `engine/state` notifications at the negotiated `engine_state_interval_ms` (`0` disables periodic push). Clients MAY poll `engine/state.get` at any time.

```json
{
  "jsonrpc": "2.0",
  "method": "engine/state",
  "params": {
    "ts_ms": 1796256800123,
    "engine_epoch_id": "ep_1796256800_9c2b7b",
    "replicas": [
      {
        "id": "ds4f-0",
        "models": ["deepseek-v41"],
        "active_slots": 3,
        "max_slots": 8,
        "prefill_queue_tokens": 18400,
        "starvation_policy": "wrr_floor",
        "preemption_mode": "pause_in_slot",
        "estimated_ttft_ms": {
          "interactive": 190,
          "control": 210,
          "agent": 420,
          "batch": 1450,
          "background": 6200
        },
        "kv_occupancy": {
          "l1_entries": 12,
          "l1_tokens": 184000,
          "l1_pct": 1.3,
          "l15_entries": 4,
          "l2_entries": 184
        },
        "counters": {
          "preemptions_total": 1,
          "deadlines_dropped_total": 1,
          "cancellations_total": 2,
          "starvation_promotions_total": 0
        },
        "overload": false
      }
    ]
  }
}
```

### 10.2 `kv/residency` Notification

When `kv_residency_push` is `true`, the server MUST emit `kv/residency` whenever a context handle changes canonical KV tier (`"l1"`, `"l1.5"`, `"l2"`, or `"evicted"`). Task completion telemetry (`task.completed.kv_tier`) MAY additionally report engine-specific tier details such as `"l2_striped_ssd"` or `"cold"` (no prefix cache hit).

```json
{
  "jsonrpc": "2.0",
  "method": "kv/residency",
  "params": {
    "ctx_id": "ctx_91",
    "replica_id": "ds4f-0",
    "prev_tier": "l1",
    "tier": "l1.5",
    "token_count": 14208,
    "ts_ms": 1796256802400
  }
}
```

---

## 11. Scheduler, Starvation Floor, and Preemption (Normative)

### 11.1 Effective Priority Scoring

L1-conformant engines (`oasp.sched.v1`) order waiting tasks by effective priority:

```text
eff_prio(t) = min(cap(t), t.priority + delta_straggler(t) + delta_slack(t) + floor(wait_s(t) * 2))
```

where:

- `cap(t) = 255` if `t.priority >= 200` (interactive band), else `199` (non-interactive cap), overridden to `255` only when the starvation floor triggers (§11.2).
- `delta_straggler(t)`: Priority bonus for a task promoted by `straggler_boost` (§9.2 rule 6); RECOMMENDED default `+25` when active, `0` otherwise.
- `delta_slack(t)`: Earliest-Deadline-First slack bonus computed from `slack_ms = ttft_deadline_ms - est_ttft_ms`; RECOMMENDED default `+20` when `slack_ms <= 500 ms`, `+10` when `slack_ms <= 2,000 ms`, and `0` otherwise.
- `wait_s(t)`: Elapsed seconds since `t_received`.

Ties SHOULD break in order by: (1) shortest uncached prompt (SJF) for `control`, (2) L1 KV prefix hit locality, and (3) FIFO receipt order.

### 11.2 Starvation-Free Floor (`wrr_floor`)

Class-capped aging alone starves `batch` and `background` work indefinitely under sustained `interactive` traffic. L1-conformant servers SHOULD implement `starvation_policy: "wrr_floor"`:

- When a waiting task has waited `>= starvation_ms` (RECOMMENDED default `10,000 ms`) without admission and no starvation promotion occurred in the immediately preceding admission window, the scheduler MUST grant one guaranteed promotion above the class cap (`eff_prio = 255`) and increment `counters.starvation_promotions_total`.
- Operators requiring strict priority without a starvation floor MAY configure `starvation_ms = 0`, in which case the server MUST advertise `starvation_policy: "strict_priority"` in `engine/state`.

### 11.3 Preemption Modes (`pause_in_slot` vs. `checkpoint_l15`)

Servers MUST advertise only the preemption modes they implement and support at runtime in `oasp/hello` (`models[].preemption_modes`) and `engine/state`:

1. **`pause_in_slot` (L1):** Long preemptible prefills execute in chunks (RECOMMENDED default `4,096` tokens). Between chunks, if a waiting task satisfies `eff_prio(waiter) >= eff_prio(reader) + 30` and another execution slot is free, the engine admits the higher-priority task into the free slot, emits `task.preempted`, and pauses the reader's partial prefill state in-slot without discarding computed KV blocks. The paused task resumes automatically (`task.resumed`) once higher-priority work completes.
2. **`checkpoint_l15` (L2 — Full Slot Reclamation):** Moves partial prefill KV state out of its active execution slot into host memory across all tensor-parallel ranks in lockstep, reclaiming the GPU slot for other tasks under saturation, and restores the checkpointed state on resume.

---

## 12. OpenAI `/v1/responses` Compatibility (Normative)

### 12.1 Retention Matrix

Gateways exposing `/v1/responses` over OASP MUST treat **`store`** (transcript and `previous_response_id` handle durability) and **`cache.write`** (KV prefix-slab persistence) as orthogonal axes:

| Responses `store` | `x_ominix_cache.cache_retention` | OASP Mapping | Handle (`previous_response_id`) | KV Slab Write (`L1/L1.5/L2`) |
|---|---|---|---|---|
| `true` *(default)* | `"default"` *(default)* | `task.submit(cache: {read: true, write: true, on_complete: "keep"})` | Persisted (`200` on follow-up; 1:1 `response_id ↔ ctx_id`) | Written to KV tiers |
| `true` | `"none"` | `task.submit(cache: {read: true, write: false})` → transcript-only anchor | Persisted (`200`, replays logically) | Skipped (no KV slab write) |
| `false` | `"default"` | `task.submit(cache: {read: true, write: true, on_complete: "drop"})` | Not persisted (`404` on follow-up) | Written for implicit prefix reuse; handle dropped on completion |
| `false` | `"none"` | `task.submit(cache: {read: true, write: false, on_complete: "drop"})` | Not persisted (`404` on follow-up) | Skipped (ephemeral private turn) |
| `generate: false` | `"default"` | `ctx.fork(warm: "eager")` | Persisted (`resp_id ↔ ctx_id`) | Boundary-trimmed L1 warm-up |

---

## 13. Standard JSON-RPC Error Registry (Normative)

In addition to standard JSON-RPC 2.0 errors (`-32700`, `-32600`, `-32601`, `-32602`, `-32603`), OASP reserves the following application error codes:

| Code | Symbolic Name | Normative Condition | Structured `error.data` |
|---|---|---|---|
| `-32003` | `permission_denied` | Unauthorized cross-principal handle access, quota exceeded (`max_pinned_tokens`), path traversal, or rejected privilege ceiling | `{ "principal_id"?, "required_ceiling"? }` |
| `-32010` | `ctx_not_found` | `ctx_id` unknown, dropped, evicted, or invalid after `engine_epoch_id` change | `{ "ctx_id" }` |
| `-32011` | `task_not_found` | `task_id` unknown or expired past `replay_ttl_ms` | `{ "task_id" }` |
| `-32012` | `group_not_found` | `group_id` unknown | `{ "group_id" }` |
| `-32013` | `replay_cursor_expired` | `task.attach` `after_seq` fell behind `earliest_retained_seq` | `{ "earliest_seq", "latest_seq" }` |
| `-32014` | `group_closed` | Late `task.submit` to a sealed, satisfied, failed, or cancelled group | `{ "group_id", "state" }` |
| `-32020` | `deadline_unachievable` | `ttft_deadline_ms` or `completion_deadline_ms` unachievable under `drop_if_missed` or `abort_if_missed` | `{ "phase": "admission" \| "decode", "estimated_ms"?, "deadline_ms"? }` |
| `-32021` | `overloaded_shed` | Engine memory or slot saturation guard active | `{ "retry_after_ms"? }` |
| `-32022` | `context_window_exceeded` | `token_count + max_output_tokens > context_window` | `{ "token_count", "context_window" }` |
| `-32030` | `modality_unsupported` | Model or worker does not support requested `modality` | `{ "modality", "supported" }` |
| `-32031` | `constraint_invalid` | Malformed `output_constraint` schema or grammar | `{ "reason" }` |
| `-32040` | `preempted_unrecoverable` | Preempted task checkpoint evicted under memory pressure | `{ "task_id" }` |

### 13.1 Context Overflow Recovery & Interleaved Reasoning Continuity (Normative)

1. **Pure Official Template:** Servers MUST NOT silently mutate, drop turns from, or deviate from the target model's official chat and reasoning template to hide context overflow.
2. **Canonical Overflow Code (`-32022`):** Whenever `token_count + max_output_tokens > context_window` (or a prefill/decode step exceeds `max_model_len`), servers MUST emit canonical code `-32022` (`context_window_exceeded`) in direct JSON-RPC error responses and terminal `task.failed` notifications. Clients MAY additionally accept legacy code `-32015` on decode for backward compatibility with pre-draft gateways, and SHOULD recover by compacting conversation history and starting a fresh `ctx.fork`.
3. **Interleaved Reasoning Preservation:** For thinking models supporting interleaved chain-of-thought (such as DeepSeek-V4.1), session context handles SHOULD retain assistant `"type": "reasoning"` items inside the cached KV prefix across tool turns so subsequent turns inherit reasoning continuity rather than re-deriving state.

---

## Appendix A. Reference Implementation Reports (Informative)

Per RFC 7942, this appendix records verification results from **two independent pure-Rust OASP engine implementations** behind `OminiX-API` running DeepSeek-V4.1-Flash, advancing `oasp/1.0` toward Milestone 1 stabilization.

### A.1 Engine 1 — 4 × Mac Studio M5 Ultra (`dsv41-serve`, MLX / TB5 RDMA)

`OminiX-API` gateway + `dsv41-serve` (`OminiX-ds4f-cluster`) on 4 × Mac Studio M5 Ultra (256 GB unified memory each, Thunderbolt 5 RDMA). Passes all 10 Milestone 1 conformance test cases (`28/28` gateway tests + `32/32` engine tests) and the following end-to-end checks:

| Verification Check | Measured Result |
|---|---|
| Same-host UDS control-plane round-trip (`ctx.inspect`) | **`117 µs` p50** (target `< 250 µs`) |
| L2 NVMe KV prefix restore across full engine restart | **`3,918` tokens restored in `28 ms`** (`kv_tier: "l2_striped_ssd"`) |
| `pause_in_slot` chunk preemption (`interactive` vs 10-chunk `background`) | Interactive completed in **`1,659 ms`**; paused background resumed and completed in **`5,858 ms`** |
| Pre-admission `ttft_deadline_ms: 50` rejection (`drop_if_missed`) | Rejected in **`28.3 ms`** with `-32020` before slot allocation |
| `race` group sibling cancellation and late-submit guard | Winner completed; **2 siblings cancelled at next decode step**; 4th late submit rejected with `-32014` |
| Cross-transport UDS → LAN WS `task.attach` replay | Replayed `4` UDS events atomically over `/v1/oasp/ws` with zero gaps or duplicates |
| `ctx.drop(cascade: true)` tree cleanup | Released `3` context handles atomically |
| Production agent sweeps (`4,213` requests across `2× TP=2` and `1× TP=4`) | **`94.5%–98.4%`** KV cache hit rate, **`0`** cluster failures |

### A.2 Engine 2 — 8 × Huawei Ascend 910B1 (`dsv41-ascend-serve`, CANN 9.3 / HCCL)

`OminiX-API` gateway + `dsv41-ascend-serve` (`OminiX-ds4f-ascend`, DP2/TP4/EP8, 17 custom Ascend C AIV kernels, DSpark MTP `K=5/4/3`, `max_model_len=79744`) on 8 × Huawei Ascend 910B1 (64 GiB HBM/card), driven end-to-end by `octos 2.1.0` + Harbor 0.24 (matched `EFFORT=low`, `oasp-sdk-rs` client). Full 167-trial CSV receipts are published in `OminiX-ai/OminiX-ds4f-ascend/docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md`:

| Benchmark / Soak Metric | OpenAI Chat HTTP | Native OASP v2 (WS + HBM Pin) | Measured Delta |
|---|---|---|---|
| KV-eviction pressure (`2×30.4K` agents + `176K` churn) | `5,101.6 ms` TTFT · `0.00%` KV · `412.9 KB` wire | **`118.7 ms` TTFT** · **`99.43%` KV** · **`2.6 KB` wire** | **`42.98×` TTFT** · **`8.62×` turn** · **`158.8×` wire** |
| Live `octos 2.1.0` concurrency fleet (`C=16` agents) | `98.72 s` wall · `66.00 s` p50 · `88.8%` hit | **`79.47 s` wall** · **`51.52 s` p50** · **`90.3%` hit** | **`1.24×` wall** · **`1.28×` p50** · `717.5 tok/s` |
| Harbor **TB2.1** (87 tasks, `N=4`) | `49/87` (56.32%) · 4h 20m · 3.31M out | **`53/87` (60.92%)** · 3h 40m · 2.12M out | **`+4.60 pp`** · **`1.18×` wall** · **`-36.0%` out** |
| Harbor **Algo20** (20 tasks, `N=1`)* | `2.678×` mean (13/20 >=1×) · 5h 16m | **`3.882×` mean** (20/20 scored, max 39.54×) · 2h 23m | **`+44.9%` mean** · **`2.22×` wall** · `97.69%` hit |
| Harbor **FCS20** (20 heavy-ctx SWE, `N=2`) | `0.1765` mean (8/20 >0) · 22.73M in | **`0.2248` mean** (12/20 >0) · 38.42M in | **`+27.4%` mean** · **`+69.0%` prompt budget** |
| **Aggregate 127-Task Coding-Agent A/B** | 123/127 scored · 70 >0 · 14h 08m · 6.62M out | **126/127 scored · 74 >0 · 10h 31m · 4.56M out** | **`1.34×` wall (`-3h 37m`)** · **`-31.1%` out** |
| **20h 19m 5-Stage Production Soak** (167 trials) | 1,793,095 steps · 25.48M computed tok | **`99.26%` APC** (158.73M / 159.91M) · **`3.590 tok/step`** | **`3,295` HBM pins / `0` leaks · `26` LIFO preempts · `0` errors** |

*\*Algo20 note: While Native OASP v2 achieved higher mean speedup (`3.882×` vs `2.678×`) in `2.22×` less wall time, per-task `>= 1×` counts were bimodal (`9/20` OASP vs `13/20` OpenAI HTTP). Interleaved `"type": "reasoning"` retention inside the OASP KV prefix (`Δprompt / prev_out = 1.03` vs `0.18` under OpenAI HTTP) drove the combined pass-rate gain and `31.1%` output-token reduction, while canonical `-32022` handling kept overflow crashes at `0`.*

---

## Appendix B. Legacy WebSocket Adapter Migration (Informative)

Implementations migrating from pre-OASP WebSocket protocols (such as `ominix-inference/v1` using `engine/hello`, `response.create`, and `session/hint`) should mount the legacy endpoint (for example, `/v1/ominix/ws`) as a dedicated translation adapter rather than aliasing it directly to `/v1/oasp/ws`, ensuring protocol version isolation and clean capability negotiation.
