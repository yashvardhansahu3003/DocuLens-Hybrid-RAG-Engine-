"""Generate a realistic 25-page technical architecture & operations PDF for DocuLens.

Produces `data/raw/meridian_v4_architecture_manual.pdf`, a comprehensive
engineering manual for Meridian Core v4.2 (Distributed Telemetry & WAL Engine),
using PyMuPDF (`fitz.Story`) so it requires no external PDF rendering library.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import List, Tuple

import fitz

OUTPUT_PATH = Path("data/raw/meridian_v4_architecture_manual.pdf")

PAGE_CSS = """
body {
    font-family: Helvetica, Arial, sans-serif;
    font-size: 9.8pt;
    line-height: 1.45;
    color: #1E293B;
}
h1.doc-title {
    font-size: 20pt;
    color: #0F172A;
    margin: 0 0 4pt 0;
}
h1.sec-title {
    font-size: 13.5pt;
    color: #1E3A8A;
    border-bottom: 1pt solid #CBD5E1;
    padding-bottom: 4pt;
    margin: 0 0 8pt 0;
}
h2 {
    font-size: 11pt;
    color: #0F172A;
    margin: 10pt 0 4pt 0;
}
p.subtitle {
    font-size: 10.2pt;
    color: #475569;
    margin: 0 0 12pt 0;
}
p {
    margin: 0 0 7pt 0;
}
ul {
    margin: 4pt 0 8pt 16pt;
    padding: 0;
}
li {
    margin-bottom: 4pt;
}
pre {
    font-family: Courier, monospace;
    font-size: 8.3pt;
    line-height: 1.35;
    background-color: #F1F5F9;
    border: 0.6pt solid #CBD5E1;
    padding: 7pt;
    margin: 6pt 0 9pt 0;
    color: #0F172A;
    white-space: pre-wrap;
}
div.callout {
    background-color: #EFF6FF;
    border: 0.8pt solid #3B82F6;
    padding: 7pt 9pt;
    margin: 6pt 0 9pt 0;
    color: #1E3A8A;
    font-size: 9.2pt;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 6pt 0 10pt 0;
    font-size: 8.4pt;
}
th {
    background-color: #1E293B;
    color: #FFFFFF;
    text-align: left;
    padding: 5pt 6pt;
    border: 0.5pt solid #CBD5E1;
}
td {
    padding: 4.5pt 6pt;
    border: 0.5pt solid #CBD5E1;
    vertical-align: top;
}
tr:nth-child(even) td {
    background-color: #F8FAFC;
}
"""


def _page_sections() -> List[Tuple[str, List[dict]]]:
    """Return exactly 25 page definitions for the technical manual."""
    return [
        # Page 1
        (
            "1. Document Control & Executive Architecture Summary",
            [
                {
                    "type": "subtitle",
                    "text": "Meridian Core v4.2 — Distributed Telemetry, WAL Storage & Kubernetes Operator Reference (Revision 4.2.3, December 2026)",
                },
                {
                    "type": "body",
                    "text": (
                        "Meridian Core v4.2 is a high-throughput distributed observability engine designed for unified OpenTelemetry metrics, "
                        "structured logs, and distributed trace spans. Production clusters sustain up to 2.4 million active time series per shard "
                        "while maintaining p99 query latency below 180 ms across a 14-day hot NVMe window and sub-2.5 second cold scans on object storage."
                    ),
                },
                {
                    "type": "table",
                    "rows": [
                        ["Component", "Binary / Service", "Primary Responsibility"],
                        ["Ingestor Gateway", "meridian-gateway", "OTLP gRPC/HTTP termination, tenant auth, token-bucket rate limiting"],
                        ["WAL & MemTable", "meridian-storage", "Append-only CRC32C WAL, roaring bitmap index, L0-L2 compaction"],
                        ["Metadata Plane", "meridian-raft", "3-node or 5-node Raft consensus for shard ring & lease placement"],
                        ["Query Planner", "meridian-querier", "PromQL/TraceQL AST rewrite, scatter-gather fanout, merge sort"],
                        ["K8s Operator", "meridian-operator", "CRD reconciliation, automated shard scaling, rolling upgrades"],
                    ],
                },
                {
                    "type": "callout",
                    "text": (
                        "<b>Production Baseline:</b> Meridian Core v4.2 requires Linux kernel 5.15+ with io_uring enabled for asynchronous WAL flush, "
                        "NVMe local SSDs formatted with XFS (noatime,nodiratime), and minimum 32 GiB RAM per storage node."
                    ),
                },
            ],
        ),
        # Page 2
        (
            "2. System Topology & Control/Data Plane Separation",
            [
                {
                    "type": "body",
                    "text": (
                        "To prevent metadata storms from stalling telemetry ingestion, Meridian isolates the control plane (meridian-raft) from the "
                        "high-bandwidth data plane (meridian-gateway and meridian-storage). Gateway nodes hash each incoming series by "
                        "(tenant_id, metric_name, sorted_labels) using consistent JumpHash over 1,024 virtual buckets."
                    ),
                },
                {"type": "h2", "text": "2.1 Replication Factor & Write Quorum"},
                {
                    "type": "body",
                    "text": (
                        "The default production replication factor is RF=3 with write quorum W=2 and read quorum R=2. Each write request fans out "
                        "concurrently to three storage replicas over persistent HTTP/2 or mTLS gRPC streams. As soon as two replicas acknowledge "
                        "durable WAL append, the gateway returns HTTP 200 OK (or gRPC OK) to the collector."
                    ),
                },
                {
                    "type": "code",
                    "text": (
                        "# Cluster topology defaults (etc/meridian/cluster.yaml)\n"
                        "topology:\n"
                        "  virtual_buckets: 1024\n"
                        "  replication_factor: 3\n"
                        "  write_quorum: 2\n"
                        "  read_quorum: 2\n"
                        "  ring_heartbeat_interval_ms: 500\n"
                        "  unhealthy_replica_grace_sec: 45"
                    ),
                },
                {
                    "type": "body",
                    "text": (
                        "If a replica remains unreachable past unhealthy_replica_grace_sec (45 seconds), the Raft coordinator marks the node "
                        "STANDBY_DEGRADED and triggers hinted-handoff buffering on surviving peers up to a 12 GiB per-peer disk cap."
                    ),
                },
            ],
        ),
        # Page 3
        (
            "3. Ingestion Gateway & Backpressure Controls",
            [
                {
                    "type": "body",
                    "text": (
                        "meridian-gateway exposes OTLP/gRPC on port 4317, OTLP/HTTP on port 4318 (path /v2/ingest/otlp), and Prometheus Remote Write "
                        "on /v2/ingest/prom. Incoming payloads are validated for UTF-8 label integrity, maximum 64 labels per sample, and 2 KiB max label value length."
                    ),
                },
                {"type": "h2", "text": "3.1 Adaptive Backpressure & HTTP 429 Semantics"},
                {
                    "type": "bullets",
                    "items": [
                        "<b>Soft Watermark (75% queue depth):</b> Gateway emits X-Meridian-Backpressure: soft header and slows gRPC window updates.",
                        "<b>Hard Watermark (92% queue depth):</b> Rejects non-critical debug logs with HTTP 429 Too Many Requests and Retry-After: 5.",
                        "<b>Out-of-Order Window:</b> Samples older than --ingest-ooo-window-min (default 15 minutes) are dropped with metric meridian_ooo_dropped_total.",
                    ],
                },
                {
                    "type": "code",
                    "text": (
                        "curl -X POST https://ingest.meridian.internal:4318/v2/ingest/otlp \\\n"
                        "  -H 'Authorization: Bearer mrd_live_98a1f2' \\\n"
                        "  -H 'X-Meridian-Tenant: prod-payments' \\\n"
                        "  -H 'Content-Encoding: zstd' --data-binary @batch.pb.zst"
                    ),
                },
                {
                    "type": "body",
                    "text": (
                        "Zstandard compression (level 3) reduces cross-AZ ingress bandwidth by 68% compared to uncompressed protobuf while adding less than "
                        "0.4 ms CPU overhead per 5,000-sample batch."
                    ),
                },
            ],
        ),
        # Page 4
        (
            "4. Write-Ahead Log (WAL) Segment Lifecycle & Fsync Policies",
            [
                {
                    "type": "body",
                    "text": (
                        "Every accepted batch is appended sequentially to an active 128 MiB WAL segment under /var/lib/meridian/wal/<shard_id>/seg-<seq>.wal "
                        "before entering the in-memory MemTable. Each WAL record contains a 16-byte header: magic bytes (0x4D524434), payload length, "
                        "monotonic LSN, and a hardware-accelerated CRC32C checksum."
                    ),
                },
                {"type": "h2", "text": "4.1 Durability Modes (MERIDIAN_WAL_FSYNC_MODE)"},
                {
                    "type": "table",
                    "rows": [
                        ["Mode", "Data Loss Bound", "Operational Tradeoff"],
                        ["strict", "0 samples (every batch)", "Lowest throughput (~95k samples/s); mandatory for financial audit tenants"],
                        ["periodic (default)", "Up to --wal-sync-interval-ms (250 ms)", "Balances durability & NVMe IOPS (~420k samples/s per node)"],
                        ["os_buffered", "Up to OS dirty_expire_centisecs (30s)", "Highest throughput (>650k samples/s); recommended only for ephemeral dev"],
                    ],
                },
                {
                    "type": "body",
                    "text": (
                        "When the active segment reaches 128 MiB or remains open for 30 minutes, the storage engine seals the segment, writes a "
                        "trailing manifest footer, and opens seg-<seq+1>.wal. WAL segments are eligible for deletion only after all referenced series "
                        "blocks have been flushed to immutable L0 SSTables and replicated to object storage."
                    ),
                },
            ],
        ),
        # Page 5
        (
            "5. MemTable Architecture & Inverted Tag Index",
            [
                {
                    "type": "body",
                    "text": (
                        "Concurrent with WAL append, samples update a sharded lock-free MemTable backed by Gorilla-style delta-of-delta timestamp encoding "
                        "and XOR floating-point compression. Typical compression achieves 1.38 bytes per (timestamp, float64) pair."
                    ),
                },
                {"type": "h2", "text": "5.1 Roaring Bitmap Inverted Index"},
                {
                    "type": "body",
                    "text": (
                        "Label lookups use 64-bit Roaring Bitmaps partitioned by (label_key, label_value). Series IDs are assigned monotonically per "
                        "2-hour block window so that high-churn pods do not fragment bitmap density across long time horizons."
                    ),
                },
                {
                    "type": "bullets",
                    "items": [
                        "<b>MemTable Flush Trigger:</b> Flushes to L0 disk block when size reaches 512 MiB OR age exceeds 2 hours (whichever occurs first).",
                        "<b>Double Buffering:</b> During flush, the active MemTable becomes immutable (frozen) and a fresh writable MemTable accepts incoming writes without pause.",
                    ],
                },
                {
                    "type": "callout",
                    "text": (
                        "<b>Memory Guardrail:</b> If frozen MemTables exceed 3 pending flushes due to slow disk I/O, meridian-storage pauses new shard "
                        "registrations and raises alert MeridianMemTableBacklogCritical (error code ERR-4204)."
                    ),
                },
            ],
        ),
        # Page 6
        (
            "6. Tiered Compaction Engine & Write Amplification",
            [
                {
                    "type": "body",
                    "text": (
                        "Meridian employs leveled time-windowed compaction across L0 (2-hour blocks), L1 (12-hour merged blocks), and L2 (48-hour compacted "
                        "blocks). Compaction merges overlapping symbol tables, strips tombstone-deleted series, and re-packs chunk arrays for sequential reads."
                    ),
                },
                {
                    "type": "table",
                    "rows": [
                        ["Flag", "Default Value", "Effect on Compaction Pipeline"],
                        ["--compaction-max-threads", "6", "Maximum concurrent merge workers per storage pod"],
                        ["--compaction-l0-threshold", "4", "Number of L0 blocks that trigger an L0->L1 merge"],
                        ["--compaction-io-limit-mbps", "350", "Token-bucket disk bandwidth cap to protect tail query p99"],
                        ["--tombstone-retention-hrs", "72", "Grace period before hard-purging GDPR-deleted series"],
                    ],
                },
                {
                    "type": "body",
                    "text": (
                        "Setting --compaction-max-threads higher than physical CPU cores minus 2 degrades ingestion p99 latency because compaction Zstd "
                        "recompression competes with gRPC protobuf decoding. Production clusters should maintain write amplification below 3.2x."
                    ),
                },
            ],
        ),
        # Page 7
        (
            "7. Raft Metadata Consensus & Quorum Failover",
            [
                {
                    "type": "body",
                    "text": (
                        "meridian-raft maintains authoritative state for tenant quotas, shard ownership leases, compaction checkpoints, and schema validation "
                        "rules. Every metadata cluster runs an odd number of voters (3 in standard production, 5 for multi-region geo-distributed deployments)."
                    ),
                },
                {
                    "type": "code",
                    "text": (
                        "meridian-raft \\\n"
                        "  --raft-heartbeat-ms=150 \\\n"
                        "  --raft-election-timeout-ms=1500 \\\n"
                        "  --raft-pre-vote=true \\\n"
                        "  --raft-snapshot-interval-entries=50000 \\\n"
                        "  --raft-wal-dir=/var/lib/meridian/raft-wal"
                    ),
                },
                {
                    "type": "body",
                    "text": (
                        "PreVote extension (--raft-pre-vote=true) is enabled by default to prevent partitioned minority nodes from incrementing cluster term "
                        "numbers and disrupting an active leader upon network heal. Leader lease reads serve shard-ring lookups locally in &lt;0.2 ms without "
                        "a full quorum round-trip."
                    ),
                },
            ],
        ),
        # Page 8
        (
            "8. Distributed Query Planner & Scatter-Gather Execution",
            [
                {
                    "type": "body",
                    "text": (
                        "meridian-querier parses PromQL and TraceQL expressions into a normalized logical DAG. Pushdown optimizers rewrite regex matchers "
                        "(e.g., pod=~'checkout-.*') into prefix bitmap intersections and push down temporal aggregations (rate, sum_over_time) directly to "
                        "storage shards to minimize cross-node serialization."
                    ),
                },
                {"type": "h2", "text": "8.1 Query Execution Phases"},
                {
                    "type": "bullets",
                    "items": [
                        "<b>Phase 1 — Ring Resolution:</b> Querier resolves shard endpoints covering [start_ts, end_ts] from cached Raft ring map.",
                        "<b>Phase 2 — Hedged Scatter Fanout:</b> Dispatches sub-queries with a 45 ms hedge delay; if primary replica stalls, secondary replica serves.",
                        "<b>Phase 3 — Streaming K-Way Merge:</b> Deduplicates identical samples across RF=3 replicas using deterministic (series_id, ts) keys.",
                    ],
                },
                {
                    "type": "body",
                    "text": (
                        "A dedicated 4 GiB query result cache keyed by (tenant_id, canonical_ast_hash, aligned_step) serves dashboard refresh bursts with a "
                        "median hit ratio of 74%."
                    ),
                },
            ],
        ),
        # Page 9
        (
            "9. PromQL / TraceQL Evaluation & Cardinality Guardrails",
            [
                {
                    "type": "body",
                    "text": (
                        "Unbounded regular expressions or missing tenant filters can exhaust querier heap during peak incident triage. Meridian enforces "
                        "per-query safety limits configured at both the tenant policy level and global querier flags."
                    ),
                },
                {
                    "type": "table",
                    "rows": [
                        ["Guardrail Parameter", "Default Limit", "Failure Behavior"],
                        ["--query-max-samples", "50,000,000", "Aborts query immediately with ERR-4102 (SampleLimitExceeded)"],
                        ["--query-timeout-sec", "30", "Cancels shard contexts via gRPC deadline, returns ERR-4108"],
                        ["--query-max-concurrent", "32", "Queues excess queries up to 2s before returning HTTP 503"],
                        ["--query-max-lookback-hrs", "720 (30d)", "Rejects full-year un-downsampled raw scans unless force=true"],
                    ],
                },
                {
                    "type": "callout",
                    "text": (
                        "<b>Tip for SREs:</b> Use recording rules for 30-day SLO burn-rate dashboards rather than raw rate() scans over &gt;500k series."
                    ),
                },
            ],
        ),
        # Page 10
        (
            "10. Object Store Tiering & Block Cache Warmup",
            [
                {
                    "type": "body",
                    "text": (
                        "Once L2 blocks age past --local-hot-retention-days (default 14 days), the tiering daemon uploads immutable Parquet-encoded "
                        "columnar segments to S3 or GCS using multipart 64 MiB chunks with SHA-256 integrity tags."
                    ),
                },
                {"type": "h2", "text": "10.1 Read-Through NVMe Cache"},
                {
                    "type": "body",
                    "text": (
                        "Cold queries hydrate only the requested Parquet column pages and Roaring index footers into /var/cache/meridian/cold-lru "
                        "(default 200 GiB LRU cache). Byte-range prefetching coalesces contiguous 4 MiB extents to avoid S3 GET request amplification."
                    ),
                },
                {
                    "type": "code",
                    "text": (
                        "storage_tiering:\n"
                        "  provider: s3\n"
                        "  bucket: s3://meridian-prod-telemetry-us-east-1\n"
                        "  local_hot_retention_days: 14\n"
                        "  cold_retention_days: 365\n"
                        "  prefetch_range_mb: 4\n"
                        "  sse_kms_key_arn: arn:aws:kms:us-east-1:0192837465:key/meridian-cmk"
                    ),
                },
            ],
        ),
        # Page 11
        (
            "11. Multi-Tenant Isolation & Rate-Limiting Quotas",
            [
                {
                    "type": "body",
                    "text": (
                        "Every API request must carry a cryptographic bearer token or mTLS client SAN mapped to a tenant_id. Quotas are enforced "
                        "via distributed leaky-bucket counters synchronized every 2 seconds across gateway pods."
                    ),
                },
                {
                    "type": "table",
                    "rows": [
                        ["Tier", "Sustained Samples/s", "Active Series Cap", "Query Concurrency"],
                        ["starter", "25,000", "250,000", "8"],
                        ["growth", "150,000", "1,500,000", "24"],
                        ["enterprise", "1,200,000", "12,000,000", "64"],
                    ],
                },
                {
                    "type": "body",
                    "text": (
                        "Noisy-neighbor protection isolates tenant MemTable memory arenas: if a single tenant exceeds 115% of its Active Series Cap "
                        "for &gt;60 seconds, new series creation for that tenant returns ERR-4014 while existing series continue ingesting normally."
                    ),
                },
            ],
        ),
        # Page 12
        (
            "12. Kubernetes Operator & StatefulSet Deployment Spec",
            [
                {
                    "type": "body",
                    "text": (
                        "meridian-operator watches MeridianCluster custom resources (apiVersion: telemetry.meridian.io/v1alpha2) and manages "
                        "PodDisruptionBudgets, headless Services, PersistentVolumeClaims, and topologySpreadConstraints across availability zones."
                    ),
                },
                {
                    "type": "code",
                    "text": (
                        "apiVersion: telemetry.meridian.io/v1alpha2\n"
                        "kind: MeridianCluster\n"
                        "metadata:\n"
                        "  name: prod-observability\n"
                        "spec:\n"
                        "  version: '4.2.3'\n"
                        "  raftVoters: 3\n"
                        "  storage:\n"
                        "    replicas: 9\n"
                        "    volumeClaimSize: 2Ti\n"
                        "    storageClassName: nvme-xfs-local\n"
                        "    resources:\n"
                        "      requests: { cpu: '8', memory: '32Gi' }\n"
                        "      limits: { cpu: '12', memory: '40Gi' }"
                    ),
                },
                {
                    "type": "body",
                    "text": (
                        "Never set PodDisruptionBudget minAvailable below N-1 per shard replica group; violating RF=3 quorum during node drain triggers "
                        "write failures (ERR-4302)."
                    ),
                },
            ],
        ),
        # Page 13
        (
            "13. Zero-Downtime Rolling Upgrade Procedure (v4.1 to v4.2)",
            [
                {
                    "type": "body",
                    "text": (
                        "Upgrading from Meridian Core v4.1.x to v4.2.x is fully online and backward-compatible across wire formats, provided components "
                        "are upgraded in strict dependency order."
                    ),
                },
                {
                    "type": "bullets",
                    "items": [
                        "<b>Step 1 — Pre-flight Backup:</b> Trigger Raft metadata snapshot via meridianctl raft snapshot save /backups/pre-4.2.snap.",
                        "<b>Step 2 — Upgrade Control Plane:</b> Upgrade meridian-raft followers first, verify term stability, then step down and upgrade leader.",
                        "<b>Step 3 — Upgrade Storage Pods:</b> Roll storage pods one AZ at a time; wait for WAL replay and ring status READY before next pod.",
                        "<b>Step 4 — Upgrade Queriers &amp; Gateways:</b> Roll stateless queriers and gateways with readinessProbe /healthz/ready.",
                    ],
                },
                {
                    "type": "callout",
                    "text": (
                        "<b>Rollback Window:</b> Keep --wal-format-version=v4_compat enabled for 72 hours post-upgrade so storage pods can downgrade "
                        "cleanly without re-indexing WAL segments."
                    ),
                },
            ],
        ),
        # Page 14
        (
            "14. Security, mTLS Certificate Rotation & Audit Logging",
            [
                {
                    "type": "body",
                    "text": (
                        "All inter-service RPCs (gateway -&gt; storage, querier -&gt; storage, raft peer-to-peer) require TLS 1.3 mutual authentication (mTLS). "
                        "Certificates are issued by cert-manager with a 24-hour leaf TTL and hot-reloaded every 60 seconds via fsnotify without restarting sockets."
                    ),
                },
                {"type": "h2", "text": "14.1 Immutable Audit Trail"},
                {
                    "type": "body",
                    "text": (
                        "Administrative mutations—including tenant quota edits, GDPR series deletions, and token revocations—emit signed JSON events to "
                        "/var/log/meridian/audit.jsonl with HMAC-SHA256 chaining so log tampering is cryptographically detectable."
                    ),
                },
                {
                    "type": "bullets",
                    "items": [
                        "<b>Minimum TLS Cipher Suites:</b> TLS_AES_256_GCM_SHA384 and TLS_CHACHA20_POLY1305_SHA256.",
                        "<b>RBAC Roles:</b> cluster-admin, tenant-operator, metrics-writer, read-only-auditor.",
                    ],
                },
            ],
        ),
        # Page 15
        (
            "15. Observability Self-Monitoring & Golden Signals SLO Matrix",
            [
                {
                    "type": "body",
                    "text": (
                        "Meridian exposes internal Prometheus metrics on :9090/metrics across every binary. Production teams should monitor the "
                        "following Service Level Objectives (SLOs) on a 28-day rolling window:"
                    ),
                },
                {
                    "type": "table",
                    "rows": [
                        ["Golden Signal Metric", "Production SLO", "Paging Alert Threshold"],
                        ["Ingest Availability", "99.95% success", "5xx rate &gt; 0.2% for 3 consecutive minutes"],
                        ["Ingest Tail Latency", "p99 &lt;= 45 ms", "p99 &gt; 90 ms for 5 minutes"],
                        ["Hot Query Latency", "p99 &lt;= 180 ms", "p99 &gt; 350 ms over 5-minute window"],
                        ["WAL Fsync Duration", "p99 &lt;= 8 ms", "p99 &gt; 25 ms (indicates NVMe wear or contention)"],
                        ["Compaction Lag", "&lt;= 6 pending L0", "pending L0 blocks &gt; 12 for 15 minutes"],
                    ],
                },
                {
                    "type": "body",
                    "text": (
                        "To avoid blind spots during a cluster-wide outage, scrape :9090/metrics using an out-of-band meta-monitoring Prometheus instance "
                        "deployed in a separate failure domain."
                    ),
                },
            ],
        ),
        # Page 16
        (
            "16. Error Code Reference — Ingestion & Authentication (ERR-4001 to ERR-4019)",
            [
                {
                    "type": "body",
                    "text": (
                        "Structured error codes appear in gateway JSON responses under the error_code field and in structured logs under code=ERR-XXXX."
                    ),
                },
                {
                    "type": "table",
                    "rows": [
                        ["Code", "Symbol", "Root Cause & Remediation"],
                        ["ERR-4001", "InvalidBearerToken", "Token expired, malformed, or revoked; rotate API key in tenant portal"],
                        ["ERR-4003", "LabelLimitExceeded", "Sample exceeds 64 labels; drop high-churn labels in OTel Collector processor"],
                        ["ERR-4007", "TimestampOutOfWindow", "Sample timestamp outside [--ingest-ooo-window-min, +5m]; verify NTP sync"],
                        ["ERR-4011", "PayloadTooLarge", "Uncompressed OTLP batch &gt; 16 MiB; reduce collector batch send_batch_max_size"],
                        ["ERR-4014", "TenantCardinalityCap", "Tenant exceeded 115% active series cap; purge stale pods or upgrade tier"],
                        ["ERR-4019", "BackpressureHardDrop", "Gateway ring buffer &gt; 92% full; scale storage replicas or shed debug logs"],
                    ],
                },
            ],
        ),
        # Page 17
        (
            "17. Error Code Reference — Storage, WAL & Compaction (ERR-4201 to ERR-4215)",
            [
                {
                    "type": "body",
                    "text": (
                        "Storage subsystem errors originate inside meridian-storage pods and are forwarded to operators via Kubernetes Events and Prometheus alerts."
                    ),
                },
                {
                    "type": "table",
                    "rows": [
                        ["Code", "Symbol", "Root Cause & Remediation"],
                        ["ERR-4201", "WalDiskFull", "WAL mount usage &gt;= 95%; expand PVC or force L0 flush + object upload"],
                        ["ERR-4204", "MemTableBacklogCritical", "More than 3 frozen MemTables waiting on flush; inspect NVMe iostat latency"],
                        ["ERR-4209", "WalCrcMismatch", "Corrupted WAL frame checksum (hardware bit-rot or unclean power cut); run meridianctl wal repair --truncate-corrupt-tail"],
                        ["ERR-4211", "CompactionThreadStarved", "L0 blocks accumulated &gt; 16; increase --compaction-max-threads or IO limit"],
                        ["ERR-4215", "ObjectUploadFailed", "S3/GCS PutObject failed after 5 retries; check IAM role / KMS key policy"],
                    ],
                },
                {
                    "type": "callout",
                    "text": (
                        "<b>Important for ERR-4209:</b> Always copy the damaged seg-*.wal file to quarantine before running --truncate-corrupt-tail so "
                        "forensic recovery can replay uncorrupted frames."
                    ),
                },
            ],
        ),
        # Page 18
        (
            "18. Error Code Reference — Consensus, Replication & Query (ERR-4301 to ERR-4314)",
            [
                {
                    "type": "table",
                    "rows": [
                        ["Code", "Symbol", "Root Cause & Remediation"],
                        ["ERR-4102", "SampleLimitExceeded", "Query touched &gt; 50M raw samples; narrow time range or add label filters"],
                        ["ERR-4108", "QueryDeadlineExceeded", "Execution exceeded --query-timeout-sec (30s); inspect slow shard logs"],
                        ["ERR-4302", "WriteQuorumUnavailable", "Fewer than W=2 replicas ACKed write within 1,200 ms; check pod restarts"],
                        ["ERR-4306", "RaftLeaderUnknown", "Raft cluster in active election; verify network reachability on port 7000"],
                        ["ERR-4310", "HintedHandoffOverflow", "Peer outage exceeded 12 GiB handoff buffer; replace dead storage node"],
                        ["ERR-4314", "ClockSkewViolation", "Node clock drift &gt; 250 ms detected vs Raft leader; restart chronyd/ntpd"],
                    ],
                },
                {
                    "type": "body",
                    "text": (
                        "Error codes ERR-4302 and ERR-4306 automatically trigger circuit breakers in meridian-gateway to fail fast after 300 ms rather than "
                        "exhausting collector connection pools."
                    ),
                },
            ],
        ),
        # Page 19
        (
            "19. CLI & Environment Flag Reference Matrix",
            [
                {
                    "type": "body",
                    "text": (
                        "Configuration precedence follows: CLI flags &gt; Environment variables (MERIDIAN_*) &gt; YAML config file &gt; compiled defaults."
                    ),
                },
                {
                    "type": "table",
                    "rows": [
                        ["CLI Flag / Env Var", "Default", "Description"],
                        ["--wal-sync-interval-ms", "250", "Fsync period when MERIDIAN_WAL_FSYNC_MODE=periodic"],
                        ["MERIDIAN_WAL_FSYNC_MODE", "periodic", "Durability mode: strict | periodic | os_buffered"],
                        ["--compaction-max-threads", "6", "Max concurrent background compaction workers"],
                        ["--raft-heartbeat-ms", "150", "Raft leader heartbeat cadence in milliseconds"],
                        ["--raft-election-timeout-ms", "1500", "Follower election timeout before PreVote"],
                        ["--ingest-ooo-window-min", "15", "Accepted out-of-order sample window in minutes"],
                        ["--local-hot-retention-days", "14", "Local NVMe retention before S3/GCS tiering"],
                        ["--query-timeout-sec", "30", "Hard PromQL/TraceQL execution deadline"],
                    ],
                },
            ],
        ),
        # Page 20
        (
            "20. Incident Runbook 01 — WAL Stall & Disk Saturation Recovery",
            [
                {
                    "type": "body",
                    "text": (
                        "<b>Trigger:</b> Alert MeridianWalDiskCritical (ERR-4201) or ERR-4209 (WalCrcMismatch) during shard startup."
                    ),
                },
                {"type": "h2", "text": "20.1 Triage & Recovery Steps"},
                {
                    "type": "bullets",
                    "items": [
                        "<b>1. Confirm Disk Headroom:</b> Run df -h /var/lib/meridian/wal and iostat -xz 1 5 inside the affected pod.",
                        "<b>2. Quarantine Corrupt Tail (if ERR-4209):</b> Copy active segment to /tmp/quarantine/ and run meridianctl wal repair --shard &lt;id&gt; --truncate-corrupt-tail.",
                        "<b>3. Force Immediate Flush &amp; Upload:</b> Trigger meridianctl storage flush --all-shards &amp;&amp; meridianctl tiering sync to reclaim sealed WAL segments.",
                        "<b>4. Verify Replica Catch-up:</b> Confirm meridian_wal_replay_lag_seconds == 0 before marking incident mitigated.",
                    ],
                },
            ],
        ),
        # Page 21
        (
            "21. Incident Runbook 02 — Raft Split-Brain & Quorum Loss Recovery",
            [
                {
                    "type": "body",
                    "text": (
                        "<b>Trigger:</b> ERR-4306 (RaftLeaderUnknown) persisting &gt; 10 seconds or ERR-4302 (WriteQuorumUnavailable) across multiple AZs."
                    ),
                },
                {"type": "h2", "text": "21.1 Diagnosis & Safe Quorum Restoration"},
                {
                    "type": "bullets",
                    "items": [
                        "<b>1. Inspect Voter Health:</b> Run meridianctl raft status --endpoints=raft-0:7000,raft-1:7000,raft-2:7000.",
                        "<b>2. Check Network &amp; Clock Drift:</b> Verify TCP 7000 connectivity and ensure NTP offset &lt; 50 ms (prevents ERR-4314).",
                        "<b>3. Permanent Majority Loss Only:</b> If 2 of 3 voters lost disks permanently, bootstrap a single survivor via meridianctl raft recover-quorum --force-single-voter --snapshot /backups/latest.snap, then rejoin fresh voters.",
                    ],
                },
                {
                    "type": "callout",
                    "text": (
                        "<b>Warning:</b> Never run --force-single-voter while partitioned voters are still reachable on the network; doing so creates dual leaders."
                    ),
                },
            ],
        ),
        # Page 22
        (
            "22. Incident Runbook 03 — High-Cardinality Label Explosion & Query OOM",
            [
                {
                    "type": "body",
                    "text": (
                        "<b>Trigger:</b> Sudden surge in ERR-4014 (TenantCardinalityCap) or querier pods restarting with OOMKilled (Exit Code 137)."
                    ),
                },
                {
                    "type": "bullets",
                    "items": [
                        "<b>1. Identify Offending Label:</b> Run meridianctl cardinality top-labels --tenant &lt;id&gt; --limit 10 to locate unbounded keys (commonly request_id, trace_id, or user_email).",
                        "<b>2. Apply Dynamic Drop Rule:</b> Push an immediate gateway drop filter via meridianctl policy add-drop-label --tenant &lt;id&gt; --label request_id.",
                        "<b>3. Compact Tombstones:</b> Schedule an off-peak L1 compaction pass to purge orphaned Roaring bitmaps and reclaim MemTable heap.",
                    ],
                },
            ],
        ),
        # Page 23
        (
            "23. Performance Sizing & Hardware Capacity Benchmarks",
            [
                {
                    "type": "body",
                    "text": (
                        "Reference sizing figures measured on AWS i4i.2xlarge instances (8 vCPU, 64 GiB RAM, 1.875 TB Nitro NVMe) running Meridian Core v4.2.3 "
                        "with RF=3 and periodic WAL fsync (250 ms):"
                    ),
                },
                {
                    "type": "table",
                    "rows": [
                        ["Cluster Profile", "Nodes (Storage)", "Sustained Ingest", "Hot Retention (14d)"],
                        ["Small (Dev/Stage)", "3 pods", "250k samples/s", "1.2 TB compressed"],
                        ["Medium (Prod)", "9 pods", "1.8M samples/s", "8.5 TB compressed"],
                        ["Large (Enterprise)", "24 pods", "5.5M samples/s", "24 TB compressed"],
                    ],
                },
                {
                    "type": "body",
                    "text": (
                        "Plan 12 GiB of RAM per 1 million active time series plus 25% headroom for MemTable double buffering and page cache."
                    ),
                },
            ],
        ),
        # Page 24
        (
            "24. Disaster Recovery, Cross-Region Replication & Snapshot Restore",
            [
                {
                    "type": "body",
                    "text": (
                        "For Recovery Point Objective (RPO) &lt;= 5 minutes and Recovery Time Objective (RTO) &lt;= 15 minutes, enable asynchronous S3/GCS "
                        "Cross-Region Replication (CRR) on the tiering bucket alongside hourly Raft metadata snapshots."
                    ),
                },
                {
                    "type": "code",
                    "text": (
                        "# Restore cluster state into DR region (us-west-2)\n"
                        "meridianctl cluster restore \\\n"
                        "  --raft-snapshot s3://meridian-dr-west/snapshots/latest.snap \\\n"
                        "  --parquet-source s3://meridian-dr-west/telemetry/ \\\n"
                        "  --target-namespace prod-observability-dr"
                    ),
                },
                {
                    "type": "body",
                    "text": (
                        "DR validation drills must execute quarterly using chaos-injected primary region blackholing to verify DNS failover and OTLP collector "
                        "re-routing."
                    ),
                },
            ],
        ),
        # Page 25
        (
            "25. Appendix — API Endpoints, Webhook Payloads & Escalation Matrix",
            [
                {
                    "type": "table",
                    "rows": [
                        ["Endpoint", "Method", "Purpose"],
                        ["/v2/ingest/otlp", "POST", "Ingest Zstd-compressed OTLP metrics/traces/logs"],
                        ["/v2/ingest/prom", "POST", "Prometheus Remote Write snappy endpoint"],
                        ["/v2/query_range", "GET/POST", "PromQL range query across hot NVMe and cold Parquet"],
                        ["/v2/admin/quotas", "PUT", "Update tenant sustained samples/s and series cap"],
                        ["/healthz/ready", "GET", "Readiness probe (verifies WAL mount & Raft ring lease)"],
                    ],
                },
                {"type": "h2", "text": "25.1 On-Call Escalation Matrix"},
                {
                    "type": "bullets",
                    "items": [
                        "<b>SEV-1 (Data loss / Quorum down &gt; 5m):</b> Page Primary Observability SRE + Storage Kernel Lead within 5 minutes.",
                        "<b>SEV-2 (Ingest p99 &gt; 90ms / L0 backlog &gt; 12):</b> Page Primary SRE within 15 minutes; review compaction IO limits.",
                        "<b>SEV-3 (Single tenant ERR-4014 cardinality cap):</b> Notify tenant owner via Slack webhook #obs-quota-alerts.",
                    ],
                },
            ],
        ),
    ]


def _render_block(block: dict) -> str:
    btype = block["type"]
    if btype == "subtitle":
        return f'<p class="subtitle">{block["text"]}</p>'
    if btype == "h2":
        return f'<h2>{block["text"]}</h2>'
    if btype == "body":
        return f'<p>{block["text"]}</p>'
    if btype == "bullets":
        items = "".join(f"<li>{item}</li>" for item in block["items"])
        return f"<ul>{items}</ul>"
    if btype == "code":
        return f"<pre>{html.escape(block['text'])}</pre>"
    if btype == "callout":
        return f'<div class="callout">{block["text"]}</div>'
    if btype == "table":
        rows = block["rows"]
        head = "".join(f"<th>{html.escape(cell)}</th>" for cell in rows[0])
        body_rows = []
        for row in rows[1:]:
            cells = "".join(f"<td>{html.escape(cell)}</td>" for cell in row)
            body_rows.append(f"<tr>{cells}</tr>")
        return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"
    return ""


def generate_pdf(output_path: Path = OUTPUT_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pages = _page_sections()
    doc = fitz.open()
    page_rect = fitz.paper_rect("letter")
    content_rect = fitz.Rect(50, 50, page_rect.width - 50, page_rect.height - 54)

    for idx, (heading, blocks) in enumerate(pages):
        page = doc.new_page(width=page_rect.width, height=page_rect.height)
        title_html = '<h1 class="doc-title">Meridian Core v4.2</h1>' if idx == 0 else ""
        blocks_html = "".join(_render_block(b) for b in blocks)
        page_html = (
            f"{title_html}<h1 class='sec-title'>{heading}</h1>{blocks_html}"
        )
        page.insert_htmlbox(content_rect, page_html, css=PAGE_CSS)

        # Clean footer with page number
        page.insert_text(
            fitz.Point(50, page_rect.height - 28),
            "Meridian Core v4.2 Architecture & Operations Manual",
            fontsize=8,
            color=(0.39, 0.45, 0.55),
        )
        page.insert_text(
            fitz.Point(page_rect.width - 108, page_rect.height - 28),
            f"Page {idx + 1} of {len(pages)}",
            fontsize=8,
            color=(0.39, 0.45, 0.55),
        )

    doc.save(str(output_path), garbage=4, deflate=True)
    doc.close()
    return output_path


if __name__ == "__main__":
    path = generate_pdf()
    print(f"Generated {path}")
