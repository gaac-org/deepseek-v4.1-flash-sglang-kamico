#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# setup_netem_wan.sh — Real Linux `tc netem` + `tbf` Low-BW WAN Shaper & Calibration Receipt
#
# Configures real kernel-level bidirectional WAN shaping (e.g., 0.5 Mbps or 1.0 Mbps
# + 300 ms RTT = 150 ms per direction on loopback/veth/NIC), runs automated `ping` +
# throughput calibration, and writes a verifiable JSON receipt!
#
# Safety:
#   - Supports `--dry-run` (prints exact `tc` commands without touching kernel qdiscs).
#   - Supports `--teardown` to cleanly remove root qdisc and restore full LAN speed.
#   - NEVER modifies firewall/routing tables or production cluster interfaces unless
#     explicitly passed `--iface <name>`.
#
# Examples:
#   sudo ./setup_netem_wan.sh --iface lo --rate-mbps 1.0 --rtt-ms 300 \
#        --calibrate-json ./netem_1m_300ms_receipt.json
#   sudo ./setup_netem_wan.sh --iface lo --rate-mbps 0.5 --rtt-ms 300 \
#        --calibrate-json ./netem_05m_300ms_receipt.json
#   sudo ./setup_netem_wan.sh --iface lo --teardown

set -euo pipefail

IFACE="lo"
RATE_MBPS="1.0"
RTT_MS="300"
BURST_BYTES="32768"
LATENCY_MS="400"
PING_TARGET="127.0.0.1"
PING_COUNT="10"
IPERF_HOST=""
IPERF_PORT="5201"
CALIBRATE_JSON=""
TEARDOWN=0
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $0 [options]
  --iface <dev>            Network interface (default: lo)
  --rate-mbps <float>      Bandwidth cap in Mbps (e.g. 0.5 or 1.0; default: 1.0)
  --rtt-ms <int>           Target full RTT in ms (applied as rtt/2 per direction; default: 300)
  --burst-bytes <int>      TBF burst bucket bytes (default: 32768)
  --ping-target <ip>       Target IP for ping RTT calibration (default: 127.0.0.1)
  --ping-count <int>       Number of ping probes (default: 10)
  --iperf-host <ip>        Optional iperf3 server IP for throughput calibration
  --iperf-port <port>      Optional iperf3 port (default: 5201)
  --calibrate-json <path>  Write verifiable calibration receipt JSON
  --teardown               Remove tc qdisc on --iface and exit
  --dry-run                Print tc commands without applying
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --iface) IFACE="$2"; shift 2 ;;
        --rate-mbps) RATE_MBPS="$2"; shift 2 ;;
        --rtt-ms) RTT_MS="$2"; shift 2 ;;
        --burst-bytes) BURST_BYTES="$2"; shift 2 ;;
        --ping-target) PING_TARGET="$2"; shift 2 ;;
        --ping-count) PING_COUNT="$2"; shift 2 ;;
        --iperf-host) IPERF_HOST="$2"; shift 2 ;;
        --iperf-port) IPERF_PORT="$2"; shift 2 ;;
        --calibrate-json) CALIBRATE_JSON="$2"; shift 2 ;;
        --teardown) TEARDOWN=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
    esac
done

run_cmd() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[DRY-RUN] $*"
    else
        "$@"
    fi
}

if [[ "$TEARDOWN" -eq 1 ]]; then
    echo "Removing tc qdisc on interface ${IFACE}..."
    run_cmd tc qdisc del dev "$IFACE" root 2>/dev/null || true
    if [[ "$DRY_RUN" -eq 0 ]]; then
        tc qdisc show dev "$IFACE"
    fi
    exit 0
fi

# On loopback (`lo`), packets traverse egress TWICE per RTT (client->server + server->client),
# so netem delay = RTT_MS / 2 yields exact RTT_MS!
# For a physical NIC between two hosts where only one side is shaped, pass --rtt-ms accordingly
# or shape both ends with RTT_MS / 2.
ONE_WAY_MS=$(python3 -c "print(f'{float(${RTT_MS})/2.0:.1f}')")
RATE_KBIT=$(python3 -c "print(int(round(float(${RATE_MBPS}) * 1000)))")

echo "Configuring Linux tc netem+tbf on ${IFACE}: rate=${RATE_KBIT}kbit (${RATE_MBPS} Mbps), one_way_delay=${ONE_WAY_MS}ms (target RTT=${RTT_MS}ms)"

run_cmd tc qdisc del dev "$IFACE" root 2>/dev/null || true
run_cmd tc qdisc add dev "$IFACE" root handle 1: netem delay "${ONE_WAY_MS}ms"
run_cmd tc qdisc add dev "$IFACE" parent 1:1 handle 10: tbf rate "${RATE_KBIT}kbit" burst "${BURST_BYTES}" latency "${LATENCY_MS}ms"

if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] tc qdisc show dev ${IFACE}"
    echo "[DRY-RUN] ping -c ${PING_COUNT} -i 0.2 ${PING_TARGET}"
    exit 0
fi

QDISC_SHOW=$(tc qdisc show dev "$IFACE")
echo "$QDISC_SHOW"

# Automated ping calibration
PING_OUT=$(ping -c "$PING_COUNT" -i 0.2 "$PING_TARGET" 2>&1 || true)
echo "$PING_OUT" | tail -n 3

IPERF_JSON="{}"
if [[ -n "$IPERF_HOST" ]] && command -v iperf3 >/dev/null 2>&1; then
    IPERF_JSON=$(iperf3 -c "$IPERF_HOST" -p "$IPERF_PORT" -t 5 -J 2>/dev/null || echo "{}")
fi

if [[ -n "$CALIBRATE_JSON" ]]; then
    python3 - "$IFACE" "$RATE_MBPS" "$RATE_KBIT" "$RTT_MS" "$ONE_WAY_MS" "$QDISC_SHOW" "$PING_OUT" "$IPERF_JSON" "$CALIBRATE_JSON" <<'PY'
import datetime, json, re, sys

iface, rate_mbps, rate_kbit, rtt_ms, one_way_ms, qdisc_show, ping_out, iperf_raw, out_path = sys.argv[1:10]
m = re.search(r"min/avg/max/(?:mdev|stddev)\s*=\s*([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)", ping_out)
ping_stats = {}
if m:
    ping_stats = {
        "min_ms": float(m.group(1)),
        "avg_ms": float(m.group(2)),
        "max_ms": float(m.group(3)),
        "mdev_ms": float(m.group(4)),
    }
try:
    iperf_parsed = json.loads(iperf_raw)
except Exception:
    iperf_parsed = {}

bps = None
if isinstance(iperf_parsed, dict):
    bps = (iperf_parsed.get("end", {}).get("sum_sent", {}) or {}).get("bits_per_second")

receipt = {
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "mode": "linux_tc_netem_tbf",
    "iface": iface,
    "target_rate_mbps": float(rate_mbps),
    "target_rate_kbit": int(rate_kbit),
    "target_rtt_ms": float(rtt_ms),
    "applied_one_way_delay_ms": float(one_way_ms),
    "tc_qdisc_show": qdisc_show.splitlines(),
    "ping_calibration": ping_stats,
    "iperf3_bits_per_second": bps,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(receipt, f, indent=2)
print(f"Wrote netem calibration receipt -> {out_path}")
PY
fi
