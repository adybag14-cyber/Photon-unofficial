"""PHOTON v4 Extreme Decode Lab Sweep (Targeting 800+ tok/s Single-Stream Coding & Agentic Decode on RTX 4090).

Measures:
  Part 1: Exact physical verification ceiling (pp64 / pp128 / pp256 / pp512 / pp1024) on IQ3_S, Q2_K_XL, IQ2_S.
  Part 2: Real 5-task coding & agentic suite (1K-2K token TypeScript/React edits, Python service refactors,
          C++ kernel edits, Hermes write_file tool-call updates, and novel from-scratch coding):
          - Deep ngram-mod(m=128, 256, 384, 512) with -ub 1024 single-ubatch verification
          - 3-stage cascades: ngram-mod + ngram-cache / ngram-map-k4v + draft-dspark
          - --spec-draft-backend-sampling (GPU-side draft sampling)
          - Temperature sweep: temp=0.0 (coding deterministic), temp=0.2, temp=1.0(min_p=0.05), temp=1.0(raw)
          - Quantization frontier: IQ3_S (99.2% ret.) vs Q2_K_XL vs IQ2_S (8.36 GiB)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
LLAMA_SERVER = r"C:\Users\adyba\llama-b13030\llama-server.exe"
DRAFT_Q4 = os.path.join(ROOT_DIR, "weights", "drafts", "dspark-Inkling-2-Mini-Q4_0.gguf")
MODELS = {
    "IQ3_S": r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
    "Q2_K_XL": r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf",
    "IQ2_S": r"C:\Users\adyba\Downloads\Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
}

# --- Realistic 1,200-1,800 token coding & agentic files (exact real-world IDE editing & tool-call workloads!) ---

TS_STOREFRONT_FILE = r"""import React, { useMemo, useState, useCallback, useEffect } from 'react';

export type ShoeCategory = 'All' | 'Running' | 'Training' | 'Basketball' | 'Lifestyle';

export interface ShoeProduct {
  id: string;
  sku: string;
  name: string;
  subtitle: string;
  category: Exclude<ShoeCategory, 'All'>;
  priceUsd: number;
  accentHex: string;
  secondaryHex: string;
  badge?: 'NEW DROP' | 'LIMITED' | 'PRO SPEC' | 'BESTSELLER';
  rating: number;
  reviewCount: number;
  weightGrams: number;
  dropMm: number;
  sizes: number[];
  description: string;
  techHighlights: string[];
}

export interface CartEntry {
  product: ShoeProduct;
  size: number;
  quantity: number;
}

export const CATALOG_PRODUCTS: ShoeProduct[] = [
  {
    id: 'stride-aero-pulse-1',
    sku: 'STR-AP-001',
    name: 'Stride Aero Pulse Carbon',
    subtitle: 'Marathon Race-Day Super Trainer',
    category: 'Running',
    priceUsd: 245,
    accentHex: '#D1FF00',
    secondaryHex: '#12151A',
    badge: 'NEW DROP',
    rating: 4.9,
    reviewCount: 412,
    weightGrams: 196,
    dropMm: 8,
    sizes: [7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 12],
    description: 'Full-length forked carbon propulsion plate embedded inside dual-density nitrogen-infused PEBA midsole foam for explosive toe-off.',
    techHighlights: ['Forked Carbon Plate', 'Dual-Density PEBA Foam', 'Mono-Mesh Vapor Upper', 'Wet-Grip Waffle Outsole'],
  },
  {
    id: 'stride-volt-edge-2',
    sku: 'STR-VE-002',
    name: 'Stride Volt Edge 4',
    subtitle: 'High-Intensity Cross Trainer',
    category: 'Training',
    priceUsd: 165,
    accentHex: '#FF5B1A',
    secondaryHex: '#181A1F',
    badge: 'PRO SPEC',
    rating: 4.8,
    reviewCount: 289,
    weightGrams: 312,
    dropMm: 4,
    sizes: [7, 8, 8.5, 9, 9.5, 10, 10.5, 11, 12, 13],
    description: 'Wide anatomical heel base with thermoplastic lateral containment wing engineered for heavy barbell lifts and sled pushes.',
    techHighlights: ['Zero-Compression Heel', 'Rope-Wrap Midfoot Guard', 'Ballistic Ripstop Mesh', '360 Lockdown Cage'],
  },
  {
    id: 'stride-sky-apex-3',
    sku: 'STR-SA-003',
    name: 'Stride Sky Apex Low',
    subtitle: 'Court Performance Basketball',
    category: 'Basketball',
    priceUsd: 190,
    accentHex: '#00E5FF',
    secondaryHex: '#0D131C',
    badge: 'LIMITED',
    rating: 4.9,
    reviewCount: 198,
    weightGrams: 348,
    dropMm: 6,
    sizes: [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 13, 14],
    description: 'Forefoot dual-chamber air pod paired with multidirectional herringbone traction built for sudden lateral deceleration.',
    techHighlights: ['Forefoot Air Zoom Pod', 'Carbon Shank Torsion', 'Radial Herringbone Rubber', 'Sculpted Achilles Collar'],
  },
  {
    id: 'stride-cloud-drift-4',
    sku: 'STR-CD-004',
    name: 'Stride Cloud Drift Editorial',
    subtitle: 'Minimalist Everyday Architectural Runner',
    category: 'Lifestyle',
    priceUsd: 155,
    accentHex: '#E8EDF5',
    secondaryHex: '#1A1E26',
    badge: 'BESTSELLER',
    rating: 4.7,
    reviewCount: 641,
    weightGrams: 264,
    dropMm: 10,
    sizes: [6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11, 12],
    description: 'Seamless 3D-knitted upper fused to a sculpted geometric EVA rocker sole designed for 14-hour urban comfort.',
    techHighlights: ['3D Engineered Knit', 'Sculpted Rocker Geometry', 'Memory Foam Footbed', 'Recycled Rubber Pods'],
  },
  {
    id: 'stride-tempo-nova-5',
    sku: 'STR-TN-005',
    name: 'Stride Tempo Nova GTX',
    subtitle: 'All-Weather Daily Mileage Trainer',
    category: 'Running',
    priceUsd: 180,
    accentHex: '#7CFF6B',
    secondaryHex: '#111914',
    rating: 4.8,
    reviewCount: 325,
    weightGrams: 278,
    dropMm: 8,
    sizes: [7, 7.5, 8, 8.5, 9, 9.5, 10, 11, 12],
    description: 'Waterproof breathable membrane paired with high-abrasion lugged outsole for wet asphalt and light gravel loops.',
    techHighlights: ['Waterproof Membrane', 'High-Rebound React Core', '360 Reflective Piping', 'Storm-Lug Outsole'],
  },
  {
    id: 'stride-kinetix-core-6',
    sku: 'STR-KC-006',
    name: 'Stride Kinetix Core Knit',
    subtitle: 'Studio Mobility & Conditioning',
    category: 'Training',
    priceUsd: 140,
    accentHex: '#C084FC',
    secondaryHex: '#16131F',
    rating: 4.6,
    reviewCount: 154,
    weightGrams: 242,
    dropMm: 5,
    sizes: [6, 7, 7.5, 8, 8.5, 9, 9.5, 10, 11],
    description: 'Flexible split-groove forefoot outsole with sock-like compression collar for plyometrics, agility drills, and studio circuits.',
    techHighlights: ['Flex-Groove Outsole', 'Compression Knit Bootie', 'Dual-Zone Midsole', 'Ultra-Light Heel Clip'],
  },
];

export function formatUsd(amount: number): string {
  return `$${amount.toFixed(0)}`;
}

export function computeCartSummary(items: CartEntry[], freeShipThreshold = 200) {
  const subtotal = items.reduce((sum, item) => sum + item.product.priceUsd * item.quantity, 0);
  const itemCount = items.reduce((sum, item) => sum + item.quantity, 0);
  const shipping = subtotal === 0 || subtotal >= freeShipThreshold ? 0 : 14;
  const estimatedTax = Math.round(subtotal * 0.0825 * 100) / 100;
  const total = Math.round((subtotal + shipping + estimatedTax) * 100) / 100;
  const remainingForFreeShip = Math.max(0, freeShipThreshold - subtotal);
  return { subtotal, itemCount, shipping, estimatedTax, total, remainingForFreeShip };
}

export function useStorefrontState() {
  const [selectedCategory, setSelectedCategory] = useState<ShoeCategory>('All');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [sortBy, setSortBy] = useState<'featured' | 'price-asc' | 'price-desc' | 'rating'>('featured');
  const [cart, setCart] = useState<CartEntry[]>([]);
  const [drawerOpen, setDrawerOpen] = useState<boolean>(false);

  const filteredProducts = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = CATALOG_PRODUCTS.filter((p) => {
      if (selectedCategory !== 'All' && p.category !== selectedCategory) return false;
      if (!q) return true;
      return (
        p.name.toLowerCase().includes(q) ||
        p.subtitle.toLowerCase().includes(q) ||
        p.description.toLowerCase().includes(q) ||
        p.techHighlights.some((t) => t.toLowerCase().includes(q))
      );
    });
    if (sortBy === 'price-asc') return [...list].sort((a, b) => a.priceUsd - b.priceUsd);
    if (sortBy === 'price-desc') return [...list].sort((a, b) => b.priceUsd - a.priceUsd);
    if (sortBy === 'rating') return [...list].sort((a, b) => b.rating - a.rating);
    return list;
  }, [selectedCategory, searchQuery, sortBy]);

  const addToCart = useCallback((product: ShoeProduct, size: number) => {
    setCart((prev) => {
      const idx = prev.findIndex((e) => e.product.id === product.id && e.size === size);
      if (idx >= 0) {
        const next = [...prev];
        next[idx] = { ...next[idx], quantity: next[idx].quantity + 1 };
        return next;
      }
      return [...prev, { product, size, quantity: 1 }];
    });
    setDrawerOpen(true);
  }, []);

  const updateQuantity = useCallback((productId: string, size: number, delta: number) => {
    setCart((prev) =>
      prev
        .map((entry) =>
          entry.product.id === productId && entry.size === size
            ? { ...entry, quantity: entry.quantity + delta }
            : entry
        )
        .filter((entry) => entry.quantity > 0)
    );
  }, []);

  const clearCart = useCallback(() => setCart([]), []);
  const summary = useMemo(() => computeCartSummary(cart), [cart]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && drawerOpen) setDrawerOpen(false);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [drawerOpen]);

  return {
    selectedCategory,
    setSelectedCategory,
    searchQuery,
    setSearchQuery,
    sortBy,
    setSortBy,
    filteredProducts,
    cart,
    drawerOpen,
    setDrawerOpen,
    addToCart,
    updateQuantity,
    clearCart,
    summary,
  };
}
"""

PY_SERVICE_FILE = r'''from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("telemetry.gateway")


@dataclass
class MetricEvent:
    tenant_id: str
    service_name: str
    metric_name: str
    value: float
    timestamp_ms: int
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class RateBucket:
    tokens: float
    last_refill_s: float
    capacity: float
    refill_per_sec: float


class TelemetryGatewayService:
    """High-throughput ingestion gateway with HMAC auth, token-bucket rate limiting, and windowed aggregation."""

    def __init__(
        self,
        signing_secret: bytes,
        max_batch_size: int = 512,
        default_rps: float = 250.0,
        burst_multiplier: float = 2.0,
        flush_interval_s: float = 5.0,
    ) -> None:
        self._signing_secret = signing_secret
        self.max_batch_size = max_batch_size
        self.default_rps = default_rps
        self.burst_multiplier = burst_multiplier
        self.flush_interval_s = flush_interval_s
        self._buckets: Dict[str, RateBucket] = {}
        self._buffer: List[MetricEvent] = []
        self._rollups: Dict[Tuple[str, str], Dict[str, float]] = {}
        self._rejected_auth = 0
        self._rejected_rate = 0
        self._accepted_events = 0
        self._lock = asyncio.Lock()

    def verify_signature(self, tenant_id: str, payload: bytes, signature_hex: str) -> bool:
        expected = hmac.new(self._signing_secret, tenant_id.encode("utf-8") + b":" + payload, hashlib.sha256).hexdigest()
        ok = hmac.compare_digest(expected, signature_hex.strip().lower())
        if not ok:
            self._rejected_auth += 1
            logger.warning("HMAC verification failed for tenant=%s", tenant_id)
        return ok

    def allow_request(self, tenant_id: str, cost: float = 1.0, now_s: Optional[float] = None) -> bool:
        t = time.monotonic() if now_s is None else now_s
        bucket = self._buckets.get(tenant_id)
        if bucket is None:
            cap = self.default_rps * self.burst_multiplier
            bucket = RateBucket(tokens=cap, last_refill_s=t, capacity=cap, refill_per_sec=self.default_rps)
            self._buckets[tenant_id] = bucket
        elapsed = max(0.0, t - bucket.last_refill_s)
        bucket.tokens = min(bucket.capacity, bucket.tokens + elapsed * bucket.refill_per_sec)
        bucket.last_refill_s = t
        if bucket.tokens >= cost:
            bucket.tokens -= cost
            return True
        self._rejected_rate += 1
        return False

    async def ingest_batch(self, tenant_id: str, events: List[MetricEvent]) -> Dict[str, Any]:
        if len(events) > self.max_batch_size:
            raise ValueError(f"Batch size {len(events)} exceeds max_batch_size={self.max_batch_size}")
        if not self.allow_request(tenant_id, cost=float(max(1, len(events)))):
            return {"status": "rate_limited", "accepted": 0, "tenant_id": tenant_id}
        async with self._lock:
            for ev in events:
                if ev.tenant_id != tenant_id:
                    continue
                self._buffer.append(ev)
                self._accepted_events += 1
                key = (ev.tenant_id, ev.metric_name)
                agg = self._rollups.get(key)
                if agg is None:
                    self._rollups[key] = {
                        "count": 1.0,
                        "sum": ev.value,
                        "min": ev.value,
                        "max": ev.value,
                    }
                else:
                    agg["count"] += 1.0
                    agg["sum"] += ev.value
                    agg["min"] = min(agg["min"], ev.value)
                    agg["max"] = max(agg["max"], ev.value)
        return {"status": "ok", "accepted": len(events), "buffered": len(self._buffer)}

    async def flush_to_sink(self, sink_fn) -> int:
        async with self._lock:
            if not self._buffer:
                return 0
            batch = list(self._buffer)
            self._buffer.clear()
        await sink_fn(batch)
        return len(batch)

    def get_tenant_rollup(self, tenant_id: str) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for (tid, mname), stats in self._rollups.items():
            if tid == tenant_id:
                cnt = max(1.0, stats["count"])
                out[mname] = {
                    "count": stats["count"],
                    "mean": stats["sum"] / cnt,
                    "min": stats["min"],
                    "max": stats["max"],
                }
        return out

    def health_snapshot(self) -> Dict[str, Any]:
        return {
            "accepted_events": self._accepted_events,
            "buffered_events": len(self._buffer),
            "rejected_auth": self._rejected_auth,
            "rejected_rate": self._rejected_rate,
            "active_tenants": len(self._buckets),
        }
'''


def kill_llama() -> None:
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | Stop-Process -Force"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(0.6)


def post_json(port: int, path: str, obj: Dict[str, Any], timeout: float = 180.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_json(port: int, path: str) -> Any:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_up(port: int, timeout_s: float = 60.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            get_json(port, "/health")
            return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"llama-server on {port} failed to boot")


def get_vram_mib() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip()
    return float(out.splitlines()[0])


def make_prompt(user_msg: str, effort: str = "0", tools: Optional[List[Dict]] = None) -> str:
    parts = []
    if tools:
        parts.append(
            "<|message_system|>tool_declare<|content_xml|>"
            + json.dumps(tools, sort_keys=True, separators=(",", ":"))
            + "<|end_message|>"
        )
    parts.append(f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>")
    parts.append(f"<|message_user|><|content_text|>{user_msg}<|end_message|>")
    if effort != "0":
        parts.append("<|message_model|><|content_thinking|>")
    elif tools:
        parts.append("<|message_model|>")
    else:
        parts.append("<|message_model|><|content_text|>")
    return "".join(parts)


WRITE_FILE_TOOLS = [{
    "description": "Write complete updated file content to disk",
    "name": "write_file",
    "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    },
    "type": "function",
}]


def build_tasks() -> List[Dict[str, Any]]:
    return [
        {
            "name": "ts_storefront_edit_1500t",
            "prompt": make_prompt(
                "Update this TypeScript React storefront module with two surgical changes while keeping ALL other code, products, comments, and functions verbatim:\n"
                "1. Add `inStock: boolean;` to `ShoeProduct` and set `inStock: true` on every product in `CATALOG_PRODUCTS`.\n"
                "2. Change `freeShipThreshold = 200` to `freeShipThreshold = 175` in `computeCartSummary`.\n"
                f"Output ONLY the complete updated TypeScript file:\n```tsx\n{TS_STOREFRONT_FILE}\n```",
                effort="0",
            ),
            "max_tokens": 2200,
            "check_all": ["inStock: boolean", "inStock: true", "freeShipThreshold = 175", "useStorefrontState"],
        },
        {
            "name": "py_gateway_refactor_1000t",
            "prompt": make_prompt(
                "Update `TelemetryGatewayService` with two surgical changes while keeping all other classes, methods, and docstrings verbatim:\n"
                "1. Change `max_batch_size: int = 512` to `max_batch_size: int = 1024`.\n"
                "2. Add `'p99_hint': agg['max']` to the returned dict per metric in `get_tenant_rollup`.\n"
                f"Output ONLY the complete updated Python file:\n```python\n{PY_SERVICE_FILE}\n```",
                effort="0",
            ),
            "max_tokens": 1400,
            "check_all": ["max_batch_size: int = 1024", "p99_hint", "health_snapshot"],
        },
        {
            "name": "hermes_write_file_tool_1500t",
            "prompt": make_prompt(
                "You are Hermes. Call `write_file` with `path='src/storefront.ts'` containing the updated file below with `freeShipThreshold = 150` and `currency: 'USD'` added to the object returned by `computeCartSummary` (keep everything else verbatim).\n"
                f"```tsx\n{TS_STOREFRONT_FILE}\n```",
                effort="0",
                tools=WRITE_FILE_TOOLS,
            ),
            "max_tokens": 2200,
            "check_all": ["write_file", "src/storefront.ts", "freeShipThreshold = 150", "currency"],
        },
        {
            "name": "novel_algorithm_scratch",
            "prompt": make_prompt(
                "Write a clean, well-typed TypeScript implementation of an A* pathfinder on a weighted 2D hex grid with a binary min-heap priority queue, obstacle weights, and path reconstruction. Output only the code.",
                effort="0",
            ),
            "max_tokens": 600,
            "check_all": ["class", "heuristic", "push"],
        },
    ]


def bench_pp_ceiling(model_key: str, ubatch: int = 1024) -> Dict[str, float]:
    port = 18140
    cmd = [
        LLAMA_SERVER, "-m", MODELS[model_key], "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "99", "-c", "8192", "-np", "1", "-b", "2048", "-ub", str(ubatch),
        "-fa", "on", "-ctk", "f16", "-ctv", "f16", "--no-warmup", "--slots",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    res: Dict[str, float] = {}
    try:
        wait_up(port)
        base_str = "export function computeStridePhysics(x: number, y: number, dt: number): number { return x * 0.98 + y * dt; }\n"
        toks_unit = post_json(port, "/tokenize", {"content": base_str, "add_special": False})["tokens"]
        # Warmup
        post_json(port, "/completion", {"prompt": toks_unit[:32], "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        for n_pp in [64, 128, 256, 384, 512, 1024]:
            ptoks = (toks_unit * ((n_pp // len(toks_unit)) + 2))[:n_pp]
            vals = []
            for _ in range(3):
                r = post_json(port, "/completion", {"prompt": ptoks, "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
                vals.append(float(r.get("timings", {}).get("prompt_per_second", 0.0)))
            res[f"pp{n_pp}"] = round(max(vals), 1)
        res["vram_mib"] = round(get_vram_mib(), 1)
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        kill_llama()
    print(f"[PP CEILING {model_key:7s} ub={ubatch}] {json.dumps(res)}", flush=True)
    return res


def bench_profile(
    label: str,
    model_key: str,
    extra_args: List[str],
    tasks: List[Dict[str, Any]],
    ubatch: int = 1024,
    n_ctx: int = 8192,
    temp: float = 0.0,
    min_p: float = 0.0,
    top_p: float = 1.0,
) -> Dict[str, Any]:
    port = 18141
    cmd = [
        LLAMA_SERVER, "-m", MODELS[model_key], "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "99", "-c", str(n_ctx), "-np", "1", "-b", "2048", "-ub", str(ubatch),
        "-fa", "on", "-ctk", "f16", "-ctv", "f16", "--no-warmup", "--slots",
    ] + extra_args
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out: Dict[str, Any] = {"label": label, "model": model_key, "temp": temp, "min_p": min_p, "ubatch": ubatch, "tasks": {}}
    try:
        wait_up(port)
        slots0 = get_json(port, "/slots")[0]
        out["speculative_active"] = bool(slots0.get("speculative", False))
        out["vram_mib"] = round(get_vram_mib(), 1)

        # Warmup
        post_json(port, "/completion", {"prompt": make_prompt("Say OK."), "n_predict": 8, "temperature": 0.0, "cache_prompt": False})

        coding_tps = []
        all_tps = []
        passes = 0
        for t in tasks:
            payload: Dict[str, Any] = {
                "prompt": t["prompt"],
                "n_predict": t["max_tokens"],
                "temperature": temp,
                "min_p": min_p,
                "top_p": top_p,
                "seed": 42,
                "cache_prompt": False,
                "stop": ["<|content_model_end_sampling|>", "<|end_of_text|>", "<eos>"],
            }
            if temp <= 0.0:
                payload["top_k"] = 1
            t0 = time.perf_counter()
            r = post_json(port, "/completion", payload, timeout=180.0)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            tim = r.get("timings", {}) or {}
            txt = str(r.get("content", ""))
            tps = float(tim.get("predicted_per_second", 0.0))
            pred_n = int(tim.get("predicted_n", 0))
            pf_ms = float(tim.get("prompt_ms", 0.0))
            dn = int(tim.get("draft_n", 0))
            da = int(tim.get("draft_n_accepted", 0))
            acc = (da / dn * 100.0) if dn > 0 else 0.0
            # Note: for tool call, llama-server strips special tokens from content unless return_tokens=True,
            # so check the JSON args/payload substrings in content!
            ok = all(sub in txt for sub in t["check_all"])
            if ok:
                passes += 1
            all_tps.append(tps)
            if t["name"] != "novel_algorithm_scratch":
                coding_tps.append(tps)
            out["tasks"][t["name"]] = {
                "decode_tps": round(tps, 1),
                "out_tok": pred_n,
                "pf_ms": round(pf_ms, 1),
                "wall_ms": round(wall_ms, 1),
                "acc_pct": round(acc, 1),
                "draft_n": dn,
                "draft_acc": da,
                "pass": ok,
            }

        out["pass_score"] = f"{passes}/{len(tasks)}"
        out["coding_edit_mean_tps"] = round(sum(coding_tps) / max(1, len(coding_tps)), 1)
        out["coding_edit_peak_tps"] = round(max(coding_tps) if coding_tps else 0.0, 1)
        out["novel_tps"] = out["tasks"]["novel_algorithm_scratch"]["decode_tps"]
        print(
            f"[{label:44s}] spec={str(out['speculative_active']):5s} | "
            f"EDIT PEAK={out['coding_edit_peak_tps']:6.1f} tok/s | EDIT MEAN={out['coding_edit_mean_tps']:6.1f} tok/s | "
            f"NOVEL={out['novel_tps']:5.1f} tok/s | {out['pass_score']} | VRAM={out['vram_mib']:.0f}MiB",
            flush=True,
        )
        for tn, tv in out["tasks"].items():
            print(f"    - {tn:28s}: {tv['decode_tps']:6.1f} tok/s ({tv['out_tok']:4d} tok, acc={tv['acc_pct']:4.1f}%, pf={tv['pf_ms']:5.0f}ms, pass={tv['pass']})", flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        kill_llama()
    return out


def main() -> None:
    kill_llama()
    tasks = build_tasks()
    report: Dict[str, Any] = {"pp_ceilings": {}, "profiles": []}

    print("=== PART 1: RTX 4090 PHYSICAL VERIFICATION CEILING (pp64..pp1024) ===", flush=True)
    for mk in ["IQ3_S", "Q2_K_XL", "IQ2_S"]:
        report["pp_ceilings"][f"{mk}_ub1024"] = bench_pp_ceiling(mk, ubatch=1024)

    print("\n=== PART 2: PHOTON v4 800+ TOK/S CODING & AGENTIC SPECULATIVE SWEEP ===", flush=True)
    # 1. IQ3_S Deep Ngram-Mod Sweep (m=128 -> 256 -> 384 -> 512) + DSpark-Q4_0(n=7)
    for m_len in [128, 256, 384, 512]:
        args = [
            "--spec-type", "ngram-mod,draft-dspark",
            "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0",
            "--spec-ngram-mod-n-match", "12", "--spec-ngram-mod-n-max", str(m_len),
        ]
        report["profiles"].append(bench_profile(f"IQ3_S m={m_len} (n_match=12) + DSpark7 [t=0]", "IQ3_S", args, tasks, ubatch=1024, temp=0.0))

    # 2. Test --spec-draft-backend-sampling + n_match=8 vs 16 at m=512
    for nm, bsam in [(8, True), (16, True), (12, True)]:
        args = [
            "--spec-type", "ngram-mod,draft-dspark",
            "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0",
            "--spec-draft-backend-sampling",
            "--spec-ngram-mod-n-match", str(nm), "--spec-ngram-mod-n-max", "512",
        ]
        report["profiles"].append(bench_profile(f"IQ3_S m=512 (nm={nm}) + DSpark7+GPU-Samp [t=0]", "IQ3_S", args, tasks, ubatch=1024, temp=0.0))

    # 3. 3-stage cascade: ngram-mod(512) -> ngram-cache -> draft-dspark(n=7)
    args_3s = [
        "--spec-type", "ngram-mod,ngram-cache,draft-dspark",
        "-md", DRAFT_Q4, "-ngld", "99",
        "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0",
        "--spec-draft-backend-sampling",
        "--spec-ngram-mod-n-match", "12", "--spec-ngram-mod-n-max", "512",
    ]
    report["profiles"].append(bench_profile("IQ3_S 3-Stage(mod512->cache->DSpark7) [t=0]", "IQ3_S", args_3s, tasks, ubatch=1024, temp=0.0))

    # 4. Quantization frontier at m=512: Q2_K_XL & IQ2_S!
    for mk in ["Q2_K_XL", "IQ2_S"]:
        args_q = [
            "--spec-type", "ngram-mod,draft-dspark",
            "-md", DRAFT_Q4, "-ngld", "99",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0",
            "--spec-draft-backend-sampling",
            "--spec-ngram-mod-n-match", "12", "--spec-ngram-mod-n-max", "512",
        ]
        report["profiles"].append(bench_profile(f"{mk} m=512 (nm=12) + DSpark7+GPU-Samp [t=0]", mk, args_q, tasks, ubatch=1024, temp=0.0))

    # 5. Live Agent Temperature Sweep on winning IQ3_S m=512 (temp=0.2, temp=0.6 min_p=0.05, temp=1.0 min_p=0.05, temp=1.0 raw)!
    args_prob = [
        "--spec-type", "ngram-mod,draft-dspark",
        "-md", DRAFT_Q4, "-ngld", "99",
        "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0",
        "--spec-draft-sampling", "probabilistic",
        "--spec-draft-backend-sampling",
        "--spec-ngram-mod-n-match", "12", "--spec-ngram-mod-n-max", "512",
    ]
    for t_val, mp_val, tag in [(0.2, 0.05, "t=0.2 mp=0.05"), (0.6, 0.05, "t=0.6 mp=0.05"), (1.0, 0.05, "t=1.0 mp=0.05"), (1.0, 0.0, "t=1.0 raw")]:
        report["profiles"].append(bench_profile(f"IQ3_S m=512 prob-DSpark7 [{tag}]", "IQ3_S", args_prob, tasks, ubatch=1024, temp=t_val, min_p=mp_val))

    out_path = os.path.join(BENCH_DIR, "phase6_v4_800tps_lab.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSAVED FULL V4 LAB REPORT TO {out_path}", flush=True)


if __name__ == "__main__":
    main()
