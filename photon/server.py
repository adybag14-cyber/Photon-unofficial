"""PHOTON v3 Apogee OpenAI-Compatible Live Streaming API + Interactive Web Chat Server.

Serves `Inkling-2-Mini-GSQ-RCO-IQ3_S` (99.2% retention) powered by:
  - 81.38 MiB INT4 Folded PHOTON L=2 GPU Sidecar
  - Native C++ `ngram-mod(match=16, m=128) -> DSpark-Q4_0(198 MiB)` Hybrid Speculative Cascade
    (default `n_max=4, p_min=0.75` tuned for `temp=1.0` creative thinking; `n_max=7, p_min=0.0` for greedy 504+ tok/s)
  - True Real-Time Chunked SSE Streaming (`Transfer-Encoding: chunked`) + instant client-disconnect GPU abort
  - Default `temperature = 1.0` & `Thinking effort level: 0.99` (`xhigh`) with PHOTON Rolling-Thought Continuation
    up to `1,048,576` (1M) continuous output tokens at fixed GPU KV VRAM!
  - Native `Inkling-2-Mini` bit-exact token-ID parser separating `<|content_thinking|>` -> `reasoning_content`,
    `<|content_text|>` -> `content`, and `<|content_invoke_tool_json|>` -> OpenAI `tool_calls`
  - 3-Zone `PHOTON-AGENT` Memory (Pinned Prefix `tool_declare`/system/goal + GPU Long-Term Archive + Pinned Recent
    Assistant/Tool Working Tail with `tool_call_id` resolution) — full Hermes / Cline / Cursor compatibility!
  - Automatic GPU Hierarchy Session Caching (0.0 ms re-compress on multi-turn follow-ups!)
  - Language-Agnostic AST / Code-Block Boundary Span Snapping (`snap_code_blocks=True`)
  - 1-Hop, 2-Hop Agentic Multi-Hop, and Stratified L2 Map-Reduce modes
  - Auto-switch to Ultra-Compact FP16+INT32 streaming (> 2M tokens up to 100M+ tokens!)

Endpoints on http://127.0.0.1:<port>:
  - GET  /                       -> Built-in interactive PHOTON v3 Apogee Live-Streaming Web Chat & Telemetry UI
  - GET  /health                 -> Server & GPU VRAM / rolling-ceiling status JSON
  - GET  /v1/models              -> OpenAI-compatible model list (reports 1,048,576 context)
  - GET  /props, /v1/props       -> llama.cpp-compatible server properties
  - POST /v1/chat/completions    -> OpenAI-compatible chat completions (stream=true live SSE & stream=false JSON)
  - POST /v1/completions         -> OpenAI-compatible raw completions
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import http.client
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from photon.speculative import PhotonHierarchyCache, PhotonSpeculativeEngine, SpecPhotonMetrics
from photon.v5_engine import PhotonV5ServerEngine

DEFAULT_BASE_MODEL = os.environ.get(
    "PHOTON_BASE_MODEL",
    os.path.join(ROOT_DIR, "weights", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"),
)
DEFAULT_SIDECAR = os.environ.get(
    "PHOTON_SIDECAR",
    os.path.join(ROOT_DIR, "weights", "inkling2_mini.photon.gguf"),
)
DEFAULT_DRAFT = os.environ.get(
    "PHOTON_DRAFT_MODEL",
    os.path.join(ROOT_DIR, "weights", "drafts", "dspark-Inkling-2-Mini-Q4_0.gguf"),
)
DEFAULT_LLAMA_BIN_DIR = os.environ.get("PHOTON_LLAMA_BIN_DIR")
MODEL_ID = "photon-v5-zeromat-inkling-2-mini-iq3s"

EFFORT_MAP = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
    "unlimited": 0.99,
}


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PHOTON v5 Hyper-ZeroMat — Inkling-2-Mini (26B)</title>
<style>
  :root {
    --bg: #0b0f17; --panel: #131a26; --panel2: #1a2333; --border: #263248;
    --text: #e5edf8; --muted: #8ea0ba; --accent: #10b981; --accent2: #3b82f6; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         background: var(--bg); color: var(--text); display: flex; flex-direction: column; height: 100vh; }
  header { padding: 12px 20px; background: var(--panel); border-bottom: 1px solid var(--border);
           display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: 10px; }
  .badge { background: rgba(16,185,129,0.16); color: #34d399; border: 1px solid rgba(16,185,129,0.38);
           padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; letter-spacing: 0.3px; }
  .title { font-weight: 700; font-size: 15px; }
  .sub { font-size: 12px; color: var(--muted); }
  .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; font-size: 12px; }
  .controls label { display: flex; align-items: center; gap: 5px; color: var(--muted); }
  .controls select, .controls input[type="number"] {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 7px; font-size: 12px;
  }
  .btn { background: var(--panel2); color: var(--text); border: 1px solid var(--border);
         border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 12px; font-weight: 600; }
  .btn:hover { border-color: var(--accent2); }
  .btn-primary { background: var(--accent); color: #052e1e; border-color: var(--accent); }
  .btn-primary:hover { filter: brightness(1.08); }
  .btn-primary:disabled { opacity: 0.5; cursor: wait; }
  .main { flex: 1; display: flex; min-height: 0; }
  .sidebar { width: 320px; background: var(--panel); border-right: 1px solid var(--border);
             padding: 14px; display: flex; flex-direction: column; gap: 10px; }
  .sidebar h3 { margin: 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
  .sidebar textarea { flex: 1; width: 100%; background: var(--bg); color: var(--text);
                      border: 1px solid var(--border); border-radius: 8px; padding: 10px;
                      font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11.5px; resize: none; }
  .ctx-meta { font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  .chat-col { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  #messages { flex: 1; overflow-y: auto; padding: 18px 22px; display: flex; flex-direction: column; gap: 14px; }
  .msg { max-width: 920px; padding: 12px 15px; border-radius: 12px; line-height: 1.55; white-space: pre-wrap;
         word-break: break-word; font-size: 14px; }
  .msg.user { align-self: flex-end; background: #1d3254; border: 1px solid #2c4a7c; }
  .msg.assistant { align-self: flex-start; background: var(--panel); border: 1px solid var(--border); width: 100%; }
  details.thought { margin-bottom: 10px; background: #0f1522; border: 1px solid #243047; border-radius: 8px; padding: 8px 10px; }
  details.thought summary { cursor: pointer; font-size: 12px; font-weight: 600; color: #c4b5fd; }
  details.thought pre { margin: 8px 0 0 0; white-space: pre-wrap; word-break: break-word; font-size: 12.5px; color: #a5b4cf; font-family: inherit; }
  .metrics { margin-top: 9px; padding-top: 7px; border-top: 1px dashed var(--border);
             display: flex; flex-wrap: wrap; gap: 8px; font-size: 11px; color: var(--muted);
             font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
  .pill { background: var(--panel2); padding: 2px 7px; border-radius: 5px; border: 1px solid var(--border); }
  .pill.fast { color: #34d399; border-color: rgba(16,185,129,0.35); }
  .pill.blue { color: #60a5fa; border-color: rgba(59,130,246,0.35); }
  .pill.purple { color: #c4b5fd; border-color: rgba(167,139,250,0.35); }
  .composer { padding: 12px 18px; background: var(--panel); border-top: 1px solid var(--border);
              display: flex; gap: 10px; align-items: flex-end; }
  .composer textarea { flex: 1; min-height: 46px; max-height: 160px; background: var(--bg); color: var(--text);
                       border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
                       font-family: inherit; font-size: 14px; resize: vertical; }
  @media (max-width: 860px) { .sidebar { display: none; } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="badge">PHOTON v5 ZERO-MAT</span>
    <div>
      <div class="title">Inkling-2-Mini 26B (IQ3_S 99.2% Ret.) + Zero-Mat Triton-FP8 (M&le;2047) &rarr; DSpark-7 (2,100&ndash;2,850+ tok/s!)</div>
      <div class="sub" id="statusLine">Connecting to RTX 4090 engine...</div>
    </div>
  </div>
  <div class="controls">
    <label>Mode
      <select id="mode">
        <option value="auto" selected>Auto / 1-Hop + AST</option>
        <option value="multihop">2-Hop Multi-Hop</option>
        <option value="mapreduce">Stratified Map-Reduce</option>
      </select>
    </label>
    <label><input type="checkbox" id="astSnap" checked /> AST Snap</label>
    <label>Thinking
      <select id="effort">
        <option value="0.99" selected>0.99 (Unlimited / Max)</option>
        <option value="0.9">0.9 (High)</option>
        <option value="0.7">0.7 (Medium)</option>
        <option value="0.2">0.2 (Low)</option>
        <option value="0">0 (Off / Fast)</option>
      </select>
    </label>
    <label>Max Tok (0=Unlim) <input type="number" id="maxTok" value="0" min="0" max="28672" style="width:74px" /></label>
    <label>Temp <input type="number" id="temp" value="1.0" min="0" max="2.0" step="0.1" style="width:54px" /></label>
    <button class="btn" onclick="clearChat()">Clear</button>
  </div>
</header>

<div class="main">
  <aside class="sidebar">
    <h3>Long Context / Codebase Buffer</h3>
    <div class="sub">Paste or drop any huge document/codebase here. PHOTON compresses it once onto GPU and reuses the cache (0 ms ingest!) across follow-up questions.</div>
    <input type="file" id="fileInput" style="font-size:11px; color:var(--muted)" />
    <textarea id="docBox" placeholder="Optional: paste 10K - 10M+ characters of docs, logs, or code here..."></textarea>
    <div class="ctx-meta">
      <span id="docChars">0 chars (~0 tok)</span>
      <button class="btn" onclick="document.getElementById('docBox').value=''; updateDocMeta();">Clear Doc</button>
    </div>
  </aside>

  <section class="chat-col">
    <div id="messages">
      <div class="msg assistant">Ready on RTX 4090! Live token-by-token streaming enabled. Default Temp = 1.0, Thinking = 0.99 (PHOTON Rolling-Thought Continuation up to 1M output tokens!). Ask anything directly or attach a long document on the left.</div>
    </div>
    <div class="composer">
      <textarea id="prompt" placeholder="Ask Inkling-2-Mini (Enter to send, Shift+Enter for newline)..."></textarea>
      <button class="btn btn-primary" id="sendBtn" onclick="send()">Send</button>
    </div>
  </section>
</div>

<script>
const history = [];
const docBox = document.getElementById('docBox');
const promptEl = document.getElementById('prompt');
const msgsEl = document.getElementById('messages');
const sendBtn = document.getElementById('sendBtn');

function updateDocMeta() {
  const n = docBox.value.length;
  document.getElementById('docChars').textContent = n.toLocaleString() + ' chars (~' + Math.round(n/3.6).toLocaleString() + ' tok)';
}
docBox.addEventListener('input', updateDocMeta);
document.getElementById('fileInput').addEventListener('change', async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  docBox.value = await f.text();
  updateDocMeta();
});

promptEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});

function clearChat() {
  history.length = 0;
  msgsEl.innerHTML = '';
}

function appendMsg(role, text, m, reasoning) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  if (reasoning && reasoning.trim().length > 0) {
    const det = document.createElement('details');
    det.className = 'thought';
    const sum = document.createElement('summary');
    sum.textContent = 'Thinking (' + reasoning.length.toLocaleString() + ' chars)';
    const pre = document.createElement('pre');
    pre.textContent = reasoning;
    det.appendChild(sum);
    det.appendChild(pre);
    div.appendChild(det);
  }
  const body = document.createElement('div');
  body.textContent = text;
  div.appendChild(body);
  if (m) {
    const bar = document.createElement('div');
    bar.className = 'metrics';
    const path = m.used_direct_path ? 'Direct' : (m.cache_hit ? 'PHOTON Cached' : 'PHOTON Cold');
    const items = [
      ['fast', (m.decode_tok_s || 0).toFixed(1) + ' tok/s decode'],
      ['blue', 'TTFT ' + (m.total_prefill_ms || 0).toFixed(0) + ' ms (' + ((m.effective_prefill_tok_s||0)/1000).toFixed(1) + 'K eff/s)'],
      ['purple', (m.raw_input_tokens||0).toLocaleString() + ' -> ' + (m.reconstructed_tokens||0).toLocaleString() + ' tok (' + path + ')'],
      ['', 'Out ' + (m.output_tokens||0) + ' tok | Acc ' + ((m.acceptance_rate||0)*100).toFixed(1) + '% | E2E ' + ((m.total_ms||0)/1000).toFixed(2) + 's']
    ];
    for (const [cls, label] of items) {
      const sp = document.createElement('span');
      sp.className = 'pill ' + cls;
      sp.textContent = label;
      bar.appendChild(sp);
    }
    div.appendChild(bar);
  }
  msgsEl.appendChild(div);
  msgsEl.scrollTop = msgsEl.scrollHeight;
  return div;
}

async function send() {
  const q = promptEl.value.trim();
  if (!q || sendBtn.disabled) return;
  promptEl.value = '';
  sendBtn.disabled = true;
  appendMsg('user', q);

  const doc = docBox.value;
  const userContent = doc.trim().length > 0 ? (doc + '\n\n' + q) : q;
  const messages = [];
  if (doc.trim().length === 0) {
    for (const h of history) messages.push(h);
  }
  messages.push({ role: 'user', content: userContent });

  const maxTokVal = parseInt(document.getElementById('maxTok').value, 10);
  const div = document.createElement('div');
  div.className = 'msg assistant';
  const det = document.createElement('details');
  det.className = 'thought';
  det.style.display = 'none';
  const sum = document.createElement('summary');
  sum.textContent = 'Thinking (streaming...)';
  const pre = document.createElement('pre');
  det.appendChild(sum);
  det.appendChild(pre);
  const bodyEl = document.createElement('div');
  bodyEl.textContent = 'Prefilling on RTX 4090...';
  div.appendChild(det);
  div.appendChild(bodyEl);
  msgsEl.appendChild(div);
  msgsEl.scrollTop = msgsEl.scrollHeight;

  let reasoning = '';
  let reply = '';
  let finalMetrics = null;
  let startedBody = false;

  try {
    const payload = {
      model: 'photon-v5-zeromat-inkling-2-mini-iq3s',
      messages,
      stream: true,
      temperature: parseFloat(document.getElementById('temp').value),
      photon_mode: document.getElementById('mode').value,
      snap_code_blocks: document.getElementById('astSnap').checked,
      thinking_effort: parseFloat(document.getElementById('effort').value),
    };
    if (maxTokVal > 0) payload.max_tokens = maxTokVal;
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!res.ok) {
      bodyEl.textContent = 'Error: ' + await res.text();
    } else {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith('data:')) continue;
          const d = line.slice(5).trim();
          if (!d || d === '[DONE]') continue;
          try {
            const ev = JSON.parse(d);
            if (ev.photon_metrics) finalMetrics = ev.photon_metrics;
            const delta = ev.choices && ev.choices[0] && ev.choices[0].delta;
            if (!delta) continue;
            if (delta.reasoning_content) {
              reasoning += delta.reasoning_content;
              det.style.display = 'block';
              sum.textContent = 'Thinking (' + reasoning.length.toLocaleString() + ' chars)';
              pre.textContent = reasoning;
              if (!startedBody) bodyEl.textContent = 'Thinking...';
            }
            if (delta.content) {
              if (!startedBody) { startedBody = true; bodyEl.textContent = ''; }
              reply += delta.content;
              bodyEl.textContent = reply;
            }
            msgsEl.scrollTop = msgsEl.scrollHeight;
          } catch (_) {}
        }
      }
      if (!startedBody && !reply) bodyEl.textContent = '';
      if (finalMetrics) {
        const bar = document.createElement('div');
        bar.className = 'metrics';
        const m = finalMetrics;
        const path = m.used_direct_path ? 'Direct' : (m.cache_hit ? 'PHOTON Cached' : 'PHOTON Cold');
        const hopsTag = (m.roll_hops && m.roll_hops > 1) ? (' | Roll ' + m.roll_hops + 'x') : '';
        const items = [
          ['fast', (m.decode_tok_s || 0).toFixed(1) + ' tok/s decode'],
          ['blue', 'TTFT ' + (m.total_prefill_ms || 0).toFixed(0) + ' ms (' + ((m.effective_prefill_tok_s||0)/1000).toFixed(1) + 'K eff/s)'],
          ['purple', (m.raw_input_tokens||0).toLocaleString() + ' -> ' + (m.reconstructed_tokens||0).toLocaleString() + ' tok (' + path + hopsTag + ')'],
          ['', 'Out ' + (m.output_tokens||0) + ' tok | Acc ' + ((m.acceptance_rate||0)*100).toFixed(1) + '% | E2E ' + ((m.total_ms||0)/1000).toFixed(2) + 's']
        ];
        for (const [cls, label] of items) {
          const sp = document.createElement('span');
          sp.className = 'pill ' + cls;
          sp.textContent = label;
          bar.appendChild(sp);
        }
        div.appendChild(bar);
      }
      if (doc.trim().length === 0) {
        history.push({ role: 'user', content: q });
        history.push({ role: 'assistant', content: reply });
      }
    }
  } catch (err) {
    bodyEl.textContent = 'Network error: ' + err;
  } finally {
    sendBtn.disabled = false;
    promptEl.focus();
  }
}

fetch('/health').then(r => r.json()).then(d => {
  document.getElementById('statusLine').textContent =
    'ONLINE | Base: ' + d.base_model + ' | Sidecar: ' + d.sidecar_vram_mib + ' MiB (INT4) | Fixed KV: ' + d.cuda_kv_mib + ' MiB | n_ctx=' + d.n_ctx + ' | Rolling Out: ' + (d.rolling_output_ceiling || 1048576).toLocaleString() + ' tok';
}).catch(() => {
  document.getElementById('statusLine').textContent = 'Health check failed';
});
</script>
</body>
</html>
"""


def parse_inkling_response(raw: str, started_with_thinking: bool) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Parse native Inkling-2-Mini special-token output into (content, reasoning_content, tool_calls)."""
    text = raw
    if started_with_thinking and not text.lstrip().startswith("<|content_thinking|>"):
        text = "<|content_thinking|>" + text

    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    # Strip trailing sampling stop marker if present
    text = text.replace("<|content_model_end_sampling|>", "")

    # Extract <|content_thinking|>...<|end_message|>
    for m in re.finditer(r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|$)", text, re.S):
        chunk = m.group(1).strip()
        if chunk:
            reasoning_parts.append(chunk)

    # Extract <|content_text|>...<|end_message|>
    for m in re.finditer(r"<\|content_text\|>(.*?)(?:<\|end_message\|>|$)", text, re.S):
        chunk = m.group(1)
        if chunk:
            content_parts.append(chunk)

    # Extract <|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>
    for m in re.finditer(r"<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|$)", text, re.S):
        jtxt = m.group(1).strip()
        try:
            obj = json.loads(jtxt)
            fname = str(obj.get("name", ""))
            fargs = obj.get("args", obj.get("arguments", {}))
            if fname:
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {
                        "name": fname,
                        "arguments": json.dumps(fargs) if not isinstance(fargs, str) else fargs,
                    },
                })
        except Exception:
            pass

    reasoning = "\n\n".join(reasoning_parts).strip()
    content = "".join(content_parts).strip()

    # Fallback if model emitted plain text without tags (e.g., effort=0 started at <|content_text|>)
    if not content and not reasoning and not tool_calls:
        cleaned = re.sub(r"<\|[^|]+\|>", "", raw).strip()
        content = cleaned

    return content, reasoning, tool_calls


class _ClientDisconnected(Exception):
    """Raised when a streaming HTTP client closes the connection mid-generation."""
    pass


class PhotonApogeeServerState:
    def __init__(
        self,
        eng: PhotonSpeculativeEngine,
        base_model_name: str,
        default_temperature: float = 1.0,
        default_thinking_effort: float = 0.99,
        max_output_ceiling: int = 1_048_576,
        dual_phase_coding: bool = True,
        coding_temp: float = 0.0,
        json_tool_mirror: bool = True,
    ) -> None:
        self.eng = eng
        self.base_model_name = base_model_name
        self.default_temperature = default_temperature
        self.default_thinking_effort = default_thinking_effort
        self.max_output_ceiling = int(max_output_ceiling)
        self.dual_phase_coding = bool(dual_phase_coding)
        self.coding_temp = max(0.0, float(coding_temp))
        self.json_tool_mirror = bool(json_tool_mirror)
        self.lock = threading.Lock()
        self._cached_body_hash: Optional[str] = None
        self._cached_hierarchy: Optional[PhotonHierarchyCache] = None
        self._cached_is_ultra: bool = False
        # Epoch-based append-only PHOTON-AGENT KV cache preservation state
        self._epoch_id: int = 0
        self._epoch_base_tokens: Optional[List[int]] = None
        self._epoch_msg_count: int = 0
        self._epoch_session_fp: Optional[str] = None
        self._epoch_eff_str: str = ""
        self._epoch_arch_len: int = 0
        self.speculative_active: bool = False
        self.requests_served: int = 0
        self.last_dual_phase: Dict[str, Any] = {}

        def _tok1(s: str) -> int:
            ids = eng.tokenize(s, add_special=False, parse_special=True)
            return int(ids[0]) if ids else -1

        self.id_model = _tok1("<|message_model|>")
        self.id_think = _tok1("<|content_thinking|>")
        self.id_text = _tok1("<|content_text|>")
        self.id_tool_json = _tok1("<|content_invoke_tool_json|>")
        self.id_end_msg = _tok1("<|end_message|>")
        self.id_end_samp = _tok1("<|content_model_end_sampling|>")

    def parse_inkling_tokens(
        self, out_tokens: List[int], raw_fallback: str, started_with_thinking: bool
    ) -> Tuple[str, str, List[Dict[str, Any]]]:
        """Bit-exact token-ID parser separating <|content_thinking|>, <|content_text|>, and <|content_invoke_tool_json|>."""
        if not out_tokens:
            return parse_inkling_response(raw_fallback, started_with_thinking=started_with_thinking)

        mode = "thinking" if started_with_thinking else "text"
        cur: List[int] = []
        hdr_toks: List[int] = []
        r_segs: List[List[int]] = []
        c_segs: List[List[int]] = []
        t_segs: List[Tuple[str, List[int]]] = []
        cur_tool_hdr = ""

        def _flush() -> None:
            nonlocal cur, cur_tool_hdr
            if not cur:
                return
            if mode == "thinking":
                r_segs.append(cur)
            elif mode == "text":
                c_segs.append(cur)
            elif mode == "tool":
                t_segs.append((cur_tool_hdr, cur))
            cur = []

        for tid in out_tokens:
            if tid == self.id_model:
                _flush()
                mode = "header"
                hdr_toks = []
            elif tid == self.id_think:
                _flush()
                mode = "thinking"
                hdr_toks = []
            elif tid == self.id_text:
                _flush()
                mode = "text"
                hdr_toks = []
            elif tid == self.id_tool_json:
                _flush()
                cur_tool_hdr = self.eng.detokenize(hdr_toks).strip() if hdr_toks else ""
                hdr_toks = []
                mode = "tool"
            elif tid in (self.id_end_msg, self.id_end_samp):
                _flush()
                mode = "idle"
                hdr_toks = []
            elif mode == "header":
                hdr_toks.append(int(tid))
            elif mode != "idle":
                cur.append(int(tid))
        _flush()

        reasoning = "\n\n".join(self.eng.detokenize(s).strip() for s in r_segs if s).strip()
        content = "".join(self.eng.detokenize(s) for s in c_segs if s).strip()
        tool_calls: List[Dict[str, Any]] = []
        for hdr_name, seg in t_segs:
            jtxt = self.eng.detokenize(seg).strip()
            try:
                obj = json.loads(jtxt)
                fname = str(obj.get("name") or hdr_name or "").strip()
                fargs = obj.get("args", obj.get("arguments", {}))
                if fname:
                    tool_calls.append({
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "function",
                        "function": {
                            "name": fname,
                            "arguments": json.dumps(fargs) if not isinstance(fargs, str) else fargs,
                        },
                    })
            except Exception:
                pass
        if not content and not reasoning and not tool_calls:
            content = raw_fallback.strip()
        return content, reasoning, tool_calls

    @staticmethod
    def _extract_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict):
                    parts.append(str(p.get("text", "")))
            return "\n".join(parts)
        return str(content)

    @staticmethod
    def _build_tool_id_map(messages: List[Dict]) -> Dict[str, str]:
        id_map: Dict[str, str] = {}
        for m in messages:
            if str(m.get("role", "")).lower() in ("assistant", "model"):
                for tc in m.get("tool_calls") or []:
                    if isinstance(tc, dict):
                        tid = tc.get("id")
                        fn = tc.get("function") or {}
                        fname = fn.get("name") if isinstance(fn, dict) else None
                        if tid and fname:
                            id_map[str(tid)] = str(fname)
        return id_map

    @staticmethod
    def _format_tool_declare(tools: Optional[List[Dict]]) -> str:
        if not tools:
            return ""
        specs = []
        for t in tools:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            specs.append({
                "description": fn.get("description") or "",
                "name": fn["name"],
                "parameters": fn.get("parameters") or {},
                "type": t.get("type") or "function",
            })
        if not specs:
            return ""
        return (
            "<|message_system|>tool_declare<|content_xml|>"
            + json.dumps(specs, sort_keys=True, separators=(",", ":"))
            + "<|end_message|>"
        )

    @staticmethod
    def _has_file_write_tool(tools: Optional[List[Dict]]) -> bool:
        if not tools:
            return False
        write_hints = ("write", "edit", "patch", "replace", "save", "create_file", "apply_diff", "update_file")
        for t in tools:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            if isinstance(fn, dict):
                name = str(fn.get("name") or "").lower()
                if any(h in name for h in write_hints):
                    return True
        return False

    @staticmethod
    def _maybe_json_mirror_tool_content(content: str, enable_mirror: bool) -> str:
        """PHOTON v4 JSON-Normalized Tool Mirror:
        When file-writing tools are declared, deterministically JSON-escape raw multi-line tool file dumps
        so `ngram-simple(16, 512)` matches JSON-escaped `\\n`/`\\"` tokens inside `write_file`/`edit_file` calls
        at 720-900+ tok/s on Turn 1 while remaining 100% lossless and KV-cache prefix invariant!
        """
        if not enable_mirror or len(content) < 400 or content.count("\n") < 8:
            return content
        stripped = content.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            return content
        return json.dumps({"tool_output_format": "json_escaped", "content": content}, separators=(",", ":"))

    @staticmethod
    def _generation_opener(started_with_thinking: bool, tools: Optional[List[Dict]]) -> Tuple[str, str]:
        """Return (native_opener_str, initial_parser_mode) cleanly for every effort/tools combination."""
        if started_with_thinking:
            return "<|message_model|><|content_thinking|>", "thinking"
        if tools:
            return "<|message_model|>", "header"
        return "<|message_model|><|content_text|>", "text"

    @classmethod
    def _format_single_message(
        cls,
        msg: Dict,
        tc_id_map: Dict[str, str],
        include_reasoning: bool = False,
        json_mirror: bool = False,
    ) -> str:
        role = str(msg.get("role", "user")).lower()
        content = cls._extract_text(msg.get("content"))

        if role == "system":
            return f"<|message_system|><|content_text|>{content}<|end_message|>" if content else ""

        if role in ("assistant", "model"):
            aname = str(msg.get("name") or "")
            rtok = f"<|message_model|>{aname}"
            parts: List[str] = []
            rc = msg.get("reasoning_content") if include_reasoning else None
            if rc:
                parts.append(f"{rtok}<|content_thinking|>{rc}<|end_message|>")
            tool_calls = msg.get("tool_calls") or []
            if content or not (tool_calls or rc):
                parts.append(f"{rtok}<|content_text|>{content}<|end_message|>")
            for tc in tool_calls:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                fname = str(fn.get("name", ""))
                fargs = fn.get("arguments", {})
                if isinstance(fargs, str):
                    try:
                        fargs = json.loads(fargs)
                    except Exception:
                        fargs = {}
                if not isinstance(fargs, dict):
                    fargs = {}
                if fname:
                    # Match official GGUF template exact key ordering (name, args with sorted keys)
                    sorted_args = {k: fargs[k] for k in sorted(fargs.keys())}
                    payload_tc = (
                        '{"name":'
                        + json.dumps(fname, separators=(",", ":"))
                        + ',"args":'
                        + json.dumps(sorted_args, separators=(",", ":"))
                        + "}"
                    )
                    parts.append(f"<|message_model|>{fname}<|content_invoke_tool_json|>{payload_tc}<|end_message|>")
            parts.append("<|content_model_end_sampling|>")
            return "".join(parts)

        if role == "tool":
            tname = str(msg.get("name") or "")
            if not tname and msg.get("tool_call_id"):
                tname = tc_id_map.get(str(msg.get("tool_call_id")), "")
            tcontent = cls._maybe_json_mirror_tool_content(content, json_mirror)
            return f"<|message_tool|>{tname}<|content_text|>{tcontent}<|end_message|>"

        return f"<|message_user|><|content_text|>{content}<|end_message|>"

    @classmethod
    def _format_plain_archive_message(cls, msg: Dict, tc_id_map: Dict[str, str]) -> str:
        """Render an older message into clean control-token-free transcript text for PHOTON GPU archive."""
        role = str(msg.get("role", "user")).lower()
        content = cls._extract_text(msg.get("content"))
        # Strip any literal Inkling special tokens so span-slicing never breaks chat framing
        content = re.sub(r"<\|[^|]+\|>", "", content).strip()

        if role == "system":
            return f"[SYSTEM]\n{content}\n" if content else ""
        if role in ("assistant", "model"):
            lines = ["[ASSISTANT]"]
            if content:
                lines.append(content)
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                fname = str(fn.get("name", ""))
                fargs = fn.get("arguments", "")
                if fname:
                    lines.append(f"Called tool `{fname}` with args: {fargs}")
            return "\n".join(lines) + "\n"
        if role == "tool":
            tname = str(msg.get("name") or "") or tc_id_map.get(str(msg.get("tool_call_id") or ""), "tool")
            return f"[TOOL RESULT: {tname}]\n{content}\n"
        return f"[USER]\n{content}\n"

    def format_chat_prompt(
        self,
        messages: List[Dict],
        thinking_effort: float = 0.99,
        tools: Optional[List[Dict]] = None,
    ) -> Tuple[str, bool]:
        """Format OpenAI messages + tools into Inkling-2-Mini's EXACT native GGUF chat template."""
        eff = max(0.0, min(0.99, float(thinking_effort)))
        eff_str = "0" if eff == 0.0 else f"{eff:g}"
        tc_id_map = self._build_tool_id_map(messages)
        json_mirror = self.json_tool_mirror and self._has_file_write_tool(tools)
        parts: List[str] = []

        td = self._format_tool_declare(tools)
        if td:
            parts.append(td)

        effort_emitted = False
        for msg in messages:
            role = str(msg.get("role", "user")).lower()
            if not effort_emitted and role != "system":
                parts.append(f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>")
                effort_emitted = True
            rendered = self._format_single_message(msg, tc_id_map, json_mirror=json_mirror)
            if rendered:
                parts.append(rendered)

        if not effort_emitted:
            parts.append(f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>")

        started_thinking = eff > 0.0
        opener_str, _ = self._generation_opener(started_thinking, tools)
        parts.append(opener_str)
        return "".join(parts), started_thinking

    @classmethod
    def _compute_agent_fp(
        cls,
        tools: Optional[List[Dict]],
        sys_msgs: List[Dict],
        prefix_non_sys: List[Dict],
        json_mirror: bool = False,
    ) -> str:
        """Stable SHA-256 fingerprint of (tools, system, prefix non-sys messages) for Epoch append verification."""
        h = hashlib.sha256()
        h.update(cls._format_tool_declare(tools).encode("utf-8"))
        for m in sys_msgs:
            h.update(b"\x01S:")
            h.update(cls._extract_text(m.get("content")).encode("utf-8"))
        tc_map = cls._build_tool_id_map(prefix_non_sys)
        for m in prefix_non_sys:
            h.update(b"\x01M:")
            h.update(
                cls._format_single_message(m, tc_map, include_reasoning=False, json_mirror=json_mirror).encode("utf-8")
            )
        return h.hexdigest()

    def _render_capped_message(
        self,
        msg: Dict,
        tc_id_map: Dict[str, str],
        single_msg_cap: int = 1536,
        json_mirror: bool = False,
    ) -> Tuple[str, int, bool]:
        """Render one message without old reasoning; cap huge single tool dumps cleanly."""
        rendered = self._format_single_message(msg, tc_id_map, include_reasoning=False, json_mirror=json_mirror)
        rtoks = self.eng.tokenize(rendered, add_special=False, parse_special=True)
        if len(rtoks) <= single_msg_cap:
            return rendered, len(rtoks), False
        raw_txt = self._extract_text(msg.get("content"))
        content_toks = self.eng.tokenize(raw_txt, add_special=False, parse_special=False)
        keep_head = min(512, single_msg_cap // 3)
        keep_tail = max(256, single_msg_cap - keep_head - 128)
        if len(content_toks) > (keep_head + keep_tail + 64):
            clipped_txt = (
                self.eng.detokenize(content_toks[:keep_head])
                + "\n... [middle of large output indexed in PHOTON memory] ...\n"
                + self.eng.detokenize(content_toks[-keep_tail:])
            )
            clipped_msg = dict(msg)
            clipped_msg["content"] = clipped_txt
            clipped_rendered = self._format_single_message(
                clipped_msg, tc_id_map, include_reasoning=False, json_mirror=json_mirror
            )
            ctoks = self.eng.tokenize(clipped_rendered, add_special=False, parse_special=True)
            return clipped_rendered, len(ctoks), True
        return rendered, len(rtoks), False

    def _partition_agentic_chat(
        self,
        messages: List[Dict],
        tools: Optional[List[Dict]],
        thinking_effort: float,
        started_with_thinking: bool,
        budget: int,
    ) -> Tuple[List[int], List[int], List[int], List[int]]:
        """Message-aware 3-zone split for agentic sessions (Hermes/Cline/Cursor):
          Zone 1 (Pinned Prefix): tool_declare + system rules + effort + initial user goal (VERBATIM)
          Zone 2 (PHOTON Archive): older middle turns / giant file reads / overflow logs (GPU sidecar)
          Zone 3 (Pinned Active Tail): most recent assistant/tool/user working turns (VERBATIM)
        """
        eff = max(0.0, min(0.99, float(thinking_effort)))
        eff_str = "0" if eff == 0.0 else f"{eff:g}"
        tc_id_map = self._build_tool_id_map(messages)
        json_mirror = self.json_tool_mirror and self._has_file_write_tool(tools)

        prefix_cap = max(2048, int(budget * 0.62))
        tail_cap = max(2048, int(budget * 0.38))
        single_msg_cap = max(768, min(1536, tail_cap // 3))
        archive_chunks: List[str] = []

        # --- Zone 1: Pinned Prefix (tool_declare + system + effort) ---
        td_str = self._format_tool_declare(tools)
        effort_str = f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"
        sys_msgs = [m for m in messages if str(m.get("role", "")).lower() == "system"]
        non_sys = [m for m in messages if str(m.get("role", "")).lower() != "system"]

        sys_text = "\n\n".join(
            self._extract_text(m.get("content")).strip()
            for m in sys_msgs
            if self._extract_text(m.get("content")).strip()
        )
        base_prefix_toks = self.eng.tokenize(td_str + effort_str, add_special=True, parse_special=True)
        sys_toks = self.eng.tokenize(sys_text, add_special=False, parse_special=False) if sys_text else []
        avail_sys = max(512, prefix_cap - len(base_prefix_toks) - 256)
        if len(sys_toks) <= avail_sys:
            pinned_sys_str = f"<|message_system|><|content_text|>{sys_text}<|end_message|>" if sys_text else ""
        else:
            head_sys = self.eng.detokenize(sys_toks[:avail_sys])
            overflow_sys = self.eng.detokenize(sys_toks[avail_sys:])
            pinned_sys_str = f"<|message_system|><|content_text|>{head_sys}<|end_message|>"
            clean_overflow = re.sub(r"<\|[^|]+\|>", "", overflow_sys)
            archive_chunks.append(f"[SYSTEM RULES CONTINUATION]\n{clean_overflow}\n")

        def _render_tail_msg(msg: Dict, cap_override: Optional[int] = None) -> Tuple[str, int, bool]:
            """Render a message for the active working tail; cap giant single tool dumps so
            one huge `ls`/`cat` output can NEVER evict prior user answers or assistant decisions!"""
            return self._render_capped_message(
                msg, tc_id_map, single_msg_cap=(cap_override or single_msg_cap), json_mirror=json_mirror
            )

        # --- Zone 3: Pinned Active Working Tail (walk backwards, capping giant single tool dumps!) ---
        gen_open, _ = self._generation_opener(started_with_thinking, tools)
        tail_selected_rev: List[Tuple[int, str]] = []
        tail_tok_used = 0
        tail_start_idx = len(non_sys)
        archived_tail_indices = set()

        for idx in range(len(non_sys) - 1, -1, -1):
            msg = non_sys[idx]
            # Keep the active newest read_file/tool output unclipped up to 4,096 tok so file edits never clip!
            is_newest_tool = (idx == len(non_sys) - 1) and str(msg.get("role", "")).lower() == "tool"
            rendered, rlen, was_clipped = _render_tail_msg(msg, cap_override=(4096 if is_newest_tool else None))
            if tail_tok_used + rlen <= tail_cap or not tail_selected_rev:
                tail_selected_rev.append((idx, rendered))
                tail_tok_used += rlen
                tail_start_idx = idx
                if was_clipped:
                    archive_chunks.append(self._format_plain_archive_message(msg, tc_id_map))
                    archived_tail_indices.add(idx)
            else:
                break

        # Zero-orphan invariant: NEVER start the working tail on an orphaned role="tool" message
        # without its preceding assistant(tool_calls) message!
        while tail_start_idx > 0 and str(non_sys[tail_start_idx].get("role", "")).lower() == "tool":
            prev_idx = tail_start_idx - 1
            prev_msg = non_sys[prev_idx]
            prev_rendered, prev_len, prev_clipped = _render_tail_msg(prev_msg)
            tail_selected_rev.append((prev_idx, prev_rendered))
            tail_tok_used += prev_len
            tail_start_idx = prev_idx
            if prev_clipped:
                archive_chunks.append(self._format_plain_archive_message(prev_msg, tc_id_map))
                archived_tail_indices.add(prev_idx)
            if str(prev_msg.get("role", "")).lower() in ("assistant", "model"):
                break

        tail_selected = list(reversed(tail_selected_rev))
        tail_indices = {i for i, _ in tail_selected}

        # Pin ALL earlier user messages (and compact clarifying Q&A decisions) up to 1,024 tokens
        # so the agent NEVER forgets user goals or answers even after massive tool outputs!
        pinned_user_parts: List[str] = []
        pinned_user_toks = 0
        pinned_user_indices = set()
        for idx in range(0, tail_start_idx):
            m = non_sys[idx]
            if str(m.get("role", "")).lower() == "user":
                utxt = self._extract_text(m.get("content")).strip()
                if not utxt:
                    continue
                utoks = self.eng.tokenize(utxt, add_special=False, parse_special=False)
                if len(utoks) > 384:
                    utxt = self.eng.detokenize(utoks[:384]) + " ... [full user message in PHOTON memory]"
                    utoks = utoks[:384]
                if pinned_user_toks + len(utoks) <= 1024:
                    pinned_user_parts.append(f"<|message_user|><|content_text|>{utxt}<|end_message|>")
                    pinned_user_toks += len(utoks)
                    if len(self.eng.tokenize(self._extract_text(m.get("content")), add_special=False, parse_special=False)) <= 384:
                        pinned_user_indices.add(idx)
        pinned_goal_str = "".join(pinned_user_parts)

        # --- Zone 2: Older Middle Turns -> Clean PHOTON Episodic Archive ---
        for idx in range(0, tail_start_idx):
            if idx in pinned_user_indices:
                continue
            plain = self._format_plain_archive_message(non_sys[idx], tc_id_map)
            if plain.strip():
                archive_chunks.append(plain)

        # Frame PHOTON recalled archive safely inside its own system message so control tags never break!
        prefix_full_str = (
            td_str
            + pinned_sys_str
            + effort_str
            + pinned_goal_str
            + "<|message_system|><|content_text|>[PHOTON Long-Term Memory — relevant excerpts from earlier turns:]\n"
        )
        suffix_full_str = "\n<|end_message|>" + "".join(s for _, s in tail_selected) + gen_open
        archive_text = "\n".join(archive_chunks)

        prefix_t = self.eng.tokenize(prefix_full_str, add_special=True, parse_special=True)
        body_t = self.eng.tokenize(archive_text, add_special=False, parse_special=False) if archive_text.strip() else []
        suffix_t = self.eng.tokenize(suffix_full_str, add_special=False, parse_special=True)

        # Smart agentic query: combine latest user goal + newest assistant/tool output (errors, filenames, symbols!)
        q_parts: List[str] = []
        for m in reversed(non_sys):
            if str(m.get("role", "")).lower() == "user":
                u = self._extract_text(m.get("content")).strip()
                if u:
                    q_parts.append(u[:500])
                break
        if non_sys:
            newest_txt = self._extract_text(non_sys[-1].get("content")).strip()
            if newest_txt:
                q_parts.append(newest_txt[-600:])
            for tc in non_sys[-1].get("tool_calls") or []:
                fn = tc.get("function") or {}
                if isinstance(fn, dict) and fn.get("name"):
                    q_parts.append(f"{fn.get('name')} {str(fn.get('arguments', ''))[:200]}")
        q_src = "\n".join(q_parts).strip() or "current task state workspace files"
        query_t = self.eng.tokenize(q_src, add_special=False, parse_special=False)[:160]
        if not query_t:
            query_t = suffix_t[-64:]

        return prefix_t, body_t, suffix_t, query_t

    def _stream_tokens_special(
        self,
        prompt_tokens: List[int],
        max_new_tokens: int,
        temp: float,
        stop: List[str],
        started_with_thinking: bool = True,
        raw_completion: bool = False,
        cache_prompt: bool = True,
        on_event: Optional[Any] = None,
        req_idx: int = 0,
        initial_mode: Optional[str] = None,
        initial_hdr_toks: Optional[List[int]] = None,
        initial_tool_toks: Optional[List[int]] = None,
        initial_tool_hdr: str = "",
        tool_index_offset: int = 0,
        seed: Optional[int] = None,
        prior_decoded_cnt: int = 0,
        min_p: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        stop_on_think_end: bool = False,
        sys_prefix_len: int = 0,
    ) -> Tuple[str, str, List[Dict[str, Any]], Dict, bool, List[int], Dict[str, Any]]:
        """True token-by-token streaming (PHOTON v5 native in-process Zero-Mat OR v4 llama-server /completion).

        Streams `reasoning_content`, `content`, and parsed `tool_calls` live via `on_event(kind, val)`.
        Immediately aborts GPU work if the client disconnects!
        Supports seamless multi-hop PHOTON Rolling-Thought Continuation up to 1M output tokens.
        """
        ctrl_ids = {
            self.id_model,
            self.id_think,
            self.id_text,
            self.id_tool_json,
            self.id_end_msg,
            self.id_end_samp,
        }
        if initial_mode is not None:
            mode = initial_mode
        else:
            mode = "thinking" if (started_with_thinking and not raw_completion) else "text"
        hdr_toks: List[int] = list(initial_hdr_toks) if initial_hdr_toks else []
        tool_toks: List[int] = list(initial_tool_toks) if initial_tool_toks else []
        cur_tool_hdr = initial_tool_hdr
        reasoning_parts: List[str] = []
        content_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        emitted_tokens: List[int] = []
        final_ev: Dict[str, Any] = {}
        aborted = False
        think_closed = False
        decoded_cnt = 0
        next_log_at = ((prior_decoded_cnt // 2000) + 1) * 2000
        t_req_start = time.perf_counter()
        t_first_tok: Optional[float] = None
        last_tail = ""
        log_tag = "PHOTON-v5" if getattr(self.eng, "is_v5_native", False) else "PHOTON-v4"

        def _emit(kind: str, val: Any) -> None:
            nonlocal last_tail
            if kind == "reasoning":
                s = str(val)
                if not s:
                    return
                reasoning_parts.append(s)
                last_tail = (last_tail + s)[-120:]
            elif kind == "content":
                s = str(val)
                if not s:
                    return
                content_parts.append(s)
                last_tail = (last_tail + s)[-120:]
            if on_event is not None:
                on_event(kind, val)

        def _flush_tool() -> None:
            nonlocal tool_toks, cur_tool_hdr
            if not tool_toks:
                return
            jtxt = self.eng.detokenize(tool_toks).strip()
            tool_toks = []
            try:
                obj = json.loads(jtxt)
                fname = str(obj.get("name") or cur_tool_hdr or "").strip()
                fargs = obj.get("args", obj.get("arguments", {}))
                if fname:
                    tc_obj = {
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "function",
                        "function": {
                            "name": fname,
                            "arguments": json.dumps(fargs) if not isinstance(fargs, str) else fargs,
                        },
                    }
                    idx = tool_index_offset + len(tool_calls)
                    tool_calls.append(tc_obj)
                    _emit("tool_call", (idx, tc_obj))
            except Exception:
                pass
            cur_tool_hdr = ""

        # --- PHOTON v5 HYPER-ZEROMAT IN-PROCESS FAST PATH (ZERO HTTP LOOPBACK, 2,000-2,850+ TOK/S!) ---
        if getattr(self.eng, "is_v5_native", False):
            stop_ids_v5: List[int] = []
            for s in stop:
                ids = self.eng.tokenize(s, add_special=False, parse_special=True)
                if len(ids) == 1:
                    stop_ids_v5.append(int(ids[0]))
            utf8_hold: List[int] = []

            def _emit_detok_toks(kind: str, toks_in: List[int], force_flush: bool = False) -> None:
                nonlocal utf8_hold
                if not toks_in and not (force_flush and utf8_hold):
                    return
                buf_toks = utf8_hold + toks_in
                utf8_hold = []
                # Slice mega-verified batches (M up to 2047!) into smooth 128-token SSE frames!
                step = 128
                for off in range(0, len(buf_toks), step):
                    chunk = buf_toks[off : off + step]
                    is_last = (off + step >= len(buf_toks))
                    txt = self.eng.detokenize(chunk)
                    if is_last and not force_flush and txt.endswith("\ufffd") and len(chunk) <= 4:
                        utf8_hold = chunk
                        return
                    if is_last and not force_flush and txt.endswith("\ufffd") and len(chunk) > 1:
                        # Hold trailing incomplete multi-byte token until next token arrives
                        for back in range(1, min(4, len(chunk))):
                            t_pre = self.eng.detokenize(chunk[:-back])
                            if not t_pre.endswith("\ufffd"):
                                if t_pre:
                                    _emit(kind, t_pre)
                                utf8_hold = chunk[-back:]
                                return
                    if txt:
                        _emit(kind, txt)

            def _flush_utf8_hold(cur_m: str) -> None:
                nonlocal utf8_hold
                if utf8_hold:
                    txt = self.eng.detokenize(utf8_hold)
                    utf8_hold = []
                    if txt:
                        if cur_m == "thinking":
                            _emit("reasoning", txt)
                        elif cur_m == "text" or raw_completion:
                            _emit("content", txt)

            def _on_v5_tokens(ev_toks: List[int]) -> None:
                nonlocal mode, hdr_toks, tool_toks, cur_tool_hdr, decoded_cnt, next_log_at, t_first_tok, think_closed
                if not ev_toks:
                    return
                if t_first_tok is None:
                    t_first_tok = time.perf_counter()
                decoded_cnt += len(ev_toks)
                emitted_tokens.extend(ev_toks)

                if raw_completion:
                    _emit_detok_toks("content", ev_toks)
                else:
                    has_ctrl = any(tid in ctrl_ids for tid in ev_toks)
                    if not has_ctrl:
                        if mode == "thinking":
                            _emit_detok_toks("reasoning", ev_toks)
                        elif mode == "text":
                            _emit_detok_toks("content", ev_toks)
                        elif mode == "header":
                            hdr_toks.extend(ev_toks)
                        elif mode == "tool":
                            tool_toks.extend(ev_toks)
                    else:
                        seg_buf: List[int] = []

                        def _flush_seg_v5() -> None:
                            nonlocal seg_buf
                            if not seg_buf:
                                return
                            if mode == "thinking":
                                _emit_detok_toks("reasoning", seg_buf, force_flush=True)
                            elif mode == "text":
                                _emit_detok_toks("content", seg_buf, force_flush=True)
                            seg_buf = []

                        for tid in ev_toks:
                            if tid == self.id_model:
                                _flush_seg_v5()
                                _flush_utf8_hold(mode)
                                if mode == "tool":
                                    _flush_tool()
                                mode = "header"
                                hdr_toks = []
                            elif tid == self.id_think:
                                _flush_seg_v5()
                                _flush_utf8_hold(mode)
                                mode = "thinking"
                                hdr_toks = []
                            elif tid == self.id_text:
                                _flush_seg_v5()
                                _flush_utf8_hold(mode)
                                mode = "text"
                                hdr_toks = []
                            elif tid == self.id_tool_json:
                                _flush_seg_v5()
                                _flush_utf8_hold(mode)
                                cur_tool_hdr = self.eng.detokenize(hdr_toks).strip() if hdr_toks else ""
                                hdr_toks = []
                                tool_toks = []
                                mode = "tool"
                            elif tid in (self.id_end_msg, self.id_end_samp):
                                prev_m = mode
                                _flush_seg_v5()
                                _flush_utf8_hold(mode)
                                if mode == "tool":
                                    _flush_tool()
                                mode = "idle"
                                hdr_toks = []
                                if stop_on_think_end and tid == self.id_end_msg and prev_m == "thinking":
                                    think_closed = True
                            else:
                                if mode == "header":
                                    hdr_toks.append(tid)
                                elif mode == "tool":
                                    tool_toks.append(tid)
                                elif mode in ("thinking", "text"):
                                    seg_buf.append(tid)
                        _flush_seg_v5()

                cum_dec = prior_decoded_cnt + decoded_cnt
                if cum_dec >= next_log_at:
                    dt_s = max(1e-3, time.perf_counter() - (t_first_tok or time.perf_counter()))
                    clean_tail = last_tail.replace("\n", "\\n")[-90:]
                    print(
                        f"[{log_tag}] #{req_idx} LIVE | decoded={cum_dec} tok (~{decoded_cnt/dt_s:.1f} tok/s)"
                        f" | mode={mode} | tail={clean_tail!r}",
                        flush=True,
                    )
                    next_log_at += 2000

            try:
                _, final_ev = self.eng.generate_stream_tokens(
                    prompt_tokens=prompt_tokens,
                    max_new_tokens=max_new_tokens,
                    temp=temp,
                    stop_ids=stop_ids_v5,
                    cache_prompt=cache_prompt,
                    on_tokens=_on_v5_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                    seed=seed,
                    use_spec_patch=getattr(self.eng, "use_spec_patch", True),
                    sys_prefix_len=sys_prefix_len,
                )
                _flush_utf8_hold(mode)
                if stop_on_think_end and final_ev.get("stopping_word") == "<|end_message|>" and mode == "thinking":
                    think_closed = True
                    mode = "idle"
                if mode == "tool" and tool_toks and not final_ev.get("stopped_limit"):
                    _flush_tool()
            except _ClientDisconnected:
                aborted = True
                print(
                    f"[{log_tag}] #{req_idx} ABORTED by client disconnect at {prior_decoded_cnt + decoded_cnt} tok!",
                    flush=True,
                )

            content = "".join(content_parts)
            reasoning = "".join(reasoning_parts)
            end_state = {
                "mode": mode,
                "hdr_toks": hdr_toks,
                "tool_toks": tool_toks,
                "cur_tool_hdr": cur_tool_hdr,
                "think_closed": think_closed,
            }
            return content, reasoning, tool_calls, final_ev, aborted, emitted_tokens, end_state

        payload: Dict[str, Any] = {
            "prompt": [int(t) for t in prompt_tokens],
            "n_predict": int(max_new_tokens),
            "temperature": float(temp),
            "cache_prompt": bool(cache_prompt),
            "return_tokens": True,
            "stream": True,
            "timings_per_token": False,
            "stop": stop,
        }
        if temp <= 0.0:
            payload["top_k"] = 1
        else:
            if top_k is not None:
                payload["top_k"] = int(top_k)
            if top_p is not None:
                payload["top_p"] = float(top_p)
            if min_p is not None:
                payload["min_p"] = float(min_p)
        if seed is not None:
            payload["seed"] = int(seed)
        body = json.dumps(payload).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.eng.port, timeout=600.0)

        try:
            conn.request("POST", "/completion", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                err_txt = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"llama-server /completion HTTP {resp.status}: {err_txt[:400]}")

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    ev = json.loads(data_str)
                except Exception:
                    continue

                ev_text = str(ev.get("content", ""))
                ev_toks = [int(t) for t in (ev.get("tokens") or [])]
                if ev_toks:
                    if t_first_tok is None:
                        t_first_tok = time.perf_counter()
                    decoded_cnt += len(ev_toks)
                    emitted_tokens.extend(ev_toks)

                if raw_completion:
                    if ev_text:
                        _emit("content", ev_text)
                elif ev_toks:
                    has_ctrl = any(tid in ctrl_ids for tid in ev_toks)
                    if not has_ctrl:
                        if mode == "thinking":
                            if ev_text:
                                _emit("reasoning", ev_text)
                        elif mode == "text":
                            if ev_text:
                                _emit("content", ev_text)
                        elif mode == "header":
                            hdr_toks.extend(ev_toks)
                        elif mode == "tool":
                            tool_toks.extend(ev_toks)
                    else:
                        seg_buf: List[int] = []

                        def _flush_seg() -> None:
                            nonlocal seg_buf
                            if not seg_buf:
                                return
                            txt = self.eng.detokenize(seg_buf)
                            seg_buf = []
                            if mode == "thinking":
                                _emit("reasoning", txt)
                            elif mode == "text":
                                _emit("content", txt)

                        for tid_idx, tid in enumerate(ev_toks):
                            if tid == self.id_model:
                                _flush_seg()
                                if mode == "tool":
                                    _flush_tool()
                                mode = "header"
                                hdr_toks = []
                            elif tid == self.id_think:
                                _flush_seg()
                                mode = "thinking"
                                hdr_toks = []
                            elif tid == self.id_text:
                                _flush_seg()
                                mode = "text"
                                hdr_toks = []
                            elif tid == self.id_tool_json:
                                _flush_seg()
                                cur_tool_hdr = self.eng.detokenize(hdr_toks).strip() if hdr_toks else ""
                                hdr_toks = []
                                tool_toks = []
                                mode = "tool"
                            elif tid in (self.id_end_msg, self.id_end_samp):
                                prev_mode = mode
                                _flush_seg()
                                if mode == "tool":
                                    _flush_tool()
                                mode = "idle"
                                hdr_toks = []
                                if stop_on_think_end and tid == self.id_end_msg and prev_mode == "thinking":
                                    trim_extra = len(ev_toks) - 1 - tid_idx
                                    if trim_extra > 0:
                                        emitted_tokens = emitted_tokens[:-trim_extra]
                                        decoded_cnt -= trim_extra
                                    think_closed = True
                                    break
                            else:
                                if mode == "header":
                                    hdr_toks.append(tid)
                                elif mode == "tool":
                                    tool_toks.append(tid)
                                elif mode in ("thinking", "text"):
                                    seg_buf.append(tid)
                        _flush_seg()
                        if think_closed:
                            t_now = time.perf_counter()
                            t_ft = t_first_tok or t_now
                            final_ev = {
                                "stop": True,
                                "stopped_word": True,
                                "stopping_word": "<|end_message|>",
                                "stop_type": "word",
                                "timings": {
                                    "prompt_ms": (t_ft - t_req_start) * 1000.0,
                                    "prompt_n": len(prompt_tokens),
                                    "predicted_ms": max(1.0, (t_now - t_ft) * 1000.0),
                                    "predicted_n": decoded_cnt,
                                    "draft_n": 0,
                                    "draft_n_accepted": 0,
                                },
                            }
                            break
                elif ev_text:
                    if mode == "thinking":
                        _emit("reasoning", ev_text)
                    elif mode == "text":
                        _emit("content", ev_text)

                cum_dec = prior_decoded_cnt + decoded_cnt
                if cum_dec >= next_log_at:
                    dt_s = max(1e-3, time.perf_counter() - (t_first_tok or time.perf_counter()))
                    clean_tail = last_tail.replace("\n", "\\n")[-90:]
                    print(
                        f"[PHOTON-v4] #{req_idx} LIVE | decoded={cum_dec} tok (~{decoded_cnt/dt_s:.1f} tok/s)"
                        f" | mode={mode} | tail={clean_tail!r}",
                        flush=True,
                    )
                    next_log_at += 2000

                if ev.get("stop"):
                    final_ev = ev
                    break

            # Only flush an open tool buffer if this hop actually reached EOS/stop (not mid-tool rolling limit)
            if mode == "tool" and tool_toks and not final_ev.get("stopped_limit"):
                _flush_tool()
        except _ClientDisconnected:
            aborted = True
            print(f"[PHOTON-v4] #{req_idx} ABORTED by client disconnect at {prior_decoded_cnt + decoded_cnt} tok!", flush=True)
        finally:
            conn.close()

        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        end_state = {
            "mode": mode,
            "hdr_toks": hdr_toks,
            "tool_toks": tool_toks,
            "cur_tool_hdr": cur_tool_hdr,
            "think_closed": think_closed,
        }
        return content, reasoning, tool_calls, final_ev, aborted, emitted_tokens, end_state

    def _build_rolling_continuation_prompt(
        self,
        base_prompt_tokens: List[int],
        all_gen_tokens: List[int],
        started_with_thinking: bool,
        raw_completion: bool,
        last_user_text: str,
        roll_hop: int,
        snap_code_blocks: bool,
    ) -> Tuple[List[int], float, float, int, int]:
        """PHOTON Rolling-Thought Continuation:
        Compresses earlier generated thought/code onto the 81.4 MiB INT4 GPU sidecar,
        pins the original prompt prefix + recent 3,072 generated tokens verbatim,
        and resumes generation seamlessly inside the same SSE stream (up to 1M output ceiling!).
        """
        t_roll = time.perf_counter()
        # Strip trailing generation opener (<|message_model|><|content_thinking|> or <|content_text|>) from base_prompt_tokens
        base_core = list(base_prompt_tokens)
        if not raw_completion and len(base_core) >= 2:
            if base_core[-1] in (self.id_think, self.id_text) and base_core[-2] == self.id_model:
                base_core = base_core[:-2]

        # Cap base_core so rolled prompt stays compact (~8K-14K) and opens maximal fresh generation runway!
        base_cap = min(6144, max(2048, self.eng.n_ctx // 6))
        if len(base_core) > base_cap:
            keep_h = int(base_cap * 0.65)
            base_core = base_core[:keep_h] + base_core[-(base_cap - keep_h) :]

        tail_keep = min(3072, max(512, len(all_gen_tokens) // 3))
        older_toks = all_gen_tokens[:-tail_keep]
        recent_toks = all_gen_tokens[-tail_keep:]

        # Determine exact Inkling-2-Mini control mode right at the boundary before recent_toks[0]
        split_mode = "thinking" if (started_with_thinking and not raw_completion) else "text"
        split_hdr: List[int] = []
        split_tool_name = ""
        if not raw_completion:
            for tid in older_toks:
                if tid == self.id_model:
                    split_mode = "header"
                    split_hdr = []
                elif tid == self.id_think:
                    split_mode = "thinking"
                    split_hdr = []
                elif tid == self.id_text:
                    split_mode = "text"
                    split_hdr = []
                elif tid == self.id_tool_json:
                    split_tool_name = self.eng.detokenize(split_hdr).strip() if split_hdr else ""
                    split_hdr = []
                    split_mode = "tool"
                elif tid in (self.id_end_msg, self.id_end_samp):
                    split_mode = "idle"
                    split_hdr = []
                elif split_mode == "header":
                    split_hdr.append(tid)

        # Build exact native opener so recent_toks continues mid-sentence / mid-code with ZERO seam break!
        if raw_completion:
            opener_toks: List[int] = []
        elif split_mode == "thinking":
            opener_toks = [self.id_model, self.id_think]
        elif split_mode == "text":
            opener_toks = [self.id_model, self.id_text]
        elif split_mode == "tool":
            opener_toks = self.eng.tokenize(
                f"<|message_model|>{split_tool_name}<|content_invoke_tool_json|>",
                add_special=False,
                parse_special=True,
            )
        elif split_mode == "header":
            opener_toks = [self.id_model] + split_hdr
        else:
            opener_toks = []

        # Clean older generated tokens into plain control-token-free text for PHOTON GPU sidecar indexing
        older_plain = re.sub(r"<\|[^|]+\|>", "\n", self.eng.detokenize(older_toks)).strip()
        body_t = self.eng.tokenize(older_plain, add_special=False, parse_special=False) if older_plain else []

        mem_hdr_toks = self.eng.tokenize(
            f"<|message_system|><|content_text|>[PHOTON Rolling Memory (hop {roll_hop}) — key earlier thought & code recalled:]\n",
            add_special=False,
            parse_special=True,
        )
        mem_end_toks = self.eng.tokenize("\n<|end_message|>", add_special=False, parse_special=True)
        prefix_t = base_core + mem_hdr_toks
        suffix_t = mem_end_toks + opener_toks + recent_toks

        if len(body_t) < 64:
            rolled = prefix_t + body_t + suffix_t
            return rolled, 0.0, (time.perf_counter() - t_roll) * 1000.0, len(older_toks), len(body_t)

        # Query PHOTON GPU sidecar using the live tail of recent_toks + original user goal!
        recent_tail_plain = re.sub(r"<\|[^|]+\|>", " ", self.eng.detokenize(recent_toks[-192:])).strip()
        q_src = f"{last_user_text[:400]}\n{recent_tail_plain[-500:]}".strip() or "continue implementation"
        query_t = self.eng.tokenize(q_src, add_special=False, parse_special=False)[:160]
        if not query_t:
            query_t = recent_toks[-64:]

        cache, cache_hit, is_ultra = self._get_or_build_cache(prefix_t, body_t)
        c_ms = 0.0 if cache_hit else cache.compress_ms
        mem_recalled_target = min(3072, max(1024, self.eng.n_ctx // 10))
        scan_budget = min(self.eng.n_ctx // 2, len(prefix_t) + len(suffix_t) + mem_recalled_target)
        if is_ultra:
            rolled, _, s_ms = self.eng.scan_ultra_hierarchy(cache, suffix_t, query_t, max_body_budget=scan_budget)
        else:
            rolled, _, s_ms = self.eng.scan_hierarchy(
                cache,
                suffix_t,
                query_t,
                max_body_budget=scan_budget,
                snap_code_blocks=snap_code_blocks,
            )
        recalled_body_n = max(0, len(rolled) - len(prefix_t) - len(suffix_t))
        return rolled, c_ms, s_ms, len(older_toks), recalled_body_n

    def _get_or_build_cache(
        self, prefix_t: List[int], body_t: List[int]
    ) -> Tuple[PhotonHierarchyCache, bool, bool]:
        h = hashlib.sha256()
        h.update(f"{len(prefix_t)}:{len(body_t)}:".encode("ascii"))
        if len(body_t) <= 65536:
            h.update(np.asarray(body_t, dtype=np.int32).tobytes())
        else:
            arr = np.asarray(body_t, dtype=np.int32)
            h.update(arr[:8192].tobytes())
            h.update(arr[len(arr) // 2 - 4096 : len(arr) // 2 + 4096].tobytes())
            h.update(arr[-8192:].tobytes())
        key = h.hexdigest()

        if self._cached_body_hash == key and self._cached_hierarchy is not None:
            return self._cached_hierarchy, True, self._cached_is_ultra

        self._cached_hierarchy = None
        self._cached_body_hash = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        use_ultra = len(body_t) > 2_000_000
        if use_ultra:
            cache = self.eng.build_ultra_hierarchy_cache(prefix_t, np.asarray(body_t, dtype=np.int32))
        else:
            cache = self.eng.build_hierarchy_cache(prefix_t, body_t)
        self._cached_body_hash = key
        self._cached_hierarchy = cache
        self._cached_is_ultra = use_ultra
        return cache, False, use_ultra

    _DYNAMIC_PREFIX_MARKERS = (
        "\nConversation started:",
        "\n# Hermes runtime environment",
        "\nCurrent working directory:",
        "\nWorking directory:",
        "\nCurrent time:",
        "\nCurrent date:",
        "\nSession ID:",
        "\nPlatform:",
        "\nLocal time:",
        "\nToday's date",
        "<|message_system|><|content_text|>Thinking effort level:",
    )

    def _compute_static_prefix_len(self, prompt_text: str, tokens: List[int]) -> int:
        """Compute exact bit-identical static prefix length (tools + static system prompt before CWD/timestamp)
        for PHOTON v5.5 Host-RAM FULL-state prefix KV caching (~18 ms restore vs ~5,400 ms prefill!).
        """
        n_tok = len(tokens)
        if n_tok < 1200:
            return 0
        u_pos = prompt_text.find("<|message_user|>")
        search_end = u_pos if u_pos > 0 else len(prompt_text)
        # Prefer cutting right before per-task CWD marker so same-day Conversation started/Model/Host stay cached too!
        split_ch = -1
        for cwd_marker in ("\nCurrent working directory:", "\nWorking directory:"):
            idx = prompt_text.find(cwd_marker, 0, search_end)
            if idx > 0 and (split_ch < 0 or idx < split_ch):
                split_ch = idx
        if split_ch < 0:
            for marker in self._DYNAMIC_PREFIX_MARKERS:
                idx = prompt_text.find(marker, 0, search_end)
                if idx > 0 and (split_ch < 0 or idx < split_ch):
                    split_ch = idx
        if split_ch < 0 and u_pos > 0:
            # No dynamic runtime header inside system prompt (e.g. static 14K system prompt) -> cache up to user turn!
            split_ch = u_pos
        if split_ch < 2048:
            return 0
        pfx_toks = self.eng.tokenize(prompt_text[:split_ch], add_special=True, parse_special=True)
        # Walk exact token match boundary so BPE seams can NEVER drift!
        k = 0
        lim = min(len(pfx_toks), n_tok - 4)
        while k < lim and pfx_toks[k] == tokens[k]:
            k += 1
        return k if k >= 1024 else 0

    def run_generation(
        self,
        prompt_text: str,
        max_new_tokens: Optional[int] = None,
        temperature: float = 1.0,
        photon_mode: str = "auto",
        snap_code_blocks: bool = True,
        thinking_effort: float = 0.99,
        started_with_thinking: bool = True,
        raw_completion: bool = False,
        last_user_text: str = "",
        messages: Optional[List[Dict]] = None,
        tools: Optional[List[Dict]] = None,
        on_event: Optional[Any] = None,
        seed: Optional[int] = None,
        photon_roll_window: Optional[int] = None,
        min_p: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> Tuple[str, str, List[Dict[str, Any]], SpecPhotonMetrics]:
        with self.lock:
            self.requests_served += 1
            self.last_dual_phase = {}
            req_idx = self.requests_served
            eff = max(0.0, min(0.99, float(thinking_effort)))
            mode = (photon_mode or "auto").lower().strip()
            json_mirror = self.json_tool_mirror and self._has_file_write_tool(tools)
            gen_open_str, init_parser_mode = self._generation_opener(started_with_thinking, tools)

            if mode == "mapreduce" and not raw_completion:
                txt, m = self.eng.generate_stratified_mapreduce(
                    prompt_text,
                    reduce_max_tokens=max_new_tokens or 2048,
                    temp=temperature,
                    thinking_effort=eff,
                )
                if on_event is not None and txt:
                    on_event("content", txt)
                return txt, "", [], m

            tokens = self.eng.tokenize(prompt_text, add_special=True, parse_special=True)
            raw_len = len(tokens)
            # Reconstructed PHOTON target budget (leaves massive room inside n_ctx for unlimited thinking!)
            budget = min(self.eng.target_reconstructed_budget, max(2048, int(self.eng.n_ctx * 0.45)))

            used_direct = False
            cache_hit = False
            compress_ms = 0.0
            select_ms = 0.0
            route_tag = "DIRECT"
            arch_len = 0
            sys_prefix_len = 0

            if raw_len <= self.eng.direct_threshold:
                reconstructed = tokens
                used_direct = True
                if not raw_completion and getattr(self.eng, "is_v5_native", False):
                    sys_prefix_len = self._compute_static_prefix_len(prompt_text, reconstructed)
            else:
                t_part = time.perf_counter()
                # Detect multi-turn / tool-using agentic conversation vs. single huge pasted document!
                is_single_huge_user_doc = False
                sys_msgs_all: List[Dict] = []
                non_sys_all: List[Dict] = []
                if messages:
                    sys_msgs_all = [m for m in messages if str(m.get("role", "")).lower() == "system"]
                    non_sys_all = [m for m in messages if str(m.get("role", "")).lower() != "system"]
                    if len(non_sys_all) == 1 and str(non_sys_all[0].get("role", "")).lower() == "user" and not tools:
                        is_single_huge_user_doc = True

                # --- EPOCH-BASED APPEND-ONLY FAST PATH (40x-65x faster prefill on multi-turn tool loops!) ---
                # Keep the compacted Epoch base bit-for-bit identical across consecutive tool turns and only
                # append new turns until `len(epoch_base + delta) > direct_threshold`, giving 100% KV cache reuse!
                eff_str = "0" if eff == 0.0 else f"{eff:g}"
                used_epoch_append = False
                if (
                    messages
                    and not raw_completion
                    and not is_single_huge_user_doc
                    and mode == "auto"
                    and self._epoch_base_tokens is not None
                    and self._epoch_eff_str == eff_str
                    and len(non_sys_all) >= self._epoch_msg_count
                    # On fresh human `user` follow-ups, re-scan PHOTON memory so archival questions retrieve freshly;
                    # on autonomous `tool`/`assistant` turns, stay strictly append-only for instant KV cache hits!
                    and (len(non_sys_all) == 0 or str(non_sys_all[-1].get("role", "")).lower() != "user")
                ):
                    cur_fp = self._compute_agent_fp(
                        tools, sys_msgs_all, non_sys_all[: self._epoch_msg_count], json_mirror=json_mirror
                    )
                    if cur_fp == self._epoch_session_fp:
                        tc_id_map = self._build_tool_id_map(messages)
                        delta_parts: List[str] = []
                        for dm_i, dm in enumerate(non_sys_all[self._epoch_msg_count :]):
                            is_last_dm = (self._epoch_msg_count + dm_i) == (len(non_sys_all) - 1)
                            dm_cap = 4096 if (is_last_dm and str(dm.get("role", "")).lower() == "tool") else 1536
                            d_ren, _, _ = self._render_capped_message(
                                dm, tc_id_map, single_msg_cap=dm_cap, json_mirror=json_mirror
                            )
                            if d_ren:
                                delta_parts.append(d_ren)
                        delta_toks = self.eng.tokenize(
                            "".join(delta_parts) + gen_open_str, add_special=False, parse_special=True
                        )
                        cand_epoch = self._epoch_base_tokens + delta_toks
                        if len(cand_epoch) <= self.eng.direct_threshold:
                            reconstructed = cand_epoch
                            route_tag = f"PHOTON-EPOCH-{self._epoch_id}"
                            cache_hit = True
                            arch_len = self._epoch_arch_len
                            sys_prefix_len = len(self._epoch_base_tokens)
                            select_ms = (time.perf_counter() - t_part) * 1000.0
                            used_epoch_append = True

                if not used_epoch_append:
                    if messages and not raw_completion and not is_single_huge_user_doc:
                        # Proper 3-zone agentic memory split:
                        # Pinned Prefix (tools + system + user goals) + PHOTON Older Archive + Pinned Recent Tail!
                        prefix_t, body_t, suffix_t, query_t = self._partition_agentic_chat(
                            messages=messages,
                            tools=tools,
                            thinking_effort=eff,
                            started_with_thinking=started_with_thinking,
                            budget=budget,
                        )
                        route_tag = "PHOTON-AGENT"
                    else:
                        prefix_t, body_t, suffix_t, query_t = self.eng.partition_prompt(tokens)
                        route_tag = "PHOTON-DOC"
                        if len(body_t) == 0 or (len(prefix_t) + len(suffix_t)) > (budget - 256):
                            if messages and not raw_completion:
                                prefix_t, body_t, suffix_t, query_t = self._partition_agentic_chat(
                                    messages=messages,
                                    tools=tools,
                                    thinking_effort=eff,
                                    started_with_thinking=started_with_thinking,
                                    budget=budget,
                                )
                                route_tag = "PHOTON-AGENT"

                    part_ms = (time.perf_counter() - t_part) * 1000.0
                    arch_len = len(body_t)

                    if len(body_t) < 32:
                        reconstructed = prefix_t + body_t + suffix_t
                        if len(reconstructed) > budget and raw_completion:
                            reconstructed = tokens[: budget // 3] + tokens[-(budget - budget // 3) :]
                        select_ms = part_ms
                    else:
                        cache, cache_hit, is_ultra = self._get_or_build_cache(prefix_t, body_t)
                        compress_ms = 0.0 if cache_hit else cache.compress_ms

                        if mode == "multihop" and not is_ultra:
                            txt, m = self.eng.generate_multihop(
                                prompt_text,
                                max_new_tokens=max_new_tokens or 2048,
                                temp=temperature,
                                hierarchy_cache=cache,
                            )
                            if on_event is not None and txt:
                                on_event("content", txt)
                            return txt, "", [], m

                        scan_budget = min(self.eng.n_ctx // 2, max(budget, len(prefix_t) + len(suffix_t) + 2048))
                        if is_ultra:
                            reconstructed, _, scan_ms = self.eng.scan_ultra_hierarchy(
                                cache, suffix_t, query_t, max_body_budget=scan_budget
                            )
                        else:
                            reconstructed, _, scan_ms = self.eng.scan_hierarchy(
                                cache,
                                suffix_t,
                                query_t,
                                max_body_budget=scan_budget,
                                snap_code_blocks=snap_code_blocks,
                            )
                        select_ms = part_ms + scan_ms

                    # Freeze this compacted PHOTON-AGENT state as a new append-only Epoch base!
                    if route_tag == "PHOTON-AGENT" and messages and not raw_completion:
                        base_no_open = list(reconstructed)
                        if len(base_no_open) >= 2 and base_no_open[-1] in (self.id_think, self.id_text) and base_no_open[-2] == self.id_model:
                            base_no_open = base_no_open[:-2]
                        elif len(base_no_open) >= 1 and base_no_open[-1] == self.id_model:
                            base_no_open = base_no_open[:-1]
                        self._epoch_id += 1
                        self._epoch_base_tokens = base_no_open
                        self._epoch_msg_count = len(non_sys_all)
                        self._epoch_session_fp = self._compute_agent_fp(
                            tools, sys_msgs_all, non_sys_all, json_mirror=json_mirror
                        )
                        self._epoch_eff_str = eff_str
                        self._epoch_arch_len = arch_len
                        sys_prefix_len = len(base_no_open)
                        route_tag = f"PHOTON-EPOCH-{self._epoch_id}(new)"

            # Final hard guarantee: prompt fits cleanly with huge room left for unlimited thinking!
            max_prompt_cap = self.eng.n_ctx - 1024
            if len(reconstructed) > max_prompt_cap:
                keep_h = max_prompt_cap // 3
                reconstructed = reconstructed[:keep_h] + reconstructed[-(max_prompt_cap - keep_h) :]

            # True 1M-token output ceiling via PHOTON Rolling-Thought Continuation!
            total_budget = (
                int(max_new_tokens)
                if (max_new_tokens is not None and int(max_new_tokens) > 0)
                else self.max_output_ceiling
            )
            stop_toks = (
                ["<|content_model_end_sampling|>", "<|end_of_text|>", "<eos>"]
                if not raw_completion
                else ["<|end_message|>", "<|content_model_end_sampling|>", "<|end_of_text|>", "<eos>"]
            )

            t_srv = time.perf_counter()
            cur_prompt = list(reconstructed)
            all_gen_tokens: List[int] = []
            content_acc: List[str] = []
            reasoning_acc: List[str] = []
            tool_calls_all: List[Dict[str, Any]] = []
            cur_state: Dict[str, Any] = {
                "mode": "text" if raw_completion else init_parser_mode,
                "hdr_toks": [],
                "tool_toks": [],
                "cur_tool_hdr": "",
            }
            # PHOTON v4 Dual-Phase Adaptive Coding Gear:
            # Phase 1 (<|content_thinking|>) runs at user's creative temp; once thinking closes (<|end_message|>),
            # Phase 2 (<|content_text|> / <|content_invoke_tool_json|>) resumes with ~58ms 99.9% KV cache hit
            # at deterministic coding_temp (0.0) to unlock 720-927+ tok/s exact ngram-simple(16,512) code emission!
            use_dual_phase = (
                self.dual_phase_coding
                and started_with_thinking
                and not raw_completion
                and float(temperature) > self.coding_temp + 1e-6
            )
            in_think_phase = use_dual_phase
            dp_transitioned = False
            dp_think_tok = 0
            dp_think_ms = 0.0
            dp_code_tok = 0
            dp_code_ms = 0.0
            dp_resume_pf_ms = 0.0
            rolled_this_req = False

            prompt_ms = 0.0
            prompt_n = 0
            cache_n = 0
            pfx_restore_ms = 0.0
            pred_ms = 0.0
            pred_n = 0
            draft_n = 0
            draft_acc = 0
            roll_hops = 1
            max_roll_hops = 64

            for hop_i in range(1, max_roll_hops + 1):
                avail_out = max(128, self.eng.n_ctx - len(cur_prompt) - 32)
                hop_cap = avail_out
                if photon_roll_window is not None and int(photon_roll_window) >= 256:
                    hop_cap = min(avail_out, int(photon_roll_window))
                hop_max_new = min(hop_cap, max(1, total_budget - pred_n))

                hop_temp = temperature if (in_think_phase or not use_dual_phase) else self.coding_temp
                hop_stop = (
                    ["<|end_message|>", "<|content_model_end_sampling|>", "<|end_of_text|>", "<eos>"]
                    if in_think_phase
                    else stop_toks
                )
                hop_min_p = min_p if hop_temp > 0.0 else None
                hop_top_p = top_p if hop_temp > 0.0 else None
                hop_top_k = top_k if hop_temp > 0.0 else None

                c_part, r_part, tc_part, resp, aborted, emitted_toks, cur_state = self._stream_tokens_special(
                    cur_prompt,
                    max_new_tokens=hop_max_new,
                    temp=hop_temp,
                    stop=hop_stop,
                    started_with_thinking=started_with_thinking,
                    raw_completion=raw_completion,
                    cache_prompt=(not rolled_this_req),
                    on_event=on_event,
                    req_idx=req_idx,
                    initial_mode=cur_state["mode"],
                    initial_hdr_toks=cur_state["hdr_toks"],
                    initial_tool_toks=cur_state["tool_toks"],
                    initial_tool_hdr=cur_state["cur_tool_hdr"],
                    tool_index_offset=len(tool_calls_all),
                    seed=(seed + hop_i - 1) if seed is not None else None,
                    prior_decoded_cnt=len(all_gen_tokens),
                    min_p=hop_min_p,
                    top_p=hop_top_p,
                    top_k=hop_top_k,
                    stop_on_think_end=in_think_phase,
                    sys_prefix_len=(0 if rolled_this_req else sys_prefix_len),
                )
                if c_part:
                    content_acc.append(c_part)
                if r_part:
                    reasoning_acc.append(r_part)
                if tc_part:
                    tool_calls_all.extend(tc_part)
                all_gen_tokens.extend(emitted_toks)

                tim = resp.get("timings", {}) or {}
                hop_pf_ms = float(tim.get("prompt_ms", 0.0))
                hop_pred_ms = float(tim.get("predicted_ms", 0.0))
                hop_pred_n = int(tim.get("predicted_n", len(emitted_toks)))
                prompt_ms += hop_pf_ms
                prompt_n += int(tim.get("prompt_n", 0))
                if hop_i == 1:
                    cache_n = int(tim.get("cache_n", 0))
                    pfx_restore_ms = float((resp.get("v5_stats") or {}).get("prefix_restore_ms", 0.0))
                pred_ms += hop_pred_ms
                pred_n += hop_pred_n
                draft_n += int(tim.get("draft_n", 0))
                draft_acc += int(tim.get("draft_n_accepted", 0))

                if in_think_phase:
                    dp_think_tok += hop_pred_n
                    dp_think_ms += hop_pred_ms
                elif dp_transitioned:
                    if dp_code_tok == 0:
                        dp_resume_pf_ms = hop_pf_ms
                    dp_code_tok += hop_pred_n
                    dp_code_ms += hop_pred_ms

                stop_type = str(resp.get("stop_type") or "").lower()
                stopping_word = str(resp.get("stopping_word") or "")
                hit_eos = (
                    bool(resp.get("stopped_eos"))
                    or bool(resp.get("stopped_word"))
                    or stop_type in ("eos", "word")
                )
                hit_limit = (
                    bool(resp.get("stopped_limit"))
                    or stop_type == "limit"
                    or (not hit_eos and hop_pred_n >= max(1, hop_max_new - 8))
                )

                # Dual-Phase transition: thinking ended cleanly on <|end_message|> -> shift to Coding Gear!
                if (
                    in_think_phase
                    and not aborted
                    and pred_n < total_budget
                    and (
                        bool(cur_state.get("think_closed"))
                        or stopping_word == "<|end_message|>"
                        or (hit_eos and stopping_word == "" and cur_state["mode"] == "idle")
                    )
                    and stopping_word not in ("<|content_model_end_sampling|>", "<|end_of_text|>", "<eos>")
                ):
                    bridge_toks = (
                        [self.id_model]
                        if (emitted_toks and emitted_toks[-1] == self.id_end_msg)
                        else [self.id_end_msg, self.id_model]
                    )
                    all_gen_tokens.extend(bridge_toks)
                    in_think_phase = False
                    dp_transitioned = True
                    cur_state = {"mode": "header", "hdr_toks": [], "tool_toks": [], "cur_tool_hdr": ""}
                    cand_prompt = cur_prompt + emitted_toks + bridge_toks
                    if len(cand_prompt) <= self.eng.n_ctx - 512:
                        cur_prompt = cand_prompt
                    else:
                        # Thinking filled almost the entire window -> seamlessly roll before Phase 2!
                        rolled_this_req = True
                        roll_hops += 1
                        cur_prompt, r_c_ms, r_s_ms, _, _ = self._build_rolling_continuation_prompt(
                            base_prompt_tokens=reconstructed,
                            all_gen_tokens=all_gen_tokens,
                            started_with_thinking=started_with_thinking,
                            raw_completion=raw_completion,
                            last_user_text=last_user_text,
                            roll_hop=roll_hops,
                            snap_code_blocks=snap_code_blocks,
                        )
                        compress_ms += r_c_ms
                        select_ms += r_s_ms
                    continue

                if aborted or hit_eos or not hit_limit:
                    break
                if pred_n >= total_budget or hop_i >= max_roll_hops or len(all_gen_tokens) < 256:
                    break

                # Hit KV window mid-generation -> seamlessly roll earlier thought into PHOTON GPU sidecar!
                rolled_this_req = True
                roll_hops += 1
                cur_prompt, r_c_ms, r_s_ms, older_n, recalled_n = self._build_rolling_continuation_prompt(
                    base_prompt_tokens=reconstructed,
                    all_gen_tokens=all_gen_tokens,
                    started_with_thinking=started_with_thinking,
                    raw_completion=raw_completion,
                    last_user_text=last_user_text,
                    roll_hop=roll_hops,
                    snap_code_blocks=snap_code_blocks,
                )
                compress_ms += r_c_ms
                select_ms += r_s_ms
                print(
                    f"[PHOTON-v4] #{req_idx} ROLL-HOP {roll_hops} | total_out={pred_n} tok"
                    f" | compressed_thought={older_n}->{recalled_n} tok (comp={r_c_ms:.1f}ms, scan={r_s_ms:.1f}ms)"
                    f" | new_prompt={len(cur_prompt)} tok | mode={cur_state['mode']} | resuming seamlessly!",
                    flush=True,
                )

            srv_wall_ms = (time.perf_counter() - t_srv) * 1000.0
            content = "".join(content_acc).strip()
            reasoning = "".join(reasoning_acc).strip()
            tool_calls = tool_calls_all
            pred_tps = (pred_n / max(1e-6, pred_ms / 1000.0)) if pred_ms > 0 else 0.0

            dp_log = ""
            if dp_transitioned:
                th_tps = (dp_think_tok / max(1e-6, dp_think_ms / 1000.0)) if dp_think_ms > 0 else 0.0
                cd_tps = (dp_code_tok / max(1e-6, dp_code_ms / 1000.0)) if dp_code_ms > 0 else 0.0
                self.last_dual_phase = {
                    "dual_phase_active": True,
                    "phase1_think_tok": dp_think_tok,
                    "phase1_think_tps": round(th_tps, 1),
                    "phase2_resume_ms": round(dp_resume_pf_ms, 1),
                    "phase2_code_tok": dp_code_tok,
                    "phase2_code_tps": round(cd_tps, 1),
                }
                dp_log = f" | dual[think={th_tps:.0f}->code={cd_tps:.0f}t/s, resume={dp_resume_pf_ms:.0f}ms]"

            total_pf_ms = compress_ms + select_ms + prompt_ms
            total_ms = compress_ms + select_ms + srv_wall_ms
            acc_rate = (draft_acc / draft_n) if draft_n > 0 else 0.0
            log_tag = "PHOTON-v5" if getattr(self.eng, "is_v5_native", False) else "PHOTON-v4"
            pfx_tag = f", pfx_ram={pfx_restore_ms:.0f}ms" if pfx_restore_ms > 0.0 else ""
            print(
                f"[{log_tag}] #{req_idx} {route_tag}"
                f"{'(hit)' if cache_hit else ''}"
                f"{f'[roll={roll_hops}]' if roll_hops > 1 else ''}"
                f" | in={raw_len}->{len(reconstructed)} (kv_cache={cache_n}, pf_new={prompt_n}, arch={arch_len}{pfx_tag})"
                f" | out={pred_n} tok @ {pred_tps:.1f} tok/s (acc={acc_rate*100:.1f}%){dp_log}"
                f" | tools={len(tool_calls)} | think_chars={len(reasoning)} | txt_chars={len(content)}"
                f" | pf={total_pf_ms:.0f}ms | e2e={total_ms/1000:.2f}s",
                flush=True,
            )
            metrics = SpecPhotonMetrics(
                raw_input_tokens=raw_len,
                reconstructed_tokens=len(reconstructed),
                output_tokens=pred_n,
                compress_ms=compress_ms,
                select_ms=select_ms,
                base_prefill_ms=prompt_ms,
                total_prefill_ms=total_pf_ms,
                effective_prefill_tok_s=raw_len / max(1e-6, total_pf_ms / 1000.0),
                decode_ms=pred_ms,
                decode_tok_s=pred_tps,
                total_ms=total_ms,
                draft_n=draft_n,
                draft_n_accepted=draft_acc,
                acceptance_rate=acc_rate,
                cuda_kv_mib=self.eng.cuda_kv_mib,
                sidecar_vram_mib=self.eng.sidecar_vram_mib,
                used_direct_path=used_direct,
                cache_hit=cache_hit,
                hops=roll_hops,
            )
            return content, reasoning, tool_calls, metrics


def make_handler(state: PhotonApogeeServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle(self) -> None:
            try:
                super().handle()
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass

        def log_message(self, fmt: str, *args) -> None:
            tag = "PHOTON-v5" if getattr(state.eng, "is_v5_native", False) else "PHOTON-v4"
            print(f"[{tag}] {self.address_string()} - {fmt % args}", flush=True)

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, obj: Dict, code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                raw = INDEX_HTML.encode("utf-8")
                self.send_response(200)
                self._send_cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path == "/health":
                is_v5 = bool(getattr(state.eng, "is_v5_native", False))
                self._send_json({
                    "status": "ok",
                    "engine": "PHOTON v5 Hyper-ZeroMat" if is_v5 else "PHOTON v4 Hyper",
                    "model_id": MODEL_ID,
                    "base_model": state.base_model_name,
                    "spec_type": state.eng.spec_type,
                    "speculative_active": state.speculative_active,
                    "n_ctx": state.eng.n_ctx,
                    "n_ubatch": state.eng.n_ubatch,
                    "spec_draft_n_ubatch": state.eng.spec_draft_n_ubatch,
                    "dual_phase_coding": state.dual_phase_coding,
                    "coding_temp": state.coding_temp,
                    "json_tool_mirror": state.json_tool_mirror,
                    "cuda_kv_mib": round(state.eng.cuda_kv_mib, 2),
                    "sidecar_vram_mib": round(state.eng.sidecar_vram_mib, 2),
                    "default_temperature": state.default_temperature,
                    "default_thinking_effort": state.default_thinking_effort,
                    "rolling_output_ceiling": state.max_output_ceiling,
                    "thinking_limit": f"rolling PHOTON continuation up to {state.max_output_ceiling:,} tokens",
                    "requests_served": state.requests_served,
                })
                return
            if path in ("/v1/models", "/api/v1/models", "/models"):
                self._send_json({
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_ID,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "unofficial-photon-v5-zeromat",
                            "context_length": 1048576,
                            "max_model_len": 1048576,
                            "meta": {"n_ctx_train": 1048576},
                        }
                    ],
                })
                return
            if path in ("/props", "/v1/props"):
                self._send_json({
                    "default_generation_settings": {
                        "n_ctx": 1048576,
                        "temperature": state.default_temperature,
                        "model": MODEL_ID,
                    },
                    "total_slots": 1,
                    "model_path": state.base_model_name,
                })
                return
            if path == "/version":
                self._send_json({"version": "photon-v5-zeromat"})
                return
            self._send_json({"error": f"Not found: {path}"}, code=404)

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as e:
                self._send_json({"error": f"Invalid JSON: {e}"}, code=400)
                return

            # Unlimited thinking: if caller omits max_tokens or sends null/0, allow full remaining n_ctx!
            raw_max = req.get("max_tokens")
            if raw_max is None:
                raw_max = req.get("max_completion_tokens")
            max_tokens: Optional[int] = int(raw_max) if (raw_max is not None and int(raw_max) > 0) else None

            raw_temp = req.get("temperature")
            temp = float(raw_temp) if raw_temp is not None else state.default_temperature
            req_min_p = float(req["min_p"]) if req.get("min_p") is not None else None
            req_top_p = float(req["top_p"]) if req.get("top_p") is not None else None
            req_top_k = int(req["top_k"]) if req.get("top_k") is not None else None
            stream = bool(req.get("stream", False))
            photon_mode = str(req.get("photon_mode") or "auto")
            snap_code = bool(req.get("snap_code_blocks", True))
            raw_seed = req.get("seed")
            req_seed: Optional[int] = int(raw_seed) if raw_seed is not None else None
            raw_roll_win = req.get("photon_roll_window")
            roll_window: Optional[int] = int(raw_roll_win) if (raw_roll_win is not None and int(raw_roll_win) > 0) else None

            raw_effort = req.get("thinking_effort")
            if raw_effort is not None:
                effort = float(raw_effort)
            elif req.get("reasoning_effort") is not None:
                re_val = req.get("reasoning_effort")
                if isinstance(re_val, (int, float)):
                    effort = float(re_val)
                else:
                    effort = EFFORT_MAP.get(str(re_val).lower().strip(), state.default_thinking_effort)
            else:
                effort = state.default_thinking_effort
            effort = max(0.0, min(0.99, effort))

            headers_sent = False
            try:
                if path == "/v1/chat/completions":
                    messages = req.get("messages", [])
                    tools = req.get("tools")
                    last_user_text = ""
                    for msg in reversed(messages):
                        if str(msg.get("role", "")).lower() == "user":
                            c = msg.get("content")
                            if c is None:
                                c = ""
                            if isinstance(c, list):
                                c = "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
                            last_user_text = str(c)
                            break

                    prompt_text, started_thinking = state.format_chat_prompt(
                        messages, thinking_effort=effort, tools=tools
                    )
                    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                    now = int(time.time())

                    if stream:
                        # True real-time token-by-token OpenAI SSE streaming (chunked HTTP/1.1)!
                        # Sends headers + initial role chunk immediately so Hermes never trips its 60s watchdog!
                        self.send_response(200)
                        self._send_cors()
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("X-Accel-Buffering", "no")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        headers_sent = True

                        def _write_sse_raw(sse_str: str) -> None:
                            try:
                                b = sse_str.encode("utf-8")
                                self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as exc:
                                raise _ClientDisconnected() from exc

                        def _emit_chunk(delta_obj: Dict[str, Any], finish: Optional[str] = None, extra: Optional[Dict] = None) -> None:
                            ev_obj: Dict[str, Any] = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": now,
                                "model": MODEL_ID,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": finish}],
                            }
                            if extra:
                                ev_obj.update(extra)
                            _write_sse_raw(f"data: {json.dumps(ev_obj)}\n\n")

                        # Emit initial role delta immediately so client knows stream is live during prefill!
                        try:
                            _emit_chunk({"role": "assistant"})
                        except _ClientDisconnected:
                            return

                        def _on_live_event(kind: str, val: Any) -> None:
                            if kind == "reasoning":
                                _emit_chunk({"reasoning_content": str(val)})
                            elif kind == "content":
                                _emit_chunk({"content": str(val)})
                            elif kind == "tool_call":
                                idx, tc = val
                                _emit_chunk({
                                    "tool_calls": [{
                                        "index": idx,
                                        "id": tc["id"],
                                        "type": "function",
                                        "function": tc["function"],
                                    }]
                                })

                        content, reasoning, tool_calls, m = state.run_generation(
                            prompt_text,
                            max_new_tokens=max_tokens,
                            temperature=temp,
                            photon_mode=photon_mode,
                            snap_code_blocks=snap_code,
                            thinking_effort=effort,
                            started_with_thinking=started_thinking,
                            last_user_text=last_user_text,
                            messages=messages,
                            tools=tools,
                            on_event=_on_live_event,
                            seed=req_seed,
                            photon_roll_window=roll_window,
                            min_p=req_min_p,
                            top_p=req_top_p,
                            top_k=req_top_k,
                        )
                        finish_reason = "tool_calls" if tool_calls else "stop"
                        usage_obj = {
                            "prompt_tokens": m.raw_input_tokens,
                            "completion_tokens": m.output_tokens,
                            "total_tokens": m.raw_input_tokens + m.output_tokens,
                        }
                        metrics_dict = {
                            "raw_input_tokens": m.raw_input_tokens,
                            "reconstructed_tokens": m.reconstructed_tokens,
                            "output_tokens": m.output_tokens,
                            "roll_hops": m.hops,
                            "compress_ms": round(m.compress_ms, 1),
                            "select_ms": round(m.select_ms, 1),
                            "base_prefill_ms": round(m.base_prefill_ms, 1),
                            "total_prefill_ms": round(m.total_prefill_ms, 1),
                            "effective_prefill_tok_s": round(m.effective_prefill_tok_s, 1),
                            "decode_tok_s": round(m.decode_tok_s, 1),
                            "acceptance_rate": round(m.acceptance_rate, 4),
                            "total_ms": round(m.total_ms, 1),
                            "used_direct_path": m.used_direct_path,
                            "cache_hit": m.cache_hit,
                            "temperature": temp,
                            "thinking_effort": effort,
                            "cuda_kv_mib": round(m.cuda_kv_mib, 2),
                            "sidecar_vram_mib": round(m.sidecar_vram_mib, 2),
                            **state.last_dual_phase,
                        }
                        try:
                            _emit_chunk({}, finish=finish_reason, extra={"usage": usage_obj, "photon_metrics": metrics_dict})
                            _write_sse_raw("data: [DONE]\n\n")
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except (_ClientDisconnected, BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                            pass
                        return

                    content, reasoning, tool_calls, m = state.run_generation(
                        prompt_text,
                        max_new_tokens=max_tokens,
                        temperature=temp,
                        photon_mode=photon_mode,
                        snap_code_blocks=snap_code,
                        thinking_effort=effort,
                        started_with_thinking=started_thinking,
                        last_user_text=last_user_text,
                        messages=messages,
                        tools=tools,
                        seed=req_seed,
                        photon_roll_window=roll_window,
                        min_p=req_min_p,
                        top_p=req_top_p,
                        top_k=req_top_k,
                    )
                    finish_reason = "tool_calls" if tool_calls else "stop"
                    usage_obj = {
                        "prompt_tokens": m.raw_input_tokens,
                        "completion_tokens": m.output_tokens,
                        "total_tokens": m.raw_input_tokens + m.output_tokens,
                    }
                    metrics_dict = {
                        "raw_input_tokens": m.raw_input_tokens,
                        "reconstructed_tokens": m.reconstructed_tokens,
                        "output_tokens": m.output_tokens,
                        "roll_hops": m.hops,
                        "compress_ms": round(m.compress_ms, 1),
                        "select_ms": round(m.select_ms, 1),
                        "base_prefill_ms": round(m.base_prefill_ms, 1),
                        "total_prefill_ms": round(m.total_prefill_ms, 1),
                        "effective_prefill_tok_s": round(m.effective_prefill_tok_s, 1),
                        "decode_tok_s": round(m.decode_tok_s, 1),
                        "acceptance_rate": round(m.acceptance_rate, 4),
                        "total_ms": round(m.total_ms, 1),
                        "used_direct_path": m.used_direct_path,
                        "cache_hit": m.cache_hit,
                        "temperature": temp,
                        "thinking_effort": effort,
                        "cuda_kv_mib": round(m.cuda_kv_mib, 2),
                        "sidecar_vram_mib": round(m.sidecar_vram_mib, 2),
                        **state.last_dual_phase,
                    }

                    msg_obj: Dict[str, Any] = {"role": "assistant", "content": content}
                    if reasoning:
                        msg_obj["reasoning_content"] = reasoning
                    if tool_calls:
                        msg_obj["tool_calls"] = tool_calls

                    self._send_json({
                        "id": cid,
                        "object": "chat.completion",
                        "created": now,
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                        "usage": usage_obj,
                        "photon_metrics": metrics_dict,
                    })
                    return

                if path == "/v1/completions":
                    prompt_text = str(req.get("prompt", ""))
                    content, _, _, m = state.run_generation(
                        prompt_text,
                        max_new_tokens=max_tokens,
                        temperature=temp,
                        photon_mode=photon_mode,
                        snap_code_blocks=snap_code,
                        thinking_effort=effort,
                        started_with_thinking=False,
                        raw_completion=True,
                    )
                    self._send_json({
                        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": MODEL_ID,
                        "choices": [{"index": 0, "text": content, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": m.raw_input_tokens,
                            "completion_tokens": m.output_tokens,
                            "total_tokens": m.raw_input_tokens + m.output_tokens,
                        },
                        "photon_metrics": {
                            "decode_tok_s": round(m.decode_tok_s, 1),
                            "total_prefill_ms": round(m.total_prefill_ms, 1),
                            "effective_prefill_tok_s": round(m.effective_prefill_tok_s, 1),
                            "acceptance_rate": round(m.acceptance_rate, 4),
                            "used_direct_path": m.used_direct_path,
                            "cache_hit": m.cache_hit,
                        },
                    })
                    return

                self._send_json({"error": f"Unknown endpoint: {path}"}, code=404)
            except Exception as exc:
                traceback.print_exc()
                if not headers_sent:
                    self._send_json({"error": {"message": str(exc), "type": "server_error"}}, code=500)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="PHOTON v5 Hyper-ZeroMat OpenAI-Compatible Agentic Coding API + Web Chat Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--engine", default="v5", choices=["v5", "v4"], help="v5 (in-process Zero-Mat Triton-FP8 + DSpark-7, 2K-2.85K+ tok/s) or v4 (llama-server fallback)")
    parser.add_argument("--verifier", default="fp8", choices=["fp8", "bf16"], help="PHOTON v5 Zero-Mat Triton lm_head verifier precision (fp8=406 TFLOPS & lowest VRAM; bf16=100%% exact)")
    parser.add_argument("--n-rs-seq", type=int, default=512, help="PHOTON v5 recurrent-state snapshot ring depth for 0 ms rollback")
    parser.add_argument("--override-experts", type=int, default=0, help="0=100%% lossless full K=8 (default); 6=experimental PROTO-A MoE K=6")
    parser.add_argument("--spec-patch", action=argparse.BooleanOptionalAction, default=True, help="Enable 100%% bit-exact lossless SpecPatch-v2 speculative shadow drafter")
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL, help="Path to Inkling-2-Mini GGUF (or set PHOTON_BASE_MODEL)")
    parser.add_argument("--sidecar", default=DEFAULT_SIDECAR, help="Path to inkling2_mini.photon.gguf (or set PHOTON_SIDECAR)")
    parser.add_argument("--draft", default=DEFAULT_DRAFT, help="Optional DSpark draft GGUF (or set PHOTON_DRAFT_MODEL)")
    parser.add_argument("--llama-bin-dir", default=DEFAULT_LLAMA_BIN_DIR, help="Directory containing llama.cpp b13030 DLLs/binaries (or set PHOTON_LLAMA_BIN_DIR)")
    parser.add_argument("--n-ctx", type=int, default=65536)
    parser.add_argument("--n-ubatch", type=int, default=2048, help="Physical ubatch size (2048 verifies M=2047 mega-drafts in 1 CUDA pass for 2K-2.85K+ tok/s!)")
    parser.add_argument("--spec-draft-n-ubatch", type=int, default=1024, help="Draft context ubatch size for 1-pass DSpark KV sync")
    parser.add_argument("--direct-threshold", type=int, default=24576, help="Lossless direct threshold before PHOTON Epoch compaction (lean n_past boosts decode)")
    parser.add_argument("--budget", type=int, default=14336, help="PHOTON Epoch compacted base budget")
    parser.add_argument("--kv-type", default="f16", choices=["f16", "q8_0", "q5_0", "q4_0"])
    parser.add_argument("--default-temp", type=float, default=1.0)
    parser.add_argument("--default-effort", type=float, default=0.99)
    parser.add_argument("--max-output-ceiling", type=int, default=1_048_576)
    parser.add_argument("--spec-type", default="auto", help="v4 fallback spec-type: auto | ngram-simple | ngram-simple,draft-dspark | none")
    parser.add_argument("--spec-n-max", type=int, default=7, help="DSpark neural draft length (7=full block_size=8 for v5; 5 for v4)")
    parser.add_argument("--dspark-temp-n-draft", type=int, default=7, help="DSpark neural draft length during creative temp > 0 thinking (v5)")
    parser.add_argument("--spec-p-min", type=float, default=0.0)
    parser.add_argument("--spec-draft-sampling", default="greedy", choices=["greedy", "probabilistic"])
    parser.add_argument("--spec-ngram-match", type=int, default=16)
    parser.add_argument("--spec-ngram-max", type=int, default=512)
    parser.add_argument("--backend-sampling", action="store_true", default=False, help="Enable experimental llama.cpp GPU backend sampling (-bs, v4 only)")
    parser.add_argument("--dual-phase-coding", action=argparse.BooleanOptionalAction, default=True, help="Think at user temp -> ~10ms KV-cached shift to coding_temp for 2K-2.85K+ tok/s code/tool emission")
    parser.add_argument("--coding-temp", type=float, default=0.0, help="Phase-2 code/tool emission temperature for Dual-Phase Coding Gear")
    parser.add_argument("--json-tool-mirror", action=argparse.BooleanOptionalAction, default=True, help="JSON-normalize raw multi-line tool dumps when write_file/edit_file tools are declared")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        parser.error(
            f"Base GGUF model not found: {args.model}\n"
            f"Pass --model /path/to/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf or set PHOTON_BASE_MODEL."
        )
    if not os.path.exists(args.sidecar):
        parser.error(
            f"PHOTON sidecar GGUF not found: {args.sidecar}\n"
            f"Download via: huggingface-cli download Tdamre/Photon-Unofficial-Inkling-2-Mini inkling2_mini.photon.gguf --local-dir weights"
        )

    spec_slot_ok = False
    if args.engine == "v5":
        print("Booting PHOTON v5 Hyper-ZeroMat Engine on RTX 4090...", flush=True)
        v5_kwargs: Dict[str, Any] = dict(
            base_model_path=args.model,
            sidecar_gguf_path=args.sidecar,
            draft_model_path=args.draft if os.path.exists(args.draft) else None,
            n_ctx=args.n_ctx,
            n_ubatch=args.n_ubatch,
            kv_type=args.kv_type if args.kv_type in ("f16", "q8_0", "q4_0") else "f16",
            verifier_mode=args.verifier,
            override_experts=args.override_experts,
            n_rs_seq=args.n_rs_seq,
            dspark_n_draft=args.spec_n_max,
            dspark_temp_n_draft=args.dspark_temp_n_draft,
            use_spec_patch=args.spec_patch,
            table_dtype="int4",
            sidecar_half=True,
            target_reconstructed_budget=args.budget,
        )
        if args.llama_bin_dir:
            v5_kwargs["llama_bin_dir"] = args.llama_bin_dir
        eng: Any = PhotonV5ServerEngine(**v5_kwargs)
        eng.direct_threshold = min(args.direct_threshold, args.n_ctx - 8192)
        eng.generate(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>Say OK.<|end_message|><|message_model|><|content_text|>",
            max_new_tokens=8,
            temp=0.0,
        )
        spec_slot_ok = True
        banner_title = "PHOTON v5 HYPER-ZEROMAT SERVER READY!"
        free_b, tot_b = torch.cuda.mem_get_info()
        used_mib = (tot_b - free_b) / (1024.0 * 1024.0)
        spec_desc = (
            f"{eng.spec_type} (M<=2047 Triton-{args.verifier.upper()}, n_rs_seq={args.n_rs_seq}, "
            f"DSpark n={eng.dspark_n_draft}, VRAM={used_mib:.0f}/{tot_b/(1024*1024):.0f} MiB)"
        )
    else:
        if args.spec_type == "auto":
            chosen_spec = "ngram-simple,draft-dspark" if os.path.exists(args.draft) else "ngram-simple"
        else:
            chosen_spec = args.spec_type

        print("Booting PHOTON v4 Hyper Engine on RTX 4090...", flush=True)
        eng_kwargs: Dict[str, Any] = dict(
            base_model_path=args.model,
            sidecar_gguf_path=args.sidecar,
            draft_model_path=args.draft if (os.path.exists(args.draft) and "draft-" in chosen_spec) else None,
            spec_type=chosen_spec,
            spec_draft_n_max=min(5, args.spec_n_max),
            spec_draft_p_min=args.spec_p_min,
            spec_draft_sampling=args.spec_draft_sampling if "draft-" in chosen_spec else None,
            spec_draft_n_ubatch=args.spec_draft_n_ubatch if "draft-" in chosen_spec else None,
            backend_sampling=args.backend_sampling,
            spec_ngram_n=args.spec_ngram_match,
            spec_ngram_m=args.spec_ngram_max,
            n_ctx=args.n_ctx,
            n_batch=max(2048, args.n_ubatch),
            n_ubatch=min(1024, args.n_ubatch),
            flash_attn=True,
            swa_full=False,
            kv_type_k=args.kv_type,
            kv_type_v=args.kv_type,
            table_dtype="int4",
            sidecar_half=True,
            target_reconstructed_budget=args.budget,
        )
        if args.llama_bin_dir:
            eng_kwargs["llama_bin_dir"] = args.llama_bin_dir
        eng = PhotonSpeculativeEngine(**eng_kwargs)
        eng.direct_threshold = min(args.direct_threshold, args.n_ctx - 8192)
        eng.generate(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>Say OK.<|end_message|><|message_model|><|content_text|>",
            max_new_tokens=8,
            temp=0.0,
        )
        try:
            conn_s = http.client.HTTPConnection("127.0.0.1", eng.port, timeout=5.0)
            conn_s.request("GET", "/slots")
            rs = conn_s.getresponse()
            slots_data = json.loads(rs.read().decode("utf-8", errors="replace"))
            if slots_data and isinstance(slots_data, list):
                spec_slot_ok = bool(slots_data[0].get("speculative", False))
            conn_s.close()
        except Exception:
            pass
        banner_title = "PHOTON v4 HYPER SERVER READY!"
        spec_desc = (
            f"{eng.spec_type} (n={args.spec_ngram_match}/m={args.spec_ngram_max} -> DSpark n={min(5, args.spec_n_max)}, p_min={args.spec_p_min}, {args.spec_draft_sampling}, ub={min(1024, args.n_ubatch)}/{args.spec_draft_n_ubatch}, active={spec_slot_ok})"
            if "draft-" in eng.spec_type
            else f"{eng.spec_type} (n={args.spec_ngram_match}/m={args.spec_ngram_max}, ub={min(1024, args.n_ubatch)}, active={spec_slot_ok})"
        )

    state = PhotonApogeeServerState(
        eng,
        os.path.basename(args.model),
        default_temperature=args.default_temp,
        default_thinking_effort=args.default_effort,
        max_output_ceiling=args.max_output_ceiling,
        dual_phase_coding=args.dual_phase_coding,
        coding_temp=args.coding_temp,
        json_tool_mirror=args.json_tool_mirror,
    )
    state.speculative_active = spec_slot_ok
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"\n============================================================\n"
        f"  {banner_title}\n"
        f"  Web Chat UI : http://{args.host}:{args.port}/\n"
        f"  OpenAI API  : http://{args.host}:{args.port}/v1\n"
        f"  Health Check: http://{args.host}:{args.port}/health\n"
        f"  Model       : {os.path.basename(args.model)} (99.2% ret.)\n"
        f"  Speculation : {spec_desc}\n"
        f"  Coding Gear : dual_phase={args.dual_phase_coding} (code_temp={args.coding_temp}), json_tool_mirror={args.json_tool_mirror}\n"
        f"  Sidecar     : {eng.sidecar_vram_mib:.2f} MiB (INT4 folded + Multi-Anchor L2)\n"
        f"  Fixed KV    : {eng.cuda_kv_mib:.1f} MiB ({args.kv_type}, n_ctx={args.n_ctx})\n"
        f"  Direct Loss : <= {eng.direct_threshold} tok (cache_prompt=True); PHOTON budget={args.budget}\n"
        f"  Rolling Out : PHOTON Rolling-Thought Continuation up to {args.max_output_ceiling:,} tok (1M)!\n"
        f"  Defaults    : temp={args.default_temp}, thinking={args.default_effort}\n"
        f"============================================================\n",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        eng.close()


if __name__ == "__main__":
    main()
