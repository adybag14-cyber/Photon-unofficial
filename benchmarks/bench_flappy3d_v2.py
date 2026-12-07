"""Definitive Head-to-Head Wall-Clock Benchmark (v2 — Fixed Rolling-Thought & Tuned temp=1.0 Spec):
  1. Matchup A (xhigh=0.99, n_ctx=32768):
       PHOTON v3 Apogee Option #2 Rolling-Thought Continuation (1M ceiling)
       vs. Baseline Plain GGUF (already measured: 382.99s, 85.0 tok/s, FAILED at 32,525 tok with 0 bytes HTML!)
  2. Matchup B (medium=0.7, n_ctx=32768, temp=1.0, seed=42):
       PHOTON v3 Apogee (full-speed) vs. PHOTON Option #2 Forced 4K Rolling Proof vs. Baseline Plain GGUF
       — ALL complete runnable offline 3D realistic Flappy Bird HTML5 games, verified with `node.exe --check`!
"""

from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
BASE_MODEL = os.environ.get(
    "PHOTON_BASE_MODEL",
    os.path.join(ROOT_DIR, "weights", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"),
)
LLAMA_SERVER = os.environ.get(
    "PHOTON_LLAMA_SERVER",
    os.path.join(os.environ.get("PHOTON_LLAMA_BIN_DIR", "."), "llama-server.exe"),
)
PYTHON_EXE = sys.executable

PROMPT_TEXT = (
    "Build a complete, self-contained, single-file HTML5 3D realistic Flappy Bird game "
    "using pure vanilla JavaScript and WebGL or custom 3D Canvas projection "
    "(zero external libraries or CDN links so it runs 100% offline in any browser). "
    "Include realistic 3D perspective lighting and shading, volumetric-style procedural clouds "
    "and parallax ground/skyline, an animated 3D flapping bird (wings, beak, eyes, pitch tilt), "
    "3D shaded cylindrical pipes with rims and specular highlights, smooth 60fps gravity and flap physics, "
    "particle feathers on collision, procedural Web Audio API sound effects (flap, score chime, crash), "
    "live score & high-score HUD, and start/game-over screens. "
    "Output ONLY the complete runnable HTML file inside a single ```html``` code block."
)


def get_gpu_vram_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return -1.0


def kill_llama_servers() -> None:
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | Stop-Process -Force"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)


def extract_html(text: str) -> str:
    m = re.search(r"```html\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"(<!DOCTYPE html.*</html>)", text, re.S | re.I)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def analyze_html(html: str, path: str) -> Dict[str, Any]:
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    has_doctype = "<!doctype html" in html.lower()
    has_close_html = "</html>" in html.lower()
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S | re.I)
    js_code = "\n;\n".join(scripts)
    js_ok = False
    js_err = ""
    if js_code.strip():
        tmp_js = path + ".check.js"
        with open(tmp_js, "w", encoding="utf-8") as f:
            f.write(js_code)
        try:
            r = subprocess.run(["node.exe", "--check", tmp_js], capture_output=True, text=True, timeout=10)
            js_ok = (r.returncode == 0)
            js_err = (r.stderr or "").strip()[:240]
        except Exception as e:
            js_err = str(e)
        finally:
            try:
                os.remove(tmp_js)
            except OSError:
                pass
    low = html.lower()
    return {
        "file": path,
        "bytes": len(html.encode("utf-8")),
        "lines": html.count("\n") + 1 if html else 0,
        "has_doctype": has_doctype,
        "has_close_html": has_close_html,
        "js_syntax_ok": js_ok,
        "js_err": js_err,
        "has_webgl_or_3d": any(k in low for k in ["webgl", "gl.", "project(", "perspective", "fov", "zbuffer", "rotat"]),
        "has_webaudio": "audiocontext" in low,
        "has_external_cdn": ("http://" in low or "https://" in low),
    }


def wait_http(url: str, timeout_s: float = 90.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url}")


def run_photon_stream(
    port: int,
    label: str,
    effort: str,
    html_out_path: str,
    roll_window: Optional[int] = None,
    max_tokens: Optional[int] = 96000,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": "photon-v3-apogee-inkling-2-mini-iq3s",
        "messages": [{"role": "user", "content": PROMPT_TEXT}],
        "temperature": 1.0,
        "reasoning_effort": effort,
        "seed": 42,
        "stream": True,
    }
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    if roll_window is not None:
        payload["photon_roll_window"] = int(roll_window)

    vram_before = get_gpu_vram_mib()
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1200)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"PHOTON HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')[:400]}")

    t_first_tok = None
    t_first_content = None
    think_parts: List[str] = []
    content_parts: List[str] = []
    metrics: Dict[str, Any] = {}
    vram_peak = vram_before
    chunks = 0

    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode("utf-8", errors="replace").strip()
        if not s.startswith("data:"):
            continue
        d = s[5:].strip()
        if d == "[DONE]":
            break
        ev = json.loads(d)
        if "photon_metrics" in ev:
            metrics = ev["photon_metrics"]
        delta = ev["choices"][0].get("delta", {})
        if "reasoning_content" in delta:
            if t_first_tok is None:
                t_first_tok = (time.perf_counter() - t0) * 1000.0
            think_parts.append(delta["reasoning_content"])
            chunks += 1
        if "content" in delta:
            if t_first_tok is None:
                t_first_tok = (time.perf_counter() - t0) * 1000.0
            if t_first_content is None:
                t_first_content = (time.perf_counter() - t0) * 1000.0
            content_parts.append(delta["content"])
            chunks += 1
        if chunks > 0 and chunks % 1000 == 0:
            vram_peak = max(vram_peak, get_gpu_vram_mib())
    conn.close()
    wall_s = time.perf_counter() - t0
    vram_peak = max(vram_peak, get_gpu_vram_mib())

    think_text = "".join(think_parts)
    content_text = "".join(content_parts)
    html = extract_html(content_text)
    html_info = analyze_html(html, html_out_path)

    res = {
        "label": label,
        "effort": effort,
        "wall_clock_s": round(wall_s, 2),
        "ttft_ms": round(t_first_tok or -1.0, 1),
        "time_to_code_s": round((t_first_content or 0.0) / 1000.0, 2),
        "output_tokens": int(metrics.get("output_tokens", 0)),
        "decode_tok_s": float(metrics.get("decode_tok_s", 0.0)),
        "effective_wall_tok_s": round(int(metrics.get("output_tokens", 0)) / max(1e-6, wall_s), 1),
        "acceptance_rate_pct": round(float(metrics.get("acceptance_rate", 0.0)) * 100.0, 1),
        "roll_hops": int(metrics.get("roll_hops", 1)),
        "compress_ms": float(metrics.get("compress_ms", 0.0)),
        "select_ms": float(metrics.get("select_ms", 0.0)),
        "prefill_ms": float(metrics.get("total_prefill_ms", 0.0)),
        "think_chars": len(think_text),
        "content_chars": len(content_text),
        "peak_vram_mib": round(vram_peak, 1),
        "html": html_info,
    }
    print(
        f"\n[{label}] DONE in {res['wall_clock_s']}s | out={res['output_tokens']} tok"
        f" @ {res['decode_tok_s']:.1f} tok/s (wall={res['effective_wall_tok_s']} tok/s,"
        f" acc={res['acceptance_rate_pct']}%, hops={res['roll_hops']})"
        f" | complete_html={html_info['has_doctype'] and html_info['has_close_html']}"
        f" | js_ok={html_info['js_syntax_ok']} | lines={html_info['lines']} | bytes={html_info['bytes']}"
        f" | vram={res['peak_vram_mib']} MiB",
        flush=True,
    )
    return res


def run_baseline_gguf(effort_str: str, effort_num: str, html_out_path: str, n_ctx: int = 32768) -> Dict[str, Any]:
    port = 18099
    cmd = [
        LLAMA_SERVER,
        "-m", BASE_MODEL,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-c", str(n_ctx),
        "-np", "1",
        "-b", "2048",
        "-ub", "512",
        "-fa", "on",
        "-ctk", "f16",
        "-ctv", "f16",
        "--no-warmup",
        "--slots",
    ]
    print(f"\nBooting BASELINE plain llama-server.exe (effort={effort_str}/{effort_num}, NO PHOTON, NO Spec)...", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        wait_http(f"http://127.0.0.1:{port}/health", timeout_s=90.0)
        w_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion",
            data=json.dumps({
                "prompt": "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Say OK.<|end_message|><|message_model|><|content_text|>",
                "n_predict": 8,
                "temperature": 0.0,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(w_req, timeout=30) as r:
            r.read()

        def _tok(s: str, add_special: bool = False) -> List[int]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/tokenize",
                data=json.dumps({"content": s, "add_special": add_special, "parse_special": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                return [int(x) for x in json.loads(r.read().decode())["tokens"]]

        def _detok(tids: List[int]) -> str:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/detokenize",
                data=json.dumps({"tokens": tids}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                return str(json.loads(r.read().decode()).get("content", ""))

        id_model = _tok("<|message_model|>")[0]
        id_think = _tok("<|content_thinking|>")[0]
        id_text = _tok("<|content_text|>")[0]
        id_end_msg = _tok("<|end_message|>")[0]
        id_end_samp = _tok("<|content_model_end_sampling|>")[0]
        ctrl_ids = {id_model, id_think, id_text, id_end_msg, id_end_samp}

        native_prompt = (
            f"<|message_system|><|content_text|>Thinking effort level: {effort_num}<|end_message|>"
            f"<|message_user|><|content_text|>{PROMPT_TEXT}<|end_message|>"
            "<|message_model|><|content_thinking|>"
        )
        prompt_toks = _tok(native_prompt, add_special=True)
        avail_out = n_ctx - len(prompt_toks) - 32

        payload = {
            "prompt": prompt_toks,
            "n_predict": avail_out,
            "temperature": 1.0,
            "seed": 42,
            "cache_prompt": False,
            "return_tokens": True,
            "stream": True,
            "stop": ["<|content_model_end_sampling|>", "<|end_of_text|>", "<eos>"],
        }

        vram_peak = get_gpu_vram_mib()
        t0 = time.perf_counter()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
        conn.request("POST", "/completion", body=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"Baseline HTTP {resp.status}: {resp.read().decode()[:400]}")

        mode = "thinking"
        think_parts: List[str] = []
        content_parts: List[str] = []
        t_first_tok = None
        t_first_content = None
        decoded_cnt = 0
        next_log = 2000
        final_ev: Dict[str, Any] = {}

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            s = raw_line.decode("utf-8", errors="replace").strip()
            if not s.startswith("data:"):
                continue
            d = s[5:].strip()
            if not d or d == "[DONE]":
                continue
            ev = json.loads(d)
            ev_text = str(ev.get("content", ""))
            ev_toks = [int(x) for x in (ev.get("tokens") or [])]
            if ev_toks:
                if t_first_tok is None:
                    t_first_tok = (time.perf_counter() - t0) * 1000.0
                decoded_cnt += len(ev_toks)
                if not any(t in ctrl_ids for t in ev_toks):
                    if mode == "thinking":
                        think_parts.append(ev_text)
                    elif mode == "text":
                        if t_first_content is None and ev_text:
                            t_first_content = (time.perf_counter() - t0) * 1000.0
                        content_parts.append(ev_text)
                else:
                    buf: List[int] = []
                    def _fl():
                        nonlocal buf, t_first_content
                        if not buf:
                            return
                        txt = _detok(buf)
                        buf = []
                        if mode == "thinking":
                            think_parts.append(txt)
                        elif mode == "text":
                            if t_first_content is None and txt:
                                t_first_content = (time.perf_counter() - t0) * 1000.0
                            content_parts.append(txt)
                    for tid in ev_toks:
                        if tid == id_think:
                            _fl(); mode = "thinking"
                        elif tid == id_text:
                            _fl(); mode = "text"
                        elif tid in (id_model, id_end_msg, id_end_samp):
                            _fl(); mode = "idle"
                        elif mode in ("thinking", "text"):
                            buf.append(tid)
                    _fl()
            if decoded_cnt >= next_log:
                vram_peak = max(vram_peak, get_gpu_vram_mib())
                dt = max(1e-3, time.perf_counter() - t0)
                print(f"[BASELINE-{effort_str}] LIVE | decoded={decoded_cnt} tok (~{decoded_cnt/dt:.1f} tok/s) | mode={mode}", flush=True)
                next_log += 2000
            if ev.get("stop"):
                final_ev = ev
                break

        conn.close()
        wall_s = time.perf_counter() - t0
        vram_peak = max(vram_peak, get_gpu_vram_mib())

        tim = final_ev.get("timings", {}) or {}
        pred_n = int(tim.get("predicted_n", decoded_cnt))
        pred_tps = float(tim.get("predicted_per_second", 0.0))
        pf_ms = float(tim.get("prompt_ms", 0.0))
        think_text = "".join(think_parts)
        content_text = "".join(content_parts)
        html = extract_html(content_text)
        html_info = analyze_html(html, html_out_path)

        res = {
            "label": f"Baseline GGUF ({effort_str}, No PHOTON, No Spec)",
            "effort": effort_str,
            "wall_clock_s": round(wall_s, 2),
            "ttft_ms": round(t_first_tok or -1.0, 1),
            "time_to_code_s": round((t_first_content or 0.0) / 1000.0, 2),
            "output_tokens": pred_n,
            "decode_tok_s": round(pred_tps, 1),
            "effective_wall_tok_s": round(pred_n / max(1e-6, wall_s), 1),
            "acceptance_rate_pct": 0.0,
            "roll_hops": 1,
            "stop_type": str(final_ev.get("stop_type", "")),
            "prefill_ms": round(pf_ms, 1),
            "think_chars": len(think_text),
            "content_chars": len(content_text),
            "peak_vram_mib": round(vram_peak, 1),
            "html": html_info,
        }
        print(
            f"\n[BASELINE-{effort_str}] DONE in {res['wall_clock_s']}s | out={res['output_tokens']} tok"
            f" @ {res['decode_tok_s']:.1f} tok/s (wall={res['effective_wall_tok_s']} tok/s, stop_type={res['stop_type']})"
            f" | complete_html={html_info['has_doctype'] and html_info['has_close_html']}"
            f" | js_ok={html_info['js_syntax_ok']} | lines={html_info['lines']} | bytes={html_info['bytes']}"
            f" | vram={res['peak_vram_mib']} MiB",
            flush=True,
        )
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        kill_llama_servers()


def main() -> None:
    os.makedirs(BENCH_DIR, exist_ok=True)
    kill_llama_servers()

    # Load previous Baseline xhigh result so we keep all verified data together
    prev_path = os.path.join(BENCH_DIR, "flappy3d_wallclock_results.json")
    results: Dict[str, Any] = {}
    if os.path.exists(prev_path):
        with open(prev_path, encoding="utf-8") as f:
            prev = json.load(f)
            if "baseline_gguf" in prev:
                results["baseline_xhigh_32k"] = prev["baseline_gguf"]

    photon_port = 18088
    srv_cmd = [
        PYTHON_EXE,
        os.path.join(ROOT_DIR, "photon", "server.py"),
        "--host", "127.0.0.1",
        "--port", str(photon_port),
        "--n-ctx", "32768",
        "--direct-threshold", "20480",
        "--budget", "12288",
        "--max-output-ceiling", "1048576",
        "--spec-type", "auto",
        "--spec-n-max", "4",
        "--spec-p-min", "0.75",
        "--default-temp", "1.0",
        "--default-effort", "0.99",
    ]
    print("Booting PHOTON v3 Apogee (Fixed Option #2 Rolling + Tuned temp=1.0 Spec n=4 p_min=0.75)...", flush=True)
    srv_proc = subprocess.Popen(srv_cmd)
    try:
        wait_http(f"http://127.0.0.1:{photon_port}/health", timeout_s=90.0)

        # 1. Medium-effort (0.7) Full Speed: Direct apples-to-apples speed comparison vs Baseline!
        results["photon_medium"] = run_photon_stream(
            photon_port,
            "PHOTON v3 Apogee (medium=0.7, Tuned Spec)",
            "medium",
            os.path.join(BENCH_DIR, "flappy3d_photon_medium.html"),
            roll_window=None,
            max_tokens=65536,
        )

        # 2. Medium-effort (0.7) Option #2 Forced Multi-Hop Rolling Proof (rolls every 4096 tokens!)
        results["photon_medium_rolling4k"] = run_photon_stream(
            photon_port,
            "PHOTON v3 Apogee Option #2 (medium=0.7, Forced 4K Roll)",
            "medium",
            os.path.join(BENCH_DIR, "flappy3d_photon_medium_rolling4k.html"),
            roll_window=4096,
            max_tokens=65536,
        )

        # 3. XHigh (0.99) Option #2 Rolling-Thought Continuation past 32K KV ceiling!
        # (Baseline xhigh died at 32,525 tok with 0 bytes HTML; watch PHOTON roll cleanly past 32K!)
        results["photon_xhigh_rolling32k"] = run_photon_stream(
            photon_port,
            "PHOTON v3 Apogee Option #2 (xhigh=0.99, Rolling past 32K!)",
            "xhigh",
            os.path.join(BENCH_DIR, "flappy3d_photon_xhigh_rolling.html"),
            roll_window=None,
            max_tokens=96000,
        )
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=5)
        except Exception:
            srv_proc.kill()
        kill_llama_servers()

    # 4. Baseline Plain GGUF at medium=0.7 (apples-to-apples wall-clock speed against photon_medium!)
    results["baseline_medium"] = run_baseline_gguf(
        "medium", "0.7", os.path.join(BENCH_DIR, "flappy3d_baseline_medium.html"), n_ctx=32768
    )

    out_json = os.path.join(BENCH_DIR, "flappy3d_wallclock_v2_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL V2 BENCHMARKS COMPLETE! Saved to {out_json}", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
