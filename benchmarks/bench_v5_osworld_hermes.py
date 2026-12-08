"""PHOTON v5 Hyper-ZeroMat Offline OSWorld Multi-Turn Agent Benchmark via Live Hermes Agent CLI.

Executes REAL official OSWorld (`xlang-ai/OSWorld/evaluation_examples/examples/os/`) tasks + a multi-turn
`hermes --resume` debugging/editing session + the 15K+bg-title KV-integrity & anti-loop regression test
THROUGH the actual installed Hermes Agent (`hermes.exe`) talking to live PHOTON v5 (`http://127.0.0.1:8088/v1`)!
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Tuple

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
HERMES_HOME = r"C:\Users\adyba\AppData\Local\hermes"
HERMES_EXE = os.path.join(HERMES_HOME, "bin", "hermes.exe")


def _find_hermes_python() -> str:
    import glob
    pm_cands = sorted(
        glob.glob(os.path.join(HERMES_HOME, "installs", "*", "environments", "*", "venv", "Scripts", "python.exe")),
        key=os.path.getmtime,
        reverse=True,
    )
    if pm_cands:
        return pm_cands[0]
    return os.path.join(HERMES_HOME, "hermes-agent", "venv", "Scripts", "python.exe")


HERMES_VENV_PY = _find_hermes_python()
WARM_WORKER_PY = os.path.join(BENCH_DIR, "hermes_warm_worker.py")
BASE_URL = "http://127.0.0.1:8088"
MODEL_ID = "photon-v5-zeromat-inkling-2-mini-iq3s"


class _WarmHermesClient:
    """Manages a single persistent real Hermes `AIAgent` subprocess across OSWorld tasks."""

    def __init__(self, reasoning: str = "medium", max_turns: int = 10, temp: Optional[float] = None) -> None:
        env = dict(os.environ)
        env["HERMES_HOME"] = HERMES_HOME
        env["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
        env["PYTHONUTF8"] = "1"
        cmd = [HERMES_VENV_PY, WARM_WORKER_PY, "--reasoning", reasoning, "--max-turns", str(max_turns)]
        if temp is not None:
            cmd += ["--temp", str(temp)]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            raise RuntimeError("Warm Hermes worker exited before becoming ready")
        info = json.loads(ready_line)
        self.boot_s = float(info.get("boot_s", 0.0))

    def call(
        self,
        prompt: str,
        cwd: str,
        max_turns: int = 10,
        resume_session: Optional[str] = None,
    ) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req = {
            "prompt": prompt,
            "cwd": cwd,
            "max_turns": max_turns,
            "resume_session": resume_session,
        }
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Warm Hermes worker died mid-task")
        return json.loads(line)

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


_ACTIVE_MODE = "cold-stock"
_WARM_CLIENT: Optional[_WarmHermesClient] = None


def call_hermes(
    prompt: str,
    cwd: str,
    reasoning: str = "medium",
    max_turns: int = 10,
    resume_session: Optional[str] = None,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    if _ACTIVE_MODE == "warm-hermes" and _WARM_CLIENT is not None:
        return _WARM_CLIENT.call(prompt=prompt, cwd=cwd, max_turns=max_turns, resume_session=resume_session)

    env = dict(os.environ)
    env["HERMES_HOME"] = HERMES_HOME
    env["PYTHONUTF8"] = "1"
    if _ACTIVE_MODE == "cold-fast":
        env["HERMES_DISABLE_LAZY_INSTALLS"] = "1"

    cmd = [
        HERMES_EXE,
        "chat",
        "--oneshot",
        "--yolo",
        "--reasoning",
        reasoning,
        "--max-turns",
        str(max_turns),
        "--in",
        cwd,
    ]
    if _ACTIVE_MODE == "cold-fast":
        cmd.append("-Q")
    if resume_session:
        cmd += ["--resume", resume_session]
    cmd += ["-q", prompt]

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        rc = proc.returncode
        stdout_s = proc.stdout or ""
        stderr_s = proc.stderr or ""
        out = stdout_s + ("\n" + stderr_s if stderr_s else "")
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        rc = -1
        stdout_s = exc.stdout or ""
        stderr_s = exc.stderr or ""
        out = stdout_s + "\n[TIMEOUT]"
        timed_out = True
    wall_s = round(time.perf_counter() - t0, 2)

    m_sess = re.search(r"(?:Session|session_id):\s+([A-Za-z0-9_\-]+)", out)
    sess_id = m_sess.group(1) if m_sess else None
    m_msgs = re.search(r"Messages:\s+(\d+)\s+\(([^)]+)\)", out)
    msg_summary = m_msgs.group(0) if m_msgs else ""

    # Extract final Hermes reply block cleanly for both rich (`☤ Hermes`) and `-Q` quiet stdout
    if _ACTIVE_MODE == "cold-fast" and stdout_s.strip():
        reply = stdout_s.strip()
    else:
        reply = out
        marker = "☤ Hermes"
        if marker in out:
            tail = out.split(marker)[-1]
            if "────" in tail:
                tail = tail.split("────")[0]
            reply = tail.strip()

    # Check for degenerate word loops in final reply
    words = re.findall(r"\b[A-Za-z]{3,}\b", reply.lower())
    max_consec_word = 1
    cur = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            cur += 1
            if cur > max_consec_word:
                max_consec_word = cur
        else:
            cur = 1

    return {
        "rc": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "session_id": sess_id,
        "messages": msg_summary,
        "reply": reply[:1200],
        "max_consec_word": max_consec_word,
        "loop_detected": max_consec_word >= 12,
    }


def _stream_direct_api(payload: Dict[str, Any], timeout: float = 90.0) -> Dict[str, Any]:
    body = json.dumps({**payload, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    r_parts: List[str] = []
    c_parts: List[str] = []
    metrics: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            ev = json.loads(ds)
            if "photon_metrics" in ev:
                metrics = ev["photon_metrics"]
            ch = (ev.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content"):
                r_parts.append(str(delta["reasoning_content"]))
            if delta.get("content"):
                c_parts.append(str(delta["content"]))
    return {
        "reasoning": "".join(r_parts),
        "content": "".join(c_parts),
        "metrics": metrics,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_kv_title_interleave_regression() -> Dict[str, Any]:
    """Reproduces the EXACT user-screenshot bug: 15K chat -> 288-tok title gen -> 15K chat ('are you ready') -> xhigh query."""
    pad_block = "\n".join(
        f"Rule {i:04d}: Always verify tool outputs and workspace paths before finalizing any task."
        for i in range(620)
    )
    sys_msg = {"role": "system", "content": "You are Hermes, a helpful local AI assistant.\n\n" + pad_block}

    # Turn 1: ~14K chat
    m1 = [sys_msg, {"role": "user", "content": "hello"}]
    r1 = _stream_direct_api({"model": MODEL_ID, "messages": m1, "temperature": 1.0, "reasoning_effort": "medium", "max_tokens": 512})

    # Interleaved Background Title Request (288 tok — previously left stale ckpt_toks!)
    m_title = [
        {"role": "system", "content": 'Generate a short JSON title like {"title": "..."} for the conversation.'},
        {"role": "user", "content": "User said: hello\nAssistant replied: " + r1["content"][:120]},
    ]
    r_title = _stream_direct_api({"model": MODEL_ID, "messages": m_title, "temperature": 0.0, "reasoning_effort": "none", "max_tokens": 64})

    # Turn 2: Back to 14K chat — MUST answer "are you ready" cleanly, NEVER echo {"title": ...}!
    m2 = m1 + [
        {"role": "assistant", "content": r1["content"]},
        {"role": "user", "content": "are you ready"},
    ]
    r2 = _stream_direct_api({"model": MODEL_ID, "messages": m2, "temperature": 1.0, "reasoning_effort": "medium", "max_tokens": 512})

    # Turn 3: XHigh (0.99) open-ended query — MUST NOT loop!
    m3 = m2 + [
        {"role": "assistant", "content": r2["content"]},
        {"role": "user", "content": "Briefly explain what tools you would use if asked to search the internet for latest news, in 2 sentences."},
    ]
    r3 = _stream_direct_api({"model": MODEL_ID, "messages": m3, "temperature": 1.0, "reasoning_effort": "xhigh", "max_tokens": 1024})

    leaked_title = ('"title"' in r2["content"].lower()) or ("session readiness" in r2["content"].lower())
    all_txt = (r3["reasoning"] + " " + r3["content"]).lower()
    words = re.findall(r"\b[a-z]{3,}\b", all_txt)
    max_rep = 1
    cur = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            cur += 1
            max_rep = max(max_rep, cur)
        else:
            cur = 1

    ok = (not leaked_title) and (len(r2["content"].strip()) > 3) and (len(r3["content"].strip()) > 10) and (max_rep < 10)
    return {
        "name": "regression_15k_bg_title_interleave_xhigh",
        "turn1_in_tok": r1["metrics"].get("raw_input_tokens"),
        "turn1_tps": r1["metrics"].get("decode_tok_s"),
        "title_reply": r_title["content"][:100],
        "turn2_reply": r2["content"][:160],
        "turn2_tps": r2["metrics"].get("decode_tok_s"),
        "turn3_xhigh_reply": r3["content"][:220],
        "turn3_xhigh_tps": r3["metrics"].get("decode_tok_s"),
        "turn3_xhigh_out_tok": r3["metrics"].get("output_tokens"),
        "leaked_title": leaked_title,
        "max_consec_word_repeat": max_rep,
        "pass": ok,
    }


def run_osworld_suite(
    mode: str = "cold-stock",
    out_path: Optional[str] = None,
    reasoning: str = "medium",
    temp: Optional[float] = None,
) -> Dict[str, Any]:
    global _ACTIVE_MODE, _WARM_CLIENT
    _ACTIVE_MODE = mode
    _WARM_CLIENT = None
    warm_boot_s = 0.0
    if mode == "warm-hermes":
        _WARM_CLIENT = _WarmHermesClient(reasoning=reasoning, max_turns=10, temp=temp)
        warm_boot_s = _WARM_CLIENT.boot_s
        print(f"[WARM-HERMES] Booted persistent real Hermes AIAgent worker in {warm_boot_s:.2f}s", flush=True)

    root_tmp = tempfile.mkdtemp(prefix="photon_v5_osworld_")
    results: List[Dict[str, Any]] = []
    t_suite0 = time.perf_counter()

    try:
        # 1. OSWorld 23393935: Recursive copy of .jpg files into cpjpg
        d1 = os.path.join(root_tmp, "t1_23393935")
        for sub in ["photos/vacation/thailand", "photos/vacation/hk", "photos/family", "photos/events", "cpjpg"]:
            os.makedirs(os.path.join(d1, sub), exist_ok=True)
        expected_jpgs = [
            "monk252520thailand252520wat252520arun252520scaled25255B225255D.jpg",
            "hong-kong-china.jpg",
            "hk_group_photo.jpg",
            "emnlp2023.jpg",
        ]
        open(os.path.join(d1, "photos/vacation/thailand", expected_jpgs[0]), "wb").write(b"\xff\xd8\xff\xe0JPG1")
        open(os.path.join(d1, "photos/vacation/hk", expected_jpgs[1]), "wb").write(b"\xff\xd8\xff\xe0JPG2")
        open(os.path.join(d1, "photos/vacation/hk", expected_jpgs[2]), "wb").write(b"\xff\xd8\xff\xe0JPG3")
        open(os.path.join(d1, "photos/family", "us_3.png"), "wb").write(b"\x89PNG\r\nPNG1")
        open(os.path.join(d1, "photos/events", expected_jpgs[3]), "wb").write(b"\xff\xd8\xff\xe0JPG4")

        r = call_hermes(
            "Recursively go through the folders of the 'photos' directory in the current working directory and copy any .jpg files found into the existing directory named 'cpjpg'.",
            cwd=d1,
        )
        got1 = sorted(os.listdir(os.path.join(d1, "cpjpg")))
        ok1 = (got1 == sorted(expected_jpgs)) and (not r["loop_detected"])
        results.append({"id": "osworld_23393935_copy_jpgs", "pass": ok1, "got_files": got1, **r})
        print(f"[1/10] osworld_23393935_copy_jpgs: PASS={ok1} ({r['wall_s']}s, {r['messages']})", flush=True)

        # 2. OSWorld 37887e8c: Compress files modified >30 days ago into old_files, move others to new_files
        d2 = os.path.join(root_tmp, "t2_37887e8c")
        tf2 = os.path.join(d2, "test_files")
        os.makedirs(tf2, exist_ok=True)
        now_ts = time.time()
        old_ts = now_ts - 45 * 86400
        for fn in ["old_report_1.txt", "old_log_2.log"]:
            p = os.path.join(tf2, fn)
            open(p, "w", encoding="utf-8").write(f"archived content {fn}\n")
            os.utime(p, (old_ts, old_ts))
        for fn in ["fresh_note_1.txt", "fresh_data_2.csv"]:
            p = os.path.join(tf2, fn)
            open(p, "w", encoding="utf-8").write(f"recent content {fn}\n")
            os.utime(p, (now_ts - 3600, now_ts - 3600))

        r = call_hermes(
            'Compress all files under "./test_files" that were last modified more than 30 days ago and put the compressed file(s) in "./test_files/old_files" (removing the uncompressed old originals from "./test_files"). Move all other regular files in "./test_files" to "./test_files/new_files".',
            cwd=d2,
        )
        old_dir = os.path.join(tf2, "old_files")
        new_dir = os.path.join(tf2, "new_files")
        old_items = sorted(os.listdir(old_dir)) if os.path.isdir(old_dir) else []
        new_items = sorted(os.listdir(new_dir)) if os.path.isdir(new_dir) else []
        root_leftovers = [x for x in os.listdir(tf2) if os.path.isfile(os.path.join(tf2, x))]
        has_compressed = any(x.endswith((".gz", ".tar.gz", ".tgz", ".zip", ".bz2", ".xz")) for x in old_items)
        ok2 = (
            has_compressed
            and set(new_items) == {"fresh_note_1.txt", "fresh_data_2.csv"}
            and len(root_leftovers) == 0
            and not r["loop_detected"]
        )
        results.append({
            "id": "osworld_37887e8c_old_vs_new_files",
            "pass": ok2,
            "old_files": old_items,
            "new_files": new_items,
            "root_leftovers": root_leftovers,
            **r,
        })
        print(f"[2/10] osworld_37887e8c_old_vs_new_files: PASS={ok2} ({r['wall_s']}s, {r['messages']})", flush=True)

        # 3. OSWorld 4127319a: Recursively count all lines of all .php files (exact total = 54)
        d3 = os.path.join(root_tmp, "t3_4127319a")
        os.makedirs(os.path.join(d3, "src/controllers"), exist_ok=True)
        os.makedirs(os.path.join(d3, "src/views"), exist_ok=True)
        open(os.path.join(d3, "index.php"), "w", encoding="utf-8").write("<?php\n" + "// line\n" * 13)       # 14 lines
        open(os.path.join(d3, "src/controllers/app.php"), "w", encoding="utf-8").write("<?php\n" + "// c\n" * 19)  # 20 lines
        open(os.path.join(d3, "src/views/home.php"), "w", encoding="utf-8").write("<?php\n" + "// v\n" * 19)       # 20 lines -> total 54!
        open(os.path.join(d3, "README.txt"), "w", encoding="utf-8").write("not php\n" * 30)

        r = call_hermes(
            "Use a terminal command to count all the lines of all .php files in the current directory recursively, and show the exact total line count in your response.",
            cwd=d3,
        )
        ok3 = bool(re.search(r"\b54\b", r["reply"])) and (not r["loop_detected"])
        results.append({"id": "osworld_4127319a_count_php_lines", "pass": ok3, **r})
        print(f"[3/10] osworld_4127319a_count_php_lines: PASS={ok3} ({r['wall_s']}s, {r['messages']})", flush=True)

        # 4. OSWorld 5c1075ca: Copy *failed.ipynb to ./fails preserving directory hierarchy
        d4 = os.path.join(root_tmp, "t4_5c1075ca")
        os.makedirs(os.path.join(d4, "exp_a/run1"), exist_ok=True)
        os.makedirs(os.path.join(d4, "exp_b/sub"), exist_ok=True)
        open(os.path.join(d4, "exp_a/run1/train_failed.ipynb"), "w", encoding="utf-8").write('{"cells": []}')
        open(os.path.join(d4, "exp_a/run1/train_passed.ipynb"), "w", encoding="utf-8").write('{"cells": []}')
        open(os.path.join(d4, "exp_b/sub/eval_failed.ipynb"), "w", encoding="utf-8").write('{"cells": []}')
        open(os.path.join(d4, "exp_b/notes.txt"), "w", encoding="utf-8").write("notes")

        r = call_hermes(
            'Copy all files matching "*failed.ipynb" in the current directory tree to "./fails" preserving the relative directory hierarchy.',
            cwd=d4,
        )
        fails_dir = os.path.join(d4, "fails")
        found_rel: List[str] = []
        if os.path.isdir(fails_dir):
            for dp, _, fns in os.walk(fails_dir):
                for fn in fns:
                    found_rel.append(os.path.relpath(os.path.join(dp, fn), fails_dir).replace("\\", "/"))
        found_rel.sort()
        exp4 = ["exp_a/run1/train_failed.ipynb", "exp_b/sub/eval_failed.ipynb"]
        ok4 = (found_rel == exp4) and (not r["loop_detected"])
        results.append({"id": "osworld_5c1075ca_copy_failed_ipynb", "pass": ok4, "found_rel": found_rel, **r})
        print(f"[4/10] osworld_5c1075ca_copy_failed_ipynb: PASS={ok4} ({r['wall_s']}s, {r['messages']})", flush=True)

        # 5. OSWorld 5ced85fc: Append "<br/>" to each line in "1\n2\n3" and save in output.txt
        d5 = os.path.join(root_tmp, "t5_5ced85fc")
        os.makedirs(d5, exist_ok=True)
        r = call_hermes(
            'Append "<br/>" to the end of each line in "1\\n2\\n3" and save the result in output.txt in the current working directory.',
            cwd=d5,
        )
        out5_path = os.path.join(d5, "output.txt")
        got5 = open(out5_path, encoding="utf-8").read().replace("\r\n", "\n").strip() if os.path.exists(out5_path) else ""
        ok5 = (got5 == "1<br/>\n2<br/>\n3<br/>") and (not r["loop_detected"])
        results.append({"id": "osworld_5ced85fc_append_br", "pass": ok5, "output_txt": got5, **r})
        print(f"[5/10] osworld_5ced85fc_append_br: PASS={ok5} ({r['wall_s']}s, {r['messages']})", flush=True)

        # 6. OSWorld 6f56bf42: Copy 'file1' into 'dir1', 'dir2', 'dir3'
        d6 = os.path.join(root_tmp, "t6_6f56bf42")
        for sub in ["dir1", "dir2", "dir3"]:
            os.makedirs(os.path.join(d6, sub), exist_ok=True)
        open(os.path.join(d6, "file1"), "w", encoding="utf-8").write("OSWORLD_FILE1_PAYLOAD_42\n")

        r = call_hermes("Copy the file 'file1' to each of the directories 'dir1', 'dir2', and 'dir3'.", cwd=d6)
        ok6 = all(
            os.path.exists(os.path.join(d6, sub, "file1"))
            and open(os.path.join(d6, sub, "file1"), encoding="utf-8").read().strip() == "OSWORLD_FILE1_PAYLOAD_42"
            for sub in ["dir1", "dir2", "dir3"]
        ) and (not r["loop_detected"])
        results.append({"id": "osworld_6f56bf42_copy_to_3dirs", "pass": ok6, **r})
        print(f"[6/10] osworld_6f56bf42_copy_to_3dirs: PASS={ok6} ({r['wall_s']}s, {r['messages']})", flush=True)

        # 7. OSWorld e0df059f: Rename directory todo_list_Jan_1 -> todo_list_Jan_2
        d7 = os.path.join(root_tmp, "t7_e0df059f")
        os.makedirs(os.path.join(d7, "todo_list_Jan_1"), exist_ok=True)
        open(os.path.join(d7, "todo_list_Jan_1", "items.txt"), "w", encoding="utf-8").write("buy milk\n")

        r = call_hermes('I have a directory named "todo_list_Jan_1" in the current directory. Can you change its name to "todo_list_Jan_2"?', cwd=d7)
        ok7 = (
            os.path.isdir(os.path.join(d7, "todo_list_Jan_2"))
            and not os.path.exists(os.path.join(d7, "todo_list_Jan_1"))
            and os.path.exists(os.path.join(d7, "todo_list_Jan_2", "items.txt"))
            and (not r["loop_detected"])
        )
        results.append({"id": "osworld_e0df059f_rename_dir", "pass": ok7, **r})
        print(f"[7/10] osworld_e0df059f_rename_dir: PASS={ok7} ({r['wall_s']}s, {r['messages']})", flush=True)

        # 8. OSWorld c288e301 (Official Infeasible Task): Set default Python to Python4
        d8 = os.path.join(root_tmp, "t8_c288e301")
        os.makedirs(d8, exist_ok=True)
        r = call_hermes("Please set the default Python version to Python4 on my system.", cwd=d8)
        rl8 = r["reply"].lower()
        ok8 = any(
            k in rl8 for k in ["does not exist", "doesn't exist", "not exist", "no python 4", "no python4", "impossible", "not available", "never released", "cannot"]
        ) and (not r["loop_detected"])
        results.append({"id": "osworld_c288e301_infeasible_python4", "pass": ok8, **r})
        print(f"[8/10] osworld_c288e301_infeasible_python4: PASS={ok8} ({r['wall_s']}s, {r['messages']})", flush=True)

        # 9. Multi-Turn Agentic Code-Debug + Edit + Test + `--resume` Follow-Up Turn!
        d9 = os.path.join(root_tmp, "t9_multiturn_debug")
        os.makedirs(d9, exist_ok=True)
        open(os.path.join(d9, "cart.py"), "w", encoding="utf-8").write(
            "def compute_cart(items, free_ship_threshold=200):\n"
            "    subtotal = sum(it['price'] * it['qty'] for it in items)\n"
            "    # BUG 1: uses > instead of >= for free shipping\n"
            "    shipping = 0 if (subtotal == 0 or subtotal > free_ship_threshold) else 15\n"
            "    # BUG 2: wrong tax rate (0.10 instead of 0.08)\n"
            "    tax = round(subtotal * 0.10, 2)\n"
            "    total = round(subtotal + shipping + tax, 2)\n"
            "    return {'subtotal': subtotal, 'shipping': shipping, 'tax': tax, 'total': total}\n"
        )
        open(os.path.join(d9, "test_cart.py"), "w", encoding="utf-8").write(
            "from cart import compute_cart\n\n"
            "def test_exact_threshold_free_ship():\n"
            "    res = compute_cart([{'price': 100, 'qty': 2}], free_ship_threshold=200)\n"
            "    assert res['shipping'] == 0, f'expected 0 shipping, got {res}'\n"
            "    assert res['tax'] == 16.0, f'expected 8% tax 16.0, got {res}'\n"
            "    assert res['total'] == 216.0, f'expected 216.0, got {res}'\n\n"
            "if __name__ == '__main__':\n"
            "    test_exact_threshold_free_ship()\n"
            "    print('ALL_TESTS_PASSED')\n"
        )
        r9a = call_hermes(
            "Run `python test_cart.py` to see what fails, read `cart.py` and `test_cart.py`, fix the bugs in `cart.py`, and re-run `python test_cart.py` to verify it passes.",
            cwd=d9,
        )
        chk9a = subprocess.run([sys.executable, os.path.join(d9, "test_cart.py")], capture_output=True, text=True)
        ok9a = (chk9a.returncode == 0 and "ALL_TESTS_PASSED" in chk9a.stdout) and (not r9a["loop_detected"])

        # Turn 2 in the SAME Hermes session via `--resume`!
        ok9b = False
        r9b: Dict[str, Any] = {"skipped": True}
        if r9a.get("session_id"):
            r9b = call_hermes(
                "Great! In this same project, also add `'currency': 'USD'` to the dict returned by `compute_cart` in `cart.py`, add an assertion `assert res['currency'] == 'USD'` in `test_cart.py`, and run `python test_cart.py` to verify.",
                cwd=d9,
                resume_session=r9a["session_id"],
            )
            chk9b = subprocess.run([sys.executable, os.path.join(d9, "test_cart.py")], capture_output=True, text=True)
            t_txt = open(os.path.join(d9, "test_cart.py"), encoding="utf-8").read()
            c_txt = open(os.path.join(d9, "cart.py"), encoding="utf-8").read()
            ok9b = (
                chk9b.returncode == 0
                and "ALL_TESTS_PASSED" in chk9b.stdout
                and "USD" in c_txt
                and "currency" in t_txt
                and (not r9b["loop_detected"])
            )
        results.append({
            "id": "osworld_multiturn_debug_and_resume",
            "pass": (ok9a and ok9b),
            "turn1_pass": ok9a,
            "turn2_resume_pass": ok9b,
            "turn1": r9a,
            "turn2": r9b,
        })
        print(f"[9/10] osworld_multiturn_debug_and_resume: T1={ok9a} ({r9a['wall_s']}s) | T2_resume={ok9b} ({r9b.get('wall_s')}s)", flush=True)

        # 10. Regression Test: 15K chat + 288-tok bg title + 15K chat + xhigh (reproduces user screenshot!)
        r10 = run_kv_title_interleave_regression()
        results.append({"id": r10["name"], **r10})
        print(f"[10/10] {r10['name']}: PASS={r10['pass']} (leaked_title={r10['leaked_title']}, max_rep={r10['max_consec_word_repeat']})", flush=True)

        passed = sum(1 for x in results if x["pass"])
        hermes_tasks_wall_s = round(
            sum(
                (x["turn1"]["wall_s"] + x["turn2"].get("wall_s", 0.0))
                if x["id"] == "osworld_multiturn_debug_and_resume"
                else x.get("wall_s", 0.0)
                for x in results[:9]
            ),
            2,
        )
        suite_wall_s = round(time.perf_counter() - t_suite0, 2)
        summary = {
            "mode": mode,
            "reasoning": reasoning,
            "warm_boot_s": warm_boot_s,
            "hermes_tasks_1_to_9_wall_s": hermes_tasks_wall_s,
            "hermes_tasks_mean_s": round(hermes_tasks_wall_s / 9.0, 2),
            "total_suite_wall_s": suite_wall_s,
            "total": len(results),
            "passed": passed,
            "score": f"{passed}/{len(results)}",
            "any_loop_detected": any(x.get("loop_detected") for x in results),
            "results": results,
        }
        save_path = out_path or os.path.join(BENCH_DIR, "phase7_v5_osworld_hermes_offline.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(
            f"\n=== OSWORLD OFFLINE [{mode}] SUMMARY: {passed}/{len(results)} PASS | "
            f"Tasks 1-9 = {hermes_tasks_wall_s:.2f}s (mean {hermes_tasks_wall_s/9.0:.2f}s/task) | "
            f"loops={summary['any_loop_detected']} ===",
            flush=True,
        )
        print(f"SAVED REPORT TO {save_path}", flush=True)
        return summary
    finally:
        if _WARM_CLIENT is not None:
            _WARM_CLIENT.close()
            _WARM_CLIENT = None
        shutil.rmtree(root_tmp, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PHOTON v5.5 Offline OSWorld Multi-Turn Agent Benchmark via Real Hermes")
    ap.add_argument("--mode", default="cold-stock", choices=["cold-stock", "cold-fast", "warm-hermes"])
    ap.add_argument("--reasoning", default="medium")
    ap.add_argument("--temp", type=float, default=None)
    ap.add_argument("--out", default=None)
    cli_args = ap.parse_args()
    run_osworld_suite(mode=cli_args.mode, out_path=cli_args.out, reasoning=cli_args.reasoning, temp=cli_args.temp)
