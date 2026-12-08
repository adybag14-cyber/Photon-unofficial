"""Persistent Warm Headless Hermes Agent Worker (JSONL stdin -> stdout).

Imports the REAL installed Hermes Agent (`run_agent.AIAgent`, full `hermes-cli` toolset, real local
bash `terminal` tool, real Hermes system prompt, real OpenAI streaming client against
`http://127.0.0.1:8088/v1`) ONCE in a warm Python process, then runs each headless task via a fresh
isolated `AIAgent(..., cwd=cwd)` (or continues `conversation_history` on `--resume`!) — eliminating
both the 5-9s cold Python startup tax AND gateway WebSocket hop while keeping 100% authentic Hermes
agent execution & strict per-task CWD isolation!
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
import uuid
from typing import Any, Dict, List, Tuple

HERMES_HOME = os.environ.get("HERMES_HOME") or r"C:\Users\adyba\AppData\Local\hermes"
HERMES_SRC = os.path.join(HERMES_HOME, "hermes-agent")


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent Warm Headless Hermes AIAgent Worker")
    parser.add_argument("--reasoning", default="medium")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--base-url", default="http://127.0.0.1:8088/v1")
    parser.add_argument("--model", default="photon-v5-zeromat-inkling-2-mini-iq3s")
    parser.add_argument("--temp", type=float, default=None)
    args = parser.parse_args()
    req_overrides = {"temperature": float(args.temp)} if args.temp is not None else None

    t_boot0 = time.perf_counter()
    os.environ["HERMES_HOME"] = HERMES_HOME
    os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    os.environ["HERMES_YOLO_MODE"] = "1"
    os.environ["HERMES_SINGLE_QUERY_SESSION"] = "1"
    os.environ["PYTHONUTF8"] = "1"
    if HERMES_SRC not in sys.path:
        sys.path.insert(0, HERMES_SRC)

    real_stdout = sys.stdout
    sys.stdout = sys.stderr

    import hermes_bootstrap  # noqa: F401
    from run_agent import AIAgent
    from tools import terminal_tool

    # Pre-instantiate one dummy agent to warm tool discovery & schema cache once!
    os.chdir(HERMES_HOME)
    os.environ["TERMINAL_CWD"] = HERMES_HOME
    _ = AIAgent(
        base_url=args.base_url,
        api_key="local",
        provider="custom",
        api_mode="chat_completions",
        model=args.model,
        max_iterations=args.max_turns,
        enabled_toolsets=["hermes-cli"],
        quiet_mode=True,
        tool_progress_mode="off",
        reasoning_config={"enabled": True, "effort": args.reasoning},
        request_overrides=req_overrides,
        platform="cli",
        skip_background_review=True,
        cwd=HERMES_HOME,
    )

    boot_s = round(time.perf_counter() - t_boot0, 2)
    real_stdout.write(json.dumps({"ready": True, "boot_s": boot_s}) + "\n")
    real_stdout.flush()

    sessions: Dict[str, Tuple[Any, List[Dict[str, Any]]]] = {}
    last_sid: str = ""

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break

        prompt = str(req["prompt"])
        cwd = os.path.abspath(str(req["cwd"]))
        resume_sid = req.get("resume_session")
        max_turns = int(req.get("max_turns") or args.max_turns)

        t0 = time.perf_counter()
        os.chdir(cwd)
        os.environ["TERMINAL_CWD"] = cwd

        if resume_sid and str(resume_sid) in sessions:
            agent, history = sessions[str(resume_sid)]
            sid = str(resume_sid)
            agent.max_iterations = max_turns
        else:
            if last_sid:
                with contextlib.suppress(Exception):
                    terminal_tool.cleanup_vm(last_sid)
            with contextlib.suppress(Exception):
                terminal_tool._active_environments.clear()
                terminal_tool._session_cwd.clear()
                terminal_tool._task_env_overrides.clear()

            sid = f"warm-{uuid.uuid4().hex[:16]}"
            with contextlib.suppress(Exception):
                terminal_tool.register_task_env_overrides(sid, {"cwd": cwd})
            agent = AIAgent(
                base_url=args.base_url,
                api_key="local",
                provider="custom",
                api_mode="chat_completions",
                model=args.model,
                max_iterations=max_turns,
                enabled_toolsets=["hermes-cli"],
                quiet_mode=True,
                tool_progress_mode="off",
                session_id=sid,
                reasoning_config={"enabled": True, "effort": args.reasoning},
                platform="cli",
                skip_background_review=True,
                cwd=cwd,
            )
            history = []

        try:
            res = agent.run_conversation(
                user_message=prompt,
                conversation_history=history,
                task_id=sid,
            )
            rc = 0 if (isinstance(res, dict) and not res.get("failed")) else 1
            reply = str(res.get("final_response", "") if isinstance(res, dict) else res)
            if rc != 0 and isinstance(res, dict) and res.get("error"):
                reply = f"[ERROR] {res.get('error')} {reply}"
            msgs = res.get("messages") if isinstance(res, dict) else None
            if isinstance(msgs, list):
                full_msgs = (list(history) + list(msgs)) if (res.get("_messages_are_turn_suffix") and history) else list(msgs)
                sessions[sid] = (agent, full_msgs)
                n_user = sum(1 for m in full_msgs if str(m.get("role", "")).lower() == "user")
                n_tool = sum(1 for m in full_msgs if str(m.get("role", "")).lower() == "tool")
                msg_summary = f"Messages: {len(full_msgs)} ({n_user} user, {n_tool} tool calls)"
            else:
                sessions[sid] = (agent, history)
                msg_summary = ""
        except Exception as exc:
            rc = 1
            reply = f"[ERROR] {exc}"
            msg_summary = ""
        finally:
            last_sid = sid
            with contextlib.suppress(Exception):
                os.chdir(HERMES_HOME)

        wall_s = round(time.perf_counter() - t0, 2)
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

        out_obj = {
            "rc": rc,
            "timed_out": False,
            "wall_s": wall_s,
            "session_id": sid,
            "messages": msg_summary,
            "reply": reply[:1200],
            "max_consec_word": max_consec_word,
            "loop_detected": max_consec_word >= 12,
        }
        real_stdout.write(json.dumps(out_obj) + "\n")
        real_stdout.flush()

    with contextlib.suppress(Exception):
        terminal_tool.cleanup_all_environments()


if __name__ == "__main__":
    main()
