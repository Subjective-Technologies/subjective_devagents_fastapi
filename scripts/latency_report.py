#!/usr/bin/env python3
"""Where agent time goes on this server: DevAgents turns next to CLIProxy model requests.

Read-only. Run on a company server as root (it reads the turn database and the journal):

    sudo python3 /subjective/services/subjective_devagents_fastapi/scripts/latency_report.py [--hours 24]
    sudo python3 .../latency_report.py --turn 4b6ccf1b        # one turn in detail

Sources:
  - DevAgents turn database (turns + events): each turn's start delay, model calls, tool calls.
    model_usage running/completed and tool_call/tool_result events carry timestamps, so turns
    from before turn timing existed are measured too.
  - CLIProxy's journal (gin access lines): the duration and status of every model request,
    and which upstream (xai, claude, codex ...) served it.
  - DevAgents' journal: refused dispatches (409 on /api/collaboration/execute and their codes).
  - The update timer's journal and cancelled turns (service_restarted).

It ends with findings: what looks like a bottleneck and where to look next. No secrets,
prompts or model output are printed; channel names are.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict

DB = "/home/subjective/.subjective_chat/language_models.sqlite3"
API_UNIT = "subjective-devagents-fastapi.service"
PROXY_UNIT = "cli-proxy-api.service"
UPDATE_UNIT = "subjective-devagents-update.service"

GIN = re.compile(r"^\[(?P<ts>[\d-]+ [\d:]+)\] \[(?P<rid>[^\]]+)\] \[\w+\s*\] \[gin_logger\.go:\d+\] "
                 r"(?P<status>\d{3}) \|\s*(?P<dur>\S+) \|\s*(?P<ip>\S+) \| (?P<method>\w+)\s+\"(?P<path>[^\"]+)\"")
EXECUTOR = re.compile(r"^\[[^\]]+\] \[(?P<rid>[0-9a-f]{8})\] \[\w+\s*\] \[(?P<executor>[a-z]+)_executor")
SUBSTITUTED = re.compile(r"upstream served model \"(?P<served>[^\"]+)\" for requested model \"(?P<asked>[^\"]+)\"")
REFUSED = re.compile(r"Collaboration dispatch refused (?P<json>\{.*\})")
EXECUTE_409 = re.compile(r'"POST /api/collaboration/execute HTTP/1\.1" 409')
CHANNEL = re.compile(r"Channel: #(\S+)")
GO_PART = re.compile(r"(\d+(?:\.\d+)?)(h|ms|µs|us|ns|m|s)")
GO_UNIT = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 1e-3, "µs": 1e-6, "us": 1e-6, "ns": 1e-9}

SLOW_MODEL_S = 60.0
SLOW_TOOL_S = 120.0
SLOW_START_S = 60.0


def go_duration(text: str) -> float:
    """Seconds in a Go duration string (13.331s, 512ms, 1m2.5s)."""
    return sum(float(value) * GO_UNIT[unit] for value, unit in GO_PART.findall(text or ""))


def human(seconds: float) -> str:
    seconds = float(seconds or 0)
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(int(round(seconds)), 60)
    return f"{minutes}m{rest:02d}s" if minutes < 60 else f"{minutes // 60}h{minutes % 60:02d}m"


def percentile(values: list[float], share: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(share * (len(ordered) - 1))))]


def stats(values: list[float]) -> str:
    if not values:
        return "none"
    return (f"n={len(values)} p50={human(statistics.median(values))} p95={human(percentile(values, 0.95))} "
            f"max={human(max(values))} total={human(sum(values))}")


# --- DevAgents turns ------------------------------------------------------------------------

def turn_breakdown(turn: dict, events: list[dict]) -> dict:
    """Start delay, model and tool time of one turn from its recorded events."""
    models: dict[str, tuple[float, str]] = {}
    tools: dict[str, tuple[float, str]] = {}
    model_calls, tool_calls = [], []
    first = None
    for event in events:
        kind, at = event["kind"], float(event["created"])
        first = at if first is None else first
        data = event["data"] if isinstance(event["data"], dict) else {}
        if kind == "model_usage":
            key, status = str(data.get("id") or ""), str(data.get("status") or "")
            if status == "running":
                models[key] = (at, str(data.get("model") or ""))
            elif key in models:
                began, model = models.pop(key)
                model_calls.append({"s": at - began, "model": model, "status": status, "at": began})
        elif kind == "tool_call":
            tools[str(data.get("tool_call_id") or "")] = (at, str(data.get("name") or "tool"))
        elif kind == "tool_result":
            key = str(data.get("tool_call_id") or "")
            if key in tools:
                began, name = tools.pop(key)
                tool_calls.append({"s": at - began, "name": name, "ok": data.get("ok", True), "at": began})
    created, updated = float(turn["created"]), float(turn["updated"])
    total = max(0.0, updated - created)
    start = max(0.0, (first or created) - created)
    model_s = sum(call["s"] for call in model_calls)
    tool_s = sum(call["s"] for call in tool_calls)
    return {"total": total, "start": start, "model_calls": model_calls, "tool_calls": tool_calls,
            "model_s": model_s, "tool_s": tool_s, "other_s": max(0.0, total - start - model_s - tool_s),
            "open_model_calls": len(models)}


def load_turns(db_path: str, since: float, only: str | None = None) -> list[dict]:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    if only:
        rows = db.execute("SELECT * FROM turns WHERE id LIKE ? ORDER BY created", (only + "%",)).fetchall()
    else:
        rows = db.execute("SELECT * FROM turns WHERE created >= ? ORDER BY created", (since,)).fetchall()
    turns = []
    for row in rows:
        turn = dict(row)
        events = [{"kind": e["kind"], "created": e["created"], "data": _json(e["data"])} for e in db.execute(
            "SELECT kind, created, data FROM events WHERE turn_id=? AND kind IN "
            "('model_usage','tool_call','tool_result','turn_timing') ORDER BY sequence", (turn["id"],))]
        identity = _json(turn.get("identity"))
        channel = CHANNEL.search(turn.get("prompt") or "")
        turn.update(breakdown=turn_breakdown(turn, events), channel=channel.group(1) if channel else "",
                    agent=str(identity.get("id") or identity.get("name") or ""),
                    provider=str(identity.get("provider") or ""), model=str(identity.get("model") or ""))
        turns.append(turn)
    return turns


def _json(text):
    try:
        value = json.loads(text or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


# --- CLIProxy -----------------------------------------------------------------------------

def parse_cliproxy(lines) -> dict:
    requests, executors, substituted = [], {}, Counter()
    for line in lines:
        match = GIN.match(line)
        if match:
            requests.append({"at": match["ts"], "rid": match["rid"], "status": int(match["status"]),
                             "s": go_duration(match["dur"]), "method": match["method"], "path": match["path"]})
            continue
        match = EXECUTOR.match(line)
        if match:
            executors[match["rid"]] = match["executor"]
        match = SUBSTITUTED.search(line)
        if match:
            substituted[(match["asked"], match["served"])] += 1
    for request in requests:
        request["executor"] = executors.get(request["rid"], "")
    return {"requests": requests, "substituted": substituted}


def journal(unit: str, since: float) -> list[str]:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(since))
    try:
        done = subprocess.run(["journalctl", "-u", unit, "--since", stamp + " UTC", "--no-pager", "-o", "cat"],
                              capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return done.stdout.splitlines()


# --- Findings -----------------------------------------------------------------------------

def findings(turns: list[dict], proxy: dict, refusals: Counter, execute_409: int, update_lines: list[str]) -> list[str]:
    found = []
    for turn in turns:
        b, name = turn["breakdown"], f"turn {turn['id'][:8]} ({turn['channel'] or turn['agent']})"
        if b["start"] >= SLOW_START_S:
            found.append(f"{name} waited {human(b['start'])} before its first model call: runtime queue, "
                         "drain or a slow context build.")
        slow = [call for call in b["model_calls"] if call["s"] >= SLOW_MODEL_S]
        if slow:
            found.append(f"{name}: {len(slow)} model call(s) over {human(SLOW_MODEL_S)} (slowest "
                         f"{human(max(call['s'] for call in slow))}, {turn['model'] or turn['provider']}): the "
                         "upstream model, not DevAgents, is the bottleneck; compare CLIProxy below.")
        for call in b["tool_calls"]:
            if call["s"] >= SLOW_TOOL_S:
                found.append(f"{name}: tool {call['name']} took {human(call['s'])}.")
        if b["total"] >= 120 and b["other_s"] / b["total"] > 0.4:
            found.append(f"{name}: {human(b['other_s'])} of {human(b['total'])} is outside model and tool calls "
                         "(runtime checks, git, publishing, context work).")
        if turn.get("error_code") == "service_restarted":
            found.append(f"{name} was cancelled by a service restart after {human(b['total'])} of work.")
        if turn.get("status") == "timed_out":
            found.append(f"{name} hit its {human(turn.get('timeout') or 0)} limit.")
    model_requests = [r for r in proxy["requests"] if r["path"].startswith("/v1/") and r["method"] == "POST"]
    failed = [r for r in model_requests if r["status"] >= 400]
    if model_requests and len(failed) / len(model_requests) >= 0.05:
        codes = Counter(r["status"] for r in failed)
        found.append(f"CLIProxy: {len(failed)} of {len(model_requests)} model requests failed "
                     f"({', '.join(f'{code}x{n}' for code, n in codes.most_common())}): check provider logins "
                     "and quotas (429) in the CLIProxy panel.")
    for (asked, served), count in proxy["substituted"].most_common(3):
        found.append(f"CLIProxy: {count} request(s) for {asked} were served by {served}.")
    if execute_409:
        codes = ", ".join(f"{code}x{n}" for code, n in refusals.most_common()) or "codes not logged by this version"
        found.append(f"DevAgents refused {execute_409} dispatch start(s) with 409 ({codes}).")
    deferred = sum(1 for line in update_lines if " deferred: " in line or line.startswith("deferred"))
    if deferred:
        found.append(f"Update timer deferred {deferred} time(s) because agent turns were running.")
    return found


# --- Report -------------------------------------------------------------------------------

def report(args) -> str:
    since = time.time() - args.hours * 3600
    turns = load_turns(args.db, since, args.turn)
    if args.turn and turns:
        since = min(float(t["created"]) for t in turns) - 60
    proxy_lines = journal(PROXY_UNIT, since)
    api_lines = journal(API_UNIT, since)
    proxy = parse_cliproxy(proxy_lines)
    refusals = Counter()
    for line in api_lines:
        match = REFUSED.search(line)
        if match:
            refusals[_json(match["json"]).get("code") or "?"] += 1
    execute_409 = sum(1 for line in api_lines if EXECUTE_409.search(line))
    update_lines = journal(UPDATE_UNIT, since)

    out = [f"Latency report, last {args.hours:g} h" if not args.turn else f"Latency report for turn {args.turn}", ""]
    out.append(f"DevAgents turns: {len(turns)}")
    for turn in turns:
        b = turn["breakdown"]
        slow_model = max(b["model_calls"], key=lambda c: c["s"], default=None)
        slow_tool = max(b["tool_calls"], key=lambda c: c["s"], default=None)
        out.append(
            f"  {time.strftime('%m-%d %H:%M', time.gmtime(float(turn['created'])))}Z {turn['id'][:8]} "
            f"#{turn['channel'] or '-'} {turn['agent'] or '-'} [{turn['provider']}/{turn['model']}] "
            f"{turn['status']}{'/' + turn['error_code'] if turn.get('error_code') else ''}: "
            f"total {human(b['total'])}, start {human(b['start'])}, "
            f"model {human(b['model_s'])}/{len(b['model_calls'])} calls"
            + (f" (max {human(slow_model['s'])})" if slow_model else "")
            + f", tools {human(b['tool_s'])}/{len(b['tool_calls'])}"
            + (f" (max {slow_tool['name']} {human(slow_tool['s'])})" if slow_tool else "")
            + f", other {human(b['other_s'])}")
        if args.turn:
            for call in sorted(b["model_calls"] + b["tool_calls"], key=lambda c: c["at"]):
                label = f"model {call['model']} {call['status']}" if "model" in call else f"tool {call['name']}"
                out.append(f"      {time.strftime('%H:%M:%S', time.gmtime(call['at']))}Z {human(call['s']):>8}  {label}")

    by_model = defaultdict(list)
    for turn in turns:
        for call in turn["breakdown"]["model_calls"]:
            by_model[call["model"] or turn["model"] or "?"].append(call["s"])
    out += ["", "Model calls seen by DevAgents (request to answer):"]
    out += [f"  {model}: {stats(values)}" for model, values in sorted(by_model.items())] or ["  none"]

    model_requests = [r for r in proxy["requests"] if r["method"] == "POST" and r["path"].startswith("/v1/")]
    by_upstream = defaultdict(list)
    for request in model_requests:
        by_upstream[request["executor"] or "unknown"].append(request["s"])
    out += ["", f"CLIProxy model requests: {len(model_requests)} "
            f"(non-2xx: {sum(1 for r in model_requests if r['status'] >= 300)})"]
    out += [f"  {upstream}: {stats(values)}" for upstream, values in sorted(by_upstream.items())]
    slowest = sorted(model_requests, key=lambda r: r["s"], reverse=True)[:5]
    if slowest:
        out.append("  slowest: " + "; ".join(f"{r['at'][11:]} {human(r['s'])} {r['executor'] or '?'} {r['status']}"
                                             for r in slowest))

    out += ["", "Findings:"]
    out += [f"  - {line}" for line in findings(turns, proxy, refusals, execute_409, update_lines)] or [
        "  - nothing stands out"]
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--turn", help="one turn id (or its first characters), in detail")
    parser.add_argument("--db", default=DB)
    print(report(parser.parse_args(argv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
