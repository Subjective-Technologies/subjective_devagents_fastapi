"""Where an agent turn's time went: waiting to start, model calls, tool calls, the rest.

Fed by the events a strategy already emits (model_usage running/completed, tool_call and
tool_result with the same tool_call_id), so no strategy has to time itself. "Other" is what
neither covers: the runtime's own checks (ledger, publish), git, context work, and time
between a model answer and the next request.

The summary goes into the execution record as one Timing line, into the turn's event log
(turn_timing) and into the service log, where scripts/latency_report.py reads it next to
CLIProxy's per-request durations.
"""
from __future__ import annotations

import time


def duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


class TurnClock:
    def __init__(self, queued_seconds: float = 0.0, clock=time.monotonic):
        self.clock = clock
        self.started = clock()
        self.queued = max(0.0, float(queued_seconds or 0.0))
        self._models: dict[str, tuple[float, str]] = {}
        self._tools: dict[str, tuple[float, str]] = {}
        self.model_calls: list[tuple[float, str, str]] = []   # seconds, model, status
        self.tool_calls: list[tuple[float, str]] = []          # seconds, tool name
        self.output_tokens = 0
        # op -> [count, seconds] of the Chat API journal calls (ChannelSession.call_stats).
        self.coordination: dict = {}

    def observe(self, kind: str, data) -> None:
        if not isinstance(data, dict):
            return
        now = self.clock()
        if kind == "model_usage":
            key, status = str(data.get("id") or ""), str(data.get("status") or "")
            if status == "running":
                self._models[key] = (now, str(data.get("model") or ""))
            elif key in self._models:
                began, model = self._models.pop(key)
                self.model_calls.append((now - began, model, status))
                tokens = data.get("output_tokens", data.get("completion_tokens"))
                if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0:
                    self.output_tokens += tokens
        elif kind == "tool_call":
            self._tools[str(data.get("tool_call_id") or "")] = (now, str(data.get("name") or "tool"))
        elif kind == "tool_result":
            key = str(data.get("tool_call_id") or "")
            if key in self._tools:
                began, name = self._tools.pop(key)
                self.tool_calls.append((now - began, name))

    def summary(self) -> dict:
        total = self.clock() - self.started
        model = sum(seconds for seconds, _, _ in self.model_calls)
        tools = sum(seconds for seconds, _ in self.tool_calls)
        slow_model = max(self.model_calls, default=None)
        slow_tool = max(self.tool_calls, default=None)
        return {
            "total_s": round(total, 1), "queued_s": round(self.queued, 1),
            "model_s": round(model, 1), "model_calls": len(self.model_calls),
            "model_failed": sum(1 for _, _, status in self.model_calls if status != "completed"),
            "model_slowest_s": round(slow_model[0], 1) if slow_model else 0.0,
            "model": slow_model[1] if slow_model else "",
            "output_tokens": self.output_tokens,
            "tool_s": round(tools, 1), "tool_calls": len(self.tool_calls),
            "tool_slowest_s": round(slow_tool[0], 1) if slow_tool else 0.0,
            "tool_slowest": slow_tool[1] if slow_tool else "",
            "other_s": round(max(0.0, total - model - tools), 1),
            "coordination_calls": sum(int(count) for count, _ in self.coordination.values()),
            "coordination_s": round(sum(float(seconds) for _, seconds in self.coordination.values()), 1),
            "coordination_ops": {op: [int(count), round(float(seconds), 1)]
                                 for op, (count, seconds) in sorted(self.coordination.items())},
        }

    def line(self) -> str:
        s = self.summary()
        parts = [f"Timing: {duration(s['total_s'])} total"]
        if s["queued_s"] >= 1:
            parts[0] += f" after {duration(s['queued_s'])} waiting to start"
        if s["model_calls"]:
            failed = f", {s['model_failed']} failed" if s["model_failed"] else ""
            parts.append(f"model {duration(s['model_s'])} over {s['model_calls']} calls "
                         f"(slowest {duration(s['model_slowest_s'])}{failed})")
        if s["tool_calls"]:
            parts.append(f"tools {duration(s['tool_s'])} over {s['tool_calls']} calls "
                         f"(slowest {s['tool_slowest']} {duration(s['tool_slowest_s'])})")
        parts.append(f"other {duration(s['other_s'])}")
        if s["coordination_calls"]:
            # Journal calls happen inside tool calls (fences) and between them (progress).
            parts.append(f"Chat API journal {duration(s['coordination_s'])} over {s['coordination_calls']} calls")
        return "; ".join(parts)
