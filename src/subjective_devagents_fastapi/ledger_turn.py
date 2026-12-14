"""Turn hooks for the ledger_v1 scheduler: plan, build, then checks the runtime runs itself.

One agent does the whole task in one turn and keeps its full context (only one agent
writes). Before its first change it records a task ledger: the goal, the acceptance
criteria (each a shell command that proves it, or a check left to the person), the plan
and the size. When the agent says it is finished, the runtime runs every criterion
command itself. Failures go back to the same agent with their output. When the number of
passing criteria stops growing, the agent must re-plan once; if it stalls again the task
is blocked. A large task that passes all its checks also gets one independent, read-only
review by a fresh model call before it is accepted.

The ApiAgent loop calls these hooks only when the scheduler's ExecutionPolicy carries
turn_hooks, so no other scheduler is affected.
"""
from __future__ import annotations

import json
import re
import os
import time
import uuid
from dataclasses import dataclass, field

LEDGER_TOOL = {
    "type": "function",
    "function": {
        "name": "Ledger",
        "description": (
            "Record or read this task's ledger. action=plan (before your first change): goal, "
            "criteria, steps, size. Each criterion has an id, a text and a check: a shell command "
            "that exits 0 only when the criterion is met, or null when only the person can check it. "
            "action=replan: same fields plus reason, when the current approach is not working. "
            "action=show: the ledger and the latest check results."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["plan", "replan", "show"]},
                "goal": {"type": "string"},
                "criteria": {"type": "array", "items": {"type": "object", "properties": {
                    "id": {"type": "string"}, "text": {"type": "string"},
                    "check": {"type": ["string", "null"]}}, "required": ["id", "text"]}},
                "steps": {"type": "array", "items": {"type": "string"}},
                "size": {"type": "string", "enum": ["small", "large"]},
                "reason": {"type": "string"},
            },
            "required": ["action"],
        },
    },
}

SYSTEM = (
    "Task ledger (Plan, Build, Verify): if the request is only a question, answer it. Before you "
    "change anything, call Ledger with action=plan. Write acceptance criteria that prove the "
    "request is done, each with a check command that exits 0 only when it holds (run from the "
    "workspace; prefer the project's own tests, builds or a precise assertion). Use check null "
    "only for what a person must look at. size=large when the change spans several files or "
    "components. Then do the work. When you finish, the runtime runs every check itself and "
    "returns any failure to you; your own claims do not count as verification. Do the whole "
    "request yourself: never end by asking whether to do more or offering follow-ups as questions. "
    "When a message is short or unclear (a quoted line of an earlier answer, say), take the most "
    "complete reading, usually: check that claim and what it depends on, now. Credentials come "
    "from the Company Key Vault, never from the person."
)

# Closing lines that hand the work back to the person instead of doing it (TAGGY-3574,
# 2026-12-11: "Want me to re-verify the remaining three ... or is confirming #1 all you needed?").
_ASK_BACK = re.compile(
    r"\b(?:want me to|would you like(?: me)? to|should I|shall I|do you want(?: me)? to|"
    r"let me know (?:if|whether)|is (?:that|this) all you|if you(?:'d| would)? (?:like|want)(?: me)? to)\b", re.I)
ASK_BACK_FEEDBACK = (
    "Your answer ends by asking the person whether to do more. Do not ask: if it belongs to what "
    "they asked (checking, testing, finishing or delivering the request), do it now with your tools "
    "and report the result; if it is outside the request, state it in one line as a possible "
    "follow-up, without a question. Then finish again.")


def asks_back(text: str) -> bool:
    """True when the closing paragraph asks the person whether to do more work."""
    paragraphs = [part for part in re.split(r"\n\s*\n", str(text or "").strip()) if part.strip()]
    return bool(paragraphs) and bool(_ASK_BACK.search(paragraphs[-1][-600:]))

PUBLISH_SYSTEM = {
    "commit": (
        "\nPublishing for this chat: commit. When the runtime reports that your checks pass it asks you "
        "to commit: commit inside each repository whose files you changed (for a submodule, inside the "
        "submodule) with a message that names the task. Leave the parent repository's submodule pointer "
        "alone. The runtime verifies the commit itself."),
    "push": (
        "\nPublishing for this chat: commit and push. When the runtime reports that your checks pass it "
        "asks you to publish: commit inside each repository whose files you changed (for a submodule, "
        "inside the submodule) with a message that names the task, then push each of those commits to "
        "that repository's main branch: `git -C <repo> fetch origin`, rebase onto origin/main if it moved, "
        "then `git -C <repo> push origin HEAD:refs/heads/main`. If that push has no credentials (publickey or "
        "authentication refused) and the PushWithCompanyCredential tool is available, push with it instead, "
        "naming a GitHub token from ListCompanyCredentials (usually GITHUB_TOKEN). Never ask for or copy a token. "
        "Leave the parent repository's submodule pointer alone. "
        "A push to main starts the repository's CI deploy. The runtime verifies the commit and the push itself."),
}

MAX_CRITERIA = 12
MAX_ATTEMPTS = 8
STALL_LIMIT = 2
MAX_REPLANS = 1
MAX_REVIEWS = 2
MAX_PUBLISH_ATTEMPTS = 3
CHECK_SECONDS = 600.0
OUTPUT_TAIL = 3000
DIFF_LIMIT = 60000
# One file's share of the review diff, so a big file cannot push the others out of it.
FILE_DIFF_LIMIT = 15000
# Generated dependency locks: their diff is noise to a reviewer and can fill the whole
# budget. On 2026-12-13 a jsdom entry in package-lock.json took it all, the review saw no
# TaskCard.tsx or worker change, and blocked a task whose six checks passed.
LOCK_FILES = frozenset({"package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "bun.lockb",
                        "uv.lock", "poetry.lock", "Pipfile.lock", "Cargo.lock", "go.sum", "composer.lock",
                        "Gemfile.lock"})


def review_diff(text: str) -> str:
    """The review diff without lock files and repeated files, each file cut to its share.

    A submodule's changes appear twice (in its own repository and, with --submodule=diff, in the
    superproject); the second copy is dropped."""
    import hashlib

    out, seen = [], set()
    for section in re.split(r"(?m)^(?=diff --git |# )", text or ""):
        if not section.startswith("diff --git "):
            if section.strip():
                out.append(section)
            continue
        header, _, body = section.partition("\n")
        path = header.rsplit(" b/", 1)[-1].strip()
        if path.rsplit("/", 1)[-1] in LOCK_FILES:
            out.append(f"{header}\n(lock file changed, {body.count(chr(10))} diff lines not shown)\n")
            continue
        digest = hashlib.sha256(re.sub(r"(?m)^(?:diff --git|index|---|\+\+\+) .*$", "", body).encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        if len(section) > FILE_DIFF_LIMIT:
            section = section[:FILE_DIFF_LIMIT] + f"\n... ({len(section) - FILE_DIFF_LIMIT} more characters of this file not shown)\n"
        out.append(section)
    return "".join(out)
_ID = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")
# A check that cannot fail proves nothing.
_TRIVIAL = re.compile(r"^\s*(?:true|:|exit\s+0|echo(?:\s.*)?|printf(?:\s.*)?)\s*;?\s*$", re.S)


def _tail(text: str, limit: int = OUTPUT_TAIL) -> str:
    text = str(text or "")
    return text if len(text) <= limit else "[...]\n" + text[-limit:]


# Read-only tool calls a turn may make before it records a plan.
READS_BEFORE_PLAN = int(os.environ.get("LEDGER_READS_BEFORE_PLAN", "40"))
# Read-only tool calls a turn may make after the plan, or after its last change, before it changes something.
READS_BEFORE_CHANGE = int(os.environ.get("LEDGER_READS_BEFORE_CHANGE", "40"))


@dataclass
class Ledger:
    goal: str
    criteria: list[dict]
    steps: list[str]
    size: str


@dataclass
class LedgerTurn:
    """Per-turn state. A new instance is made for every agent turn."""

    workspace: str = ""
    ledger: Ledger | None = None
    original: list[dict] | None = None
    replans: list[str] = field(default_factory=list)
    attempts: int = 0
    best: int = -1
    stalls: int = 0
    reviews: int = 0
    wrote: bool = False
    written: set[str] = field(default_factory=set)
    last: dict[str, tuple[bool, str]] = field(default_factory=dict)
    review_note: str = ""
    # The chat's Publish setting: off, commit, or push (commit and push to main).
    publish: str = "off"
    started: float = field(default_factory=time.time)
    approved: bool = False
    publish_attempts: int = 0
    published: dict[str, tuple[bool, str]] = field(default_factory=dict)
    # With Publish off: what git shows the agent did anyway (uncommitted, committed, pushed).
    unpublished_state: str = ""
    asked_back: bool = False
    # Tool calls made before a plan was recorded (reading the code).
    reads_before_plan: int = 0
    # Read-only tool calls since the last change (after the plan).
    reads_since_change: int = 0

    # The ApiAgent loop calls tools(), system(), handles(), call(), before_tool() and finish().

    def tools(self) -> dict:
        return {"Ledger": LEDGER_TOOL}

    def system(self) -> str:
        return SYSTEM + PUBLISH_SYSTEM.get(self.publish, "")

    def handles(self, name: str) -> bool:
        return name == "Ledger"

    def call(self, name: str, arguments: dict) -> str:
        action = arguments.get("action")
        if action == "show":
            return self._show()
        if action not in {"plan", "replan"}:
            return "Error: LEDGER_INVALID: action must be plan, replan or show."
        if action == "plan" and self.ledger and (self.attempts or self.wrote):
            return "Error: LEDGER_EXISTS: the plan is recorded; use action=replan with a reason to change it."
        if action == "replan":
            if not self.ledger:
                return "Error: LEDGER_INVALID: record the plan with action=plan first."
            if len(self.replans) >= MAX_REPLANS:
                return "Error: LEDGER_REPLAN_LIMIT: the plan was already revised once."
            reason = str(arguments.get("reason") or "").strip()
            if not reason:
                return "Error: LEDGER_INVALID: replan needs a reason."
        try:
            ledger = self._parse(arguments)
        except ValueError as error:
            return f"Error: LEDGER_INVALID: {error}"
        if action == "replan":
            self.replans.append(str(arguments.get("reason")).strip()[:500])
            self.stalls, self.best = 0, -1
        else:
            self.original = [dict(item) for item in ledger.criteria]
        self.ledger = ledger
        checks = sum(1 for item in ledger.criteria if item["check"])
        manual = [item["id"] for item in ledger.criteria if not item["check"]]
        note = ""
        if manual:
            # A null check is handed to the person; "site responds 200" was (TAGGY-3574, 2026-12-11).
            note = (f" Criteria {', '.join(manual)} have no check, so the person must check them by hand. If a "
                    "command can prove one (curl a URL, run a test or build, ask git or an API), call Ledger "
                    "with action=plan again now, before any change, with that check.")
        return (f"Ledger recorded: {len(ledger.criteria)} criteria, {checks} checked by the runtime, "
                f"size {ledger.size}. Do the work now; the runtime runs the checks when you finish." + note)

    def before_tool(self, name: str, arguments: dict) -> str | None:
        if name in {"Write", "Edit"}:
            writes = True
            path = str(arguments.get("file_path") or "")
            if path:
                self.written.add(path)
        elif name == "Bash":
            from .channel_coordination import shell_effect
            from .runtime_profiles import is_verification_command
            command = str(arguments.get("command") or "")
            writes = shell_effect(command) != "READ_ONLY" and not is_verification_command(command)
        else:
            writes = False
        if writes and not self.ledger:
            # Say which commands need no plan: an agent that only meant to read retried the
            # same refused search 19 times (TAGGY-3557, 2026-12-10).
            return ("Error: LEDGER_PLAN_REQUIRED: this command may change files, so call Ledger with "
                    "action=plan (goal, criteria with check commands, steps, size) first. Retrying it "
                    "unchanged is refused again. Reading needs no plan: ls, cat, grep, rg, find, "
                    "sed -n, head, wc, git status/log/diff/show, and pipes of these (find | xargs grep).")
        if not self.ledger and not writes and name != "Ledger":
            self.reads_before_plan += 1
            if self.reads_before_plan > READS_BEFORE_PLAN:
                # TAGGY-3579 (2026-12-13): 166 reads in 30 minutes, no plan and no edit, then the
                # context handoff; the successor started reading again.
                return (f"Error: LEDGER_PLAN_DUE: {self.reads_before_plan - 1} reads and no plan yet. Call "
                        "Ledger with action=plan now from what you already know (goal, criteria with check "
                        "commands, steps, size), then make the change. Reading resumes after the plan; a "
                        "wrong guess is corrected later with action=replan.")
        if self.ledger and name != "Ledger":
            self.reads_since_change = 0 if writes else self.reads_since_change + 1
            if self.reads_since_change > READS_BEFORE_CHANGE:
                # TAGGY-3579 (2026-12-13): after the plan, 160 reads and no edit; each context
                # compaction dropped the files and the agent read the same ones again (12 times).
                return (f"Error: LEDGER_CHANGE_DUE: {self.reads_since_change - 1} reads since the plan or the last "
                        "change, and nothing changed. Make the change now with Edit or Write. Do not read whole "
                        "files again: read only the lines you are about to change (sed -n 'a,bp' file, "
                        "grep -n). Reading resumes after a change.")
        self.wrote = self.wrote or writes
        return None

    async def finish(self, text: str, run, ask, emit, model: str = ""):
        """Decide what the agent's final answer means.

        Returns ("accept", text), ("continue", feedback for the agent) or ("stop", ModelResult).
        run(command, seconds) runs a command through the same guarded Bash path as the agent;
        ask(messages) is one model call without tools.
        """
        from .language_models.contracts import ModelResult

        if not self.asked_back and asks_back(text):
            self.asked_back = True
            emit("activity", {"text": "Ledger: the answer asked the person to decide; doing it instead"})
            return "continue", ASK_BACK_FEEDBACK
        if not self.ledger:
            if not self.wrote:
                return "accept", text
            return "continue", ("You changed files without a ledger. Call Ledger with action=plan "
                                "describing what you changed and how to check it, then finish again.")
        self.attempts += 1
        results: dict[str, tuple[bool, str]] = {}
        for item in self.ledger.criteria:
            if not item["check"]:
                continue
            output = run(item["check"], CHECK_SECONDS)
            if isinstance(output, ModelResult) and output.error_code == "tool_timed_out":
                output = "Error: the check did not finish in time."
            if isinstance(output, ModelResult):
                return "stop", output
            output = str(output)
            if output.startswith("Error: tool 'Bash' is not permitted"):
                return "stop", ModelResult("blocked", self._report(text, results, "BLOCKED: this runtime cannot "
                                           "run the ledger checks (no shell)."), error_code="LEDGER_CHECKS_UNAVAILABLE")
            results[item["id"]] = (not output.startswith("Error:") and "[exit code " not in output, output)
        self.last = results
        passed = sum(1 for ok, _ in results.values() if ok)
        failing = [key for key, (ok, _) in results.items() if not ok]
        emit("activity", {"text": f"Ledger: {passed} of {len(results)} checks passed (attempt {self.attempts})"})
        if not failing:
            if self.ledger.size == "large" and not self.approved:
                verdict = await self._review(text, run, ask, emit, model)
                if verdict is not None:
                    if self.reviews >= MAX_REVIEWS:
                        return "stop", ModelResult("blocked", self._report(
                            text, results, "BLOCKED: the independent review still asks for changes:\n" + verdict),
                            error_code="LEDGER_REVIEW_REJECTED")
                    return "continue", ("All checks pass, but the independent review asks for changes. "
                                        "Address them, then finish again:\n" + verdict)
                self.approved = True
            if self.publish in PUBLISH_SYSTEM and self.wrote:
                outcome = self._publish(text, results, run, emit)
                if outcome is not None:
                    return outcome
            elif self.publish == "off" and self.wrote:
                self.unpublished_state = self._git_outcome(run)
            return "accept", self._report(text, results, None)
        if self.attempts >= MAX_ATTEMPTS:
            return "stop", ModelResult("blocked", self._report(text, results, f"BLOCKED: checks still fail after "
                                       f"{self.attempts} attempts."), error_code="LEDGER_ATTEMPTS_EXHAUSTED")
        if passed > self.best:
            self.best, self.stalls = passed, 0
        else:
            self.stalls += 1
        details = "\n\n".join(f"Criterion {key} failed: `{self._check(key)}`\n{_tail(results[key][1])}"
                              for key in failing)
        if self.stalls >= STALL_LIMIT:
            if len(self.replans) >= MAX_REPLANS:
                return "stop", ModelResult("blocked", self._report(text, results, "BLOCKED: no progress after "
                                           "re-planning."), error_code="LEDGER_STALLED")
            return "continue", (f"No progress in {self.stalls} attempts: the same checks keep failing. "
                                "Step back, call Ledger with action=replan and a reason, try a different "
                                "approach, then finish again.\n\n" + details)
        return "continue", (f"The runtime ran your checks: {passed} of {len(results)} pass. Fix the failures, "
                            "then finish again.\n\n" + details)

    def _publish(self, text, results, run, emit):
        """Verify the commit (and push) the Publish setting asks for. None when it is done."""
        from .language_models.contracts import ModelResult

        steps = [("committed", self._committed_check())]
        if self.publish == "push":
            steps.append(("pushed", self._pushed_check()))
        self.published = {}
        for key, command in steps:
            output = run(command, CHECK_SECONDS)
            if isinstance(output, ModelResult) and output.error_code == "tool_timed_out":
                output = "Error: the check did not finish in time."
            if isinstance(output, ModelResult):
                return "stop", output
            output = str(output)
            ok = not output.startswith("Error:") and "[exit code " not in output
            self.published[key] = (ok, output)
            if not ok:
                break
        if all(ok for ok, _ in self.published.values()) and len(self.published) == len(steps):
            self.push_verified = self.publish == "push"
            emit("activity", {"text": "Ledger: " + ("committed and pushed" if self.publish == "push" else "committed")
                              + ", verified by the runtime"})
            return None
        self.publish_attempts += 1
        key, (_ok, output) = next((key, value) for key, value in self.published.items() if not value[0])
        if self.publish_attempts >= MAX_PUBLISH_ATTEMPTS:
            return "stop", ModelResult("blocked", self._report(
                text, results, f"BLOCKED: publishing did not complete ({key} check failed)."),
                error_code="LEDGER_PUBLISH_FAILED")
        emit("activity", {"text": f"Ledger: publishing not complete ({key})"})
        task = ("commit your changes" if self.publish == "commit"
                else "commit your changes and push them to main")
        return "continue", (f"All checks pass{' and the review approved' if self.approved else ''}. Publishing "
                            f"is on for this chat: {task} as described in your instructions, then finish "
                            f"again. The runtime's {key} check says:\n{_tail(output)}")

    def _git_outcome(self, run) -> str:
        """With Publish off the person may still ask the agent to commit or push: read what git shows."""
        from .language_models.contracts import ModelResult

        def passes(command):
            output = run(command, CHECK_SECONDS)
            return (not isinstance(output, ModelResult) and not str(output).startswith("Error:")
                    and "[exit code " not in str(output))

        if not passes(self._committed_check()):
            # A verification turn writes nothing but still runs commands that count as writes
            # (git fetch); its footer said "the changes are left uncommitted" (TAGGY-3574).
            return "uncommitted" if _has_changes(self._diff(run)) else "unchanged"
        return "pushed" if passes(self._pushed_check()) else "committed"

    def _nested_repos(self) -> str:
        """Shell that prints the workspace and every nested repository, including clones that are not submodules."""
        return (
            "{ echo .; git submodule foreach --quiet --recursive 'echo $displaypath'; "
            "find . -name .git \\( -type d -o -type f \\) ! -path './.git' ! -path '*/node_modules/*' -print "
            "| sed 's|/\\.git$||; s|^\\./||'; } | awk 'NF && !seen[$0]++'"
        )

    def _committed_check(self) -> str:
        """Clean working trees everywhere (submodule pointers aside) and a commit made in this task."""
        nested_status = (
            "for r in $(" + self._nested_repos() + "); do "
            "[ \"$r\" = . ] && continue; "
            "git -C \"$r\" status --porcelain --ignore-submodules=all | sed \"s|^|$r: |\"; "
            "done"
        )
        parent_status = (
            "git status --porcelain --ignore-submodules=all | while IFS= read -r line; do "
            "p=${line#???}; p=${p%/}; "
            "case \"$line\" in \\?\\?\\ *) [ -e \"$p/.git\" ] && continue ;; esac; "
            "printf '%s\\n' \"$line\"; done"
        )
        return (f"cd {_quote(self.workspace or '.')} && out=$({{ {parent_status}; "
                "git submodule foreach --quiet --recursive "
                "'git status --porcelain --ignore-submodules=all | sed \"s|^|$displaypath: |\"'; "
                f"{nested_status}; }} 2>&1); "
                "if [ -n \"$out\" ]; then echo 'Uncommitted changes:'; echo \"$out\" | head -n 40; exit 1; fi; "
                + self._new_commit_loop("echo \"$r: committed $(git -C \"$r\" rev-parse --short \"$sha\")\"") +
                "if [ \"$n\" = 0 ]; then echo 'No commit from this task was found.'; exit 1; fi")

    def _pushed_check(self) -> str:
        """Every commit made in this task is on its repository's origin default branch."""
        return (f"cd {_quote(self.workspace or '.')} && fail=0; "
                + self._new_commit_loop(
                    "d=$(git -C \"$r\" symbolic-ref -q --short refs/remotes/origin/HEAD || echo origin/main); "
                    "git -C \"$r\" fetch -q origin 2>/dev/null || { fail=1; continue; }; "
                    "if git -C \"$r\" merge-base --is-ancestor \"$sha\" \"$d\" 2>/dev/null; "
                    "then echo \"$r: $(git -C \"$r\" rev-parse --short \"$sha\") is on $d\"; "
                    "else echo \"$r: $(git -C \"$r\" rev-parse --short \"$sha\") is not on $d\"; fail=1; fi") +
                "if [ \"$n\" = 0 ]; then echo 'No commit from this task was found.'; exit 1; fi; exit $fail")

    def _new_commit_loop(self, body: str) -> str:
        """Shell loop over the repositories (workspace and submodules) whose HEAD was committed in this task."""
        from .task_workspace import task_root

        root = task_root(self.workspace) if self.workspace else None
        if root:
            # Each task worktree has its own HEAD reflog, including nested clones. Ignore branch creation, fetches
            # and fast-forwards, which can introduce another task's commits.
            return (
                "n=0; for r in $(" + self._nested_repos() + "); do "
                'for sha in $(git -C "$r" reflog show --format="%H %gs" HEAD '
                r"| sed -nE 's/^([0-9a-f]+) (commit( \([^)]*\))?|rebase \(pick\)): .*/\1/p'); do "
                'git -C "$r" merge-base --is-ancestor "$sha" HEAD || continue; '
                'n=$((n+1)); ' + body + '; break; done; done; '
            )
        return ("n=0; for r in . $(git submodule foreach --quiet --recursive 'echo $displaypath'); do "
                f"[ \"$(git -C \"$r\" log -1 --format=%ct HEAD 2>/dev/null || echo 0)\" -ge {int(self.started)} ] "
                "|| continue; sha=HEAD; n=$((n+1)); " + body + "; done; ")

    async def _review(self, text, run, ask, emit, model):
        """One fresh, read-only model call. None means approved (or review unavailable)."""
        from .language_models.contracts import ModelResult

        self.reviews += 1
        diff = self._diff(run)
        if not _has_changes(diff):
            # Rejecting what it cannot see only blocks the task (2026-12-10, TAGGY-3573).
            self.review_note = "Independent review did not run (no readable diff of the changes)."
            emit("activity", {"text": "Ledger: " + self.review_note})
            return None
        criteria = "\n".join(
            f"- {item['id']}: {item['text']}" + ("" if item["check"] else " (checked by the person, not here)")
            for item in self.ledger.criteria)
        messages = [
            {"role": "system", "content": (
                "You are an independent code reviewer. You cannot change files. Judge whether the change "
                "meets the goal and criteria and is correct, safe and complete. The changes are uncommitted "
                "on purpose: committing and publishing are not part of this step, so never ask for them. "
                "Criteria marked as checked by the person are verified outside this review, so never ask "
                "for them either, and do not ask for work outside this diff (other copies, branches or "
                "environments). Reply APPROVE on the first line, or CHANGES on the first line followed by "
                "a short numbered list of concrete problems in this diff.")},
            {"role": "user", "content": (
                f"Goal: {self.ledger.goal}\nCriteria:\n{criteria}\n\nAll automated criterion checks pass.\n\n"
                f"Author's summary:\n{_tail(text, 4000)}\n\nDiff:\n{diff}")},
        ]
        usage_id = str(uuid.uuid4())
        emit("model_usage", {"id": usage_id, "model": model, "status": "running"})
        outcome = await ask(messages)
        if isinstance(outcome, ModelResult):
            emit("model_usage", {"id": usage_id, "model": model, "status": outcome.error_code or outcome.status})
            self.review_note = f"Independent review did not run ({outcome.error_code or outcome.status})."
            emit("activity", {"text": "Ledger: " + self.review_note})
            return None
        message, _finish, usage = outcome
        emit("model_usage", {"id": usage_id, "status": "completed", **(usage or {})})
        verdict = str(message.get("content") or "").strip()
        first = verdict.splitlines()[0].strip().upper() if verdict else ""
        if first.startswith("APPROVE"):
            self.review_note = "Independent review: approved."
            emit("activity", {"text": "Ledger: independent review approved"})
            return None
        emit("activity", {"text": "Ledger: independent review asked for changes"})
        return verdict or "The reviewer gave no verdict."

    def _diff(self, run) -> str:
        from .language_models.contracts import ModelResult

        roots, seen, parts = [], set(), []
        folders = dict.fromkeys([path.rsplit("/", 1)[0] or "." for path in sorted(self.written)]
                                + ([self.workspace] if self.workspace else []))
        for folder in folders:
            top = run(f"git -C {_quote(folder)} rev-parse --show-toplevel", 30.0)
            if isinstance(top, ModelResult) or top.startswith("Error:") or "[exit code " in top:
                continue
            top = top.strip().splitlines()[0] if top.strip() else ""
            if top and top not in seen:
                seen.add(top)
                roots.append(top)
        for top in roots:
            # --submodule=diff shows the edits inside a submodule (a website folder, say), where
            # a plain diff only says "Subproject commit ...-dirty" and the reviewer sees nothing.
            # Diff from the commit before this task, so changes it already committed stay visible.
            from .task_workspace import task_root

            if self.workspace and task_root(self.workspace):
                # Inspect each initialized worktree separately. A stale parent gitlink
                # can expand into thousands of unrelated lines with --submodule=diff.
                command = (
                    "git diff HEAD --ignore-submodules=all; "
                    "git reflog show --format='%H %gs' HEAD | "
                    r"sed -nE 's/^([0-9a-f]+) (commit( \([^)]*\))?|rebase \(pick\)): .*/\1/p' | "
                    "sort -u | while read -r sha; do "
                    'git merge-base --is-ancestor "$sha" HEAD && '
                    'git show --format= --ignore-submodules=all "$sha"; done'
                )
                output = run(
                    f"cd {_quote(top)} && {{ {command}; "
                    f"for r in $({self._nested_repos()}); do "
                    '[ "$r" = . ] && continue; '
                    f"(cd \"$r\" && {{ {command}; }}); "
                    "done; }",
                    60.0,
                )
            else:
                output = run(f"cd {_quote(top)} && base=$(git rev-list -n1 --before=@{int(self.started)} HEAD 2>/dev/null); "
                             "git diff \"${base:-HEAD}\" --submodule=diff", 60.0)
            if not isinstance(output, ModelResult) and not output.startswith("Error:"):
                parts.append(f"# {top}\n{output}")
            created = run(f"cd {_quote(top)} && {{ git ls-files --others --exclude-standard; "
                          "git submodule foreach --quiet --recursive "
                          "'git ls-files --others --exclude-standard | sed \"s|^|$displaypath/|\"'; }"
                          " | head -n 40 | while IFS= read -r f; do echo \"+++ new file: $f\"; head -c 3000 \"$f\"; echo; done",
                          60.0)
            if not isinstance(created, ModelResult) and created.strip() and not created.startswith("Error:"):
                parts.append(f"# {top} (new, untracked files)\n{created}")
        return review_diff("\n".join(parts))[:DIFF_LIMIT]

    def _check(self, key: str) -> str:
        return next((item["check"] for item in self.ledger.criteria if item["id"] == key), "")

    def _show(self) -> str:
        if not self.ledger:
            return "No ledger recorded yet."
        return json.dumps({"goal": self.ledger.goal, "criteria": self.ledger.criteria, "steps": self.ledger.steps,
                           "size": self.ledger.size, "attempts": self.attempts, "replans": self.replans,
                           "last_results": {key: ok for key, (ok, _) in self.last.items()}}, indent=1)

    def _report(self, text: str, results: dict, headline: str | None) -> str:
        lines = ["", "Ledger (Plan, Build, Verify), checked by the runtime:"]
        for item in self.ledger.criteria:
            if not item["check"]:
                lines.append(f"- [for you to check] {item['id']}: {item['text']}")
            elif item["id"] in results:
                ok, output = results[item["id"]]
                lines.append(f"- [{'pass' if ok else 'FAIL'}] {item['id']}: {item['text']} (`{item['check']}`)")
                if not ok:
                    lines.append("  " + _tail(output, 600).replace("\n", "\n  "))
            else:
                lines.append(f"- [not run] {item['id']}: {item['text']}")
        if self.replans:
            lines.append("Re-planned: " + "; ".join(self.replans))
        before = {(item["id"], item["text"], item["check"]) for item in self.original or []}
        after = {(item["id"], item["text"], item["check"]) for item in self.ledger.criteria}
        if self.original is not None and before != after:
            lines.append("Criteria changed during the task. Originally: " + "; ".join(
                f"{key}: {label}" + (f" (`{check}`)" if check else "") for key, label, check in sorted(before, key=str)))
        note = getattr(self, "review_note", "")
        if note:
            lines.append(note)
        for key, (ok, output) in self.published.items():
            lines.append(f"- [{'pass' if ok else 'FAIL'}] {key}: " + _tail(output, 600).strip().replace("\n", "; "))
        later = getattr(self, "publish_after_review", "off")
        if self.publish == "off" and self.wrote and self.unpublished_state != "unchanged":
            # Footer lines state what git shows, not only the setting: after an asked-for commit
            # and push it still said "left uncommitted" (TAGGY-3557, 2026-12-10). "pushed" means on
            # the main line; a push to a task branch is a commit that is not there yet.
            if later in {"commit", "push"}:
                lines.append({
                    "committed": "Committed; not on the main branch yet.",
                    "pushed": "Committed and pushed to the main branch.",
                }.get(self.unpublished_state, "Not committed yet: after the Reviewer approves, the Crew commits"
                      + (" and pushes." if later == "push" else ".")))
            else:
                lines.append({
                    "committed": "Publish is off for this chat; the changes were committed on request, "
                                 "not on the main branch yet.",
                    "pushed": "Publish is off for this chat; the changes were committed and pushed on request.",
                }.get(self.unpublished_state, "Publish is off for this chat: the changes are left uncommitted."))
        report = "\n".join(lines)
        return f"{headline}\n\n{text}\n{report}" if headline else f"{text}\n{report}"

    @staticmethod
    def _parse(arguments: dict) -> Ledger:
        goal = str(arguments.get("goal") or "").strip()
        if not goal:
            raise ValueError("goal is required")
        raw = arguments.get("criteria")
        if not isinstance(raw, list) or not raw:
            raise ValueError("at least one criterion is required")
        if len(raw) > MAX_CRITERIA:
            raise ValueError(f"at most {MAX_CRITERIA} criteria")
        criteria, ids = [], set()
        for entry in raw:
            if not isinstance(entry, dict):
                raise ValueError("each criterion is an object with id, text and check")
            key = str(entry.get("id") or "").strip()
            label = str(entry.get("text") or "").strip()
            check = entry.get("check")
            check = str(check).strip() if isinstance(check, str) and check.strip() else None
            if not _ID.match(key) or key in ids:
                raise ValueError(f"criterion id {key!r} must be unique letters, digits, dot, dash or underscore")
            if not label:
                raise ValueError(f"criterion {key} needs a text")
            if check and (len(check) > 1000 or _TRIVIAL.match(check)):
                raise ValueError(f"criterion {key}: the check must be a real command that can fail")
            ids.add(key)
            criteria.append({"id": key, "text": label[:500], "check": check})
        steps = arguments.get("steps") or []
        if not isinstance(steps, list):
            raise ValueError("steps must be a list")
        size = arguments.get("size") or "small"
        if size not in {"small", "large"}:
            raise ValueError("size must be small or large")
        return Ledger(goal[:2000], criteria, [str(step)[:500] for step in steps[:30]], size)


def _quote(path: str) -> str:
    import shlex
    return shlex.quote(path)


def _has_changes(diff: str) -> bool:
    """True when the diff shows file content, not only headers or a dirty submodule pointer."""
    for line in diff.splitlines():
        if line.startswith("+++ new file: "):
            return True
        if line[:1] in ("+", "-") and not line.startswith(("+++", "---")) and "Subproject commit" not in line:
            return True
    return False


def ledger_turn_hooks(identity, parameters=None) -> LedgerTurn:
    """The factory the ledger_v1 ExecutionPolicy names: fresh state for every turn."""
    publish = (parameters or {}).get("publish", "push")
    return LedgerTurn(workspace=str(getattr(identity, "workspace", "") or ""),
                      publish=publish if publish in PUBLISH_SYSTEM else "off")
