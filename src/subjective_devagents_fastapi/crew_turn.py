"""Per-stage turn hooks of the Crew strategy (crew_v1).

Each stage is one agent's turn. The hooks give the agent its stage instructions, keep the
read-only stages read-only (Planner, Reviewer), keep the Tester in test files, run the
Builder through the task ledger (its checks are run by the runtime), and verify the Ship
stage's commit and push. The last line of a stage's reply names the next stage; the hooks
ask for it once when it is missing, and the scheduler routes on it.
"""
from __future__ import annotations

import re
import shlex

TEAM = (
    "You work in a Crew: Planner, Tester, Builder and Reviewer pass one task along. The messages of "
    "the earlier stages are in your assignment; build on them instead of redoing them, and write your "
    "reply for the next teammate (name them with @ when you address one). Only the Builder changes "
    "product code, one stage at a time.\n")

STAGE_SYSTEM = {
    "plan": (
        "Crew stage PLAN: you are the Planner. Read the code; do not change any file. Reply with a spec "
        "the team can execute: Goal; Acceptance criteria, numbered, each with a check command that exits 0 "
        "only when it holds (the project's own tests or a precise assertion, run from the workspace); Files "
        "to change and why; Risks. Nobody answers questions during the task: where the request leaves a choice "
        "open, pick what fits it and the existing code and list it under Assumptions. "
        "End with one line: `HANDOFF: test` (new tests first) or `HANDOFF: build` (too small for new tests). "
        "When the change is already built in the workspace and the person only asks to finish or publish it "
        "(commit, push, deploy), do not plan new work: end with `HANDOFF: review`."),
    "test": (
        "Crew stage TEST: you are the Tester. Turn the Planner's acceptance criteria into automated tests in "
        "the project's own framework and test folders. Change only test files. Run them and confirm each "
        "fails because the behaviour is missing, not because of a typo or a broken import. Reply with the "
        "test files, the exact command that runs them, and what each test proves. End with `HANDOFF: build`."),
    "build": (
        "Crew stage BUILD: you are the Builder, the only one who changes product code. Make the Tester's tests "
        "and the Planner's checks pass, and fix every point of the Reviewer if it sent the task back. Never "
        "weaken, skip or delete a test to make it pass. Record the ledger first (use the Planner's criteria "
        "and the Tester's command as checks). If the plan is wrong or impossible, explain why and end with "
        "`HANDOFF: plan`; otherwise end with `HANDOFF: review`."),
    "review": (
        "Crew stage REVIEW: you are the Reviewer. Do not change any file. Read the whole diff of the task's "
        "repositories (`git diff`, `git status` in each, including new files) against the Planner's spec, run "
        "the tests, and look for bugs, unmet criteria, weakened tests and security problems. Send the task back "
        "only for those, in what the task asked for. Hardening ideas, extra test cases, style and edge cases "
        "outside the request are notes after `VERDICT: APPROVE`, not changes. From round 2 of the REVIEW stage "
        "on (your assignment says the round), check that your earlier points were fixed and approve unless a fix "
        "broke something or one of them is still open; raise nothing new of lesser weight. End with exactly "
        "one line: `VERDICT: APPROVE`, or a numbered list of concrete changes followed by `VERDICT: CHANGES`."),
    "ship": (
        "Crew stage SHIP: the Reviewer approved. Do not change code now. Publish the reviewed change: commit "
        "inside each repository whose files changed (for a submodule, inside the submodule) with a message "
        "that names the task{push}. If a push has no credentials and PushWithCompanyCredential is available, "
        "use it. The runtime verifies the result itself. Reply with the commits{pushed}."),
}

MARKERS = {
    "plan": ("HANDOFF", ("test", "build", "review")),
    "review": ("VERDICT", ("approve", "changes")),
}
_TEST_PATH = re.compile(
    r"(^|/)(tests?|__tests__|specs?|e2e|testing|fixtures?)(/|$)|(^|/)test_[^/]*$|_test\.[a-z0-9]+$"
    r"|[._-](test|spec)s?\.[a-z0-9]+$|(^|/)conftest\.py$", re.I)
SHIP_ATTEMPTS = 3
CHECK_SECONDS = 120.0


def marker(text: str, kind: str) -> str | None:
    """The value of the last `KIND: value` line of a reply (bold or code formatting allowed)."""
    found = re.findall(r"^[\s>*`_-]*" + kind + r"[*`_\s]*:[*`_\s]*([A-Za-z]+)", text or "", re.I | re.M)
    return found[-1].lower() if found else None


_GIT_PUSH = re.compile(r"\bgit\b[^|;&\n]*\spush\b")


def _pushes(name: str, arguments: dict) -> bool:
    if name == "PushWithCompanyCredential":
        return True
    return name == "Bash" and bool(_GIT_PUSH.search(str((arguments or {}).get("command") or "")))


def is_test_path(path: str) -> bool:
    return bool(_TEST_PATH.search(str(path or "").replace("\\", "/")))


def _writes(name: str, arguments: dict) -> bool:
    if name in {"Write", "Edit"}:
        return True
    if name != "Bash":
        return False
    from .channel_coordination import shell_effect
    from .runtime_profiles import is_verification_command
    command = str(arguments.get("command") or "")
    return shell_effect(command) != "READ_ONLY" and not is_verification_command(command)


class CrewTurn:
    """Hooks for one Crew stage turn. The ApiAgent loop calls tools(), system(), handles(), call(),
    before_tool() and finish()."""

    def __init__(self, stage: str, workspace: str = "", publish: str = "off"):
        self.stage = stage if stage in STAGE_SYSTEM else "build"
        self.workspace = workspace
        self.publish = publish if publish in {"off", "commit", "push"} else "off"
        self.asked_marker = False
        self.asked_back = False
        self.ship_attempts = 0
        self.ledger = None
        if self.stage == "build":
            from .ledger_turn import LedgerTurn
            # Publishing is its own stage, after the review.
            self.ledger = LedgerTurn(workspace=workspace, publish="off")
            # The footer says what the chat's Publish setting does next, not "Publish is off" (it
            # said that on chats set to push, TAGGY-3575, 2026-12-12).
            self.ledger.publish_after_review = self.publish

    def tools(self) -> dict:
        return self.ledger.tools() if self.ledger else {}

    def system(self) -> str:
        text = STAGE_SYSTEM[self.stage]
        if self.stage == "ship":
            push = self.publish == "push"
            text = text.format(push=(", then push each commit to that repository's main branch (fetch, rebase "
                                     "onto origin/main if it moved, `git -C <repo> push origin HEAD:refs/heads/main`)"
                                     if push else "; do not push"),
                               pushed=" and pushes" if push else "")
        return TEAM + text + ("\n" + self.ledger.system() if self.ledger else "")

    def handles(self, name: str) -> bool:
        return bool(self.ledger and self.ledger.handles(name))

    def call(self, name: str, arguments: dict) -> str:
        return self.ledger.call(name, arguments)

    def before_tool(self, name: str, arguments: dict) -> str | None:
        if self.stage in {"plan", "review"} and _writes(name, arguments):
            role = "Planner" if self.stage == "plan" else "Reviewer"
            return (f"Error: CREW_READ_ONLY: the {role} does not change files. Read and run checks only; "
                    "the Builder makes the changes from your reply.")
        if self.stage == "test" and name in {"Write", "Edit"} and not is_test_path(arguments.get("file_path")):
            return ("Error: CREW_TESTS_ONLY: the Tester changes only test files (tests/, __tests__/, *.test.*, "
                    "*_test.*, test_*). Describe the product change in your reply; the Builder makes it.")
        if self.stage == "ship" and name in {"Write", "Edit"}:
            return "Error: CREW_SHIP_ONLY: the change is reviewed; only commit and push it now."
        if self.stage != "ship" and _pushes(name, arguments):
            # Only Ship publishes, after the Reviewer approved, to main. A Builder told to "push the
            # task branch" pushed one that never reached main (TAGGY-3579, 2026-12-12).
            return ("Error: CREW_PUSH_AT_SHIP: pushing is the Ship stage, after the Reviewer approves, and it "
                    "pushes to main. Finish your stage (commit if you like) and end with your HANDOFF line.")
        if self.ledger:
            return self.ledger.before_tool(name, arguments)
        return None

    async def finish(self, text, run, ask, emit, model: str = ""):
        if self.ledger:
            verdict, value = await self.ledger.finish(text, run, ask, emit, model)
            if verdict != "accept":
                return verdict, value
            text = value
        elif not self.asked_back:
            from .ledger_turn import ASK_BACK_FEEDBACK, asks_back
            # The next role answers, not the person: routing lines aside, no closing question.
            body = "\n".join(line for line in str(text or "").splitlines()
                              if not re.match(r"\s*(?:HANDOFF|VERDICT)\s*:", line, re.I))
            if asks_back(body):
                self.asked_back = True
                return "continue", ASK_BACK_FEEDBACK
        wanted = MARKERS.get(self.stage)
        if wanted and marker(text, wanted[0]) not in wanted[1] and not self.asked_marker:
            self.asked_marker = True
            options = " or ".join(f"`{wanted[0]}: {value.upper() if wanted[0] == 'VERDICT' else value}`"
                                  for value in wanted[1])
            return "continue", f"End your reply with one line: {options}. The Crew routes the task on that line."
        if self.stage == "ship":
            return self._ship(text, run, emit)
        return "accept", text

    # --- ship: the runtime checks the commit and the push itself ------------------------------

    def _ship(self, text, run, emit):
        from .language_models.contracts import ModelResult

        checks = [("committed", self._clean_check())]
        if self.publish == "push":
            checks.append(("pushed", self._pushed_check()))
        for key, command in checks:
            output = run(command, CHECK_SECONDS)
            if isinstance(output, ModelResult):
                return "stop", output
            output = str(output)
            if output.startswith("Error:") or "[exit code " in output:
                self.ship_attempts += 1
                if self.ship_attempts >= SHIP_ATTEMPTS:
                    return "stop", ModelResult("blocked", f"{text}\n\nBLOCKED: publishing did not complete "
                                               f"({key} check failed):\n{output[-1500:]}",
                                               error_code="CREW_SHIP_FAILED")
                emit("activity", {"text": f"Crew: publishing not complete ({key})"})
                return "continue", (f"The runtime's {key} check failed. Finish publishing, then reply again:\n"
                                    f"{output[-1500:]}")
        self.push_verified = self.publish == "push"
        emit("activity", {"text": "Crew: " + ("committed and pushed" if self.publish == "push" else "committed")
                          + ", verified by the runtime"})
        return "accept", text + "\n\nShip (verified by the runtime): " + (
            "committed and pushed to main." if self.publish == "push" else "committed.")

    def _repositories(self) -> str:
        return ("for r in . $(git submodule foreach --quiet --recursive 'echo $displaypath' 2>/dev/null); do ")

    def _clean_check(self) -> str:
        return (f"cd {shlex.quote(self.workspace or '.')} && out=$({{ git status --porcelain --ignore-submodules=all; "
                "git submodule foreach --quiet --recursive "
                "'git status --porcelain --ignore-submodules=all | sed \"s|^|$displaypath: |\"'; } 2>&1); "
                "if [ -n \"$out\" ]; then echo 'Uncommitted changes:'; echo \"$out\" | head -n 40; exit 1; fi; "
                "echo clean")

    def _pushed_check(self) -> str:
        """Every repository of the task folder that has commits of this task has its HEAD on origin.

        A repository whose HEAD is still its base checkout's HEAD has no commit of the task and is
        skipped: the base may carry commits of its own that this task must not push."""
        return (f"cd {shlex.quote(self.workspace or '.')} && fail=0; n=0; " + self._repositories() +
                "c=$(cd \"$r\" && cd \"$(git rev-parse --git-common-dir)\" && pwd); "
                "[ \"$(git -C \"$r\" rev-parse HEAD)\" = \"$(git --git-dir=\"$c\" rev-parse HEAD 2>/dev/null)\" ] && continue; "
                "n=$((n+1)); "
                "d=$(git -C \"$r\" symbolic-ref -q --short refs/remotes/origin/HEAD || echo origin/main); "
                "git -C \"$r\" fetch -q origin 2>/dev/null; "
                "if git -C \"$r\" merge-base --is-ancestor HEAD \"$d\" 2>/dev/null; "
                "then echo \"$r: $(git -C \"$r\" rev-parse --short HEAD) is on $d\"; "
                "else echo \"$r: $(git -C \"$r\" rev-parse --short HEAD) is not on $d\"; fail=1; fi; done; "
                "[ \"$n\" = 0 ] && echo 'No commit of this task to push.'; exit $fail")


def crew_turn_hooks(stage: str):
    """A turn_hooks factory for one stage: fresh state for every turn."""
    def factory(identity, parameters=None):
        return CrewTurn(stage, workspace=str(getattr(identity, "workspace", "") or ""),
                        publish=(parameters or {}).get("publish", "push"))
    return factory
