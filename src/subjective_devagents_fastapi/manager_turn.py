"""Turn hooks of the Manager Strategy (manager_v1).

The Manager's turn gets its team (each teammate's @name and slot) and the rules for handing
work out; it does not change files while a Coder is on the team. A teammate's turn gets the
rules for reporting back to the Manager and does not end by asking the person a question.
A teammate the person addressed directly (stage `direct`) runs without extra rules.

The chat's Publish setting (default: commit and push to main) is part of "done": when the
Manager answers the person, the runtime checks the task folder itself, and a change that is not
committed (and pushed) goes back to the Manager to hand to the Coder, never to the person.
"""
from __future__ import annotations

SLOT_LABELS = (('coder', 'Coder'), ('tester', 'Tester'), ('logs', 'Logs agent'))

MANAGER_SYSTEM = (
    "Manager Strategy: you are the Manager and you own this task until the person's request is done. "
    "Your team: {team}. "
    "To give a teammate work, write its exact @name followed by precise instructions: what to do, where "
    "(repository, files, service), and what evidence to report back (commands run with their results, commit "
    "SHAs, log lines, URLs checked). Give work to one teammate per reply; its report comes back to you and you "
    "decide the next step: more work, a fix, a test, a log check, or the answer to the person. Check each report "
    "against its evidence and send the work back when evidence is missing or a check failed. You may read files "
    "and run read-only commands to check things yourself; {write_rule} "
    "Nobody answers questions while the task runs: where the request leaves a choice open, decide what fits it "
    "and the existing code and say what you assumed. {publish_rule} "
    "When the whole request is done, verified{published}, answer the person with the result and its evidence "
    "and @mention no teammate.")

PUBLISH_RULES = {
    "push": ("This chat publishes to production: the task is done only when the change is committed in each "
             "repository it touched and pushed to main (a push to main starts the repository's CI deploy; nobody "
             "restarts or deploys by hand). Tell the Coder to commit and push to main as part of the work, or as "
             "its own step once the change is verified; never tell a teammate not to commit or push, and never "
             "ask the person whether to commit, push or deploy.", ", committed and pushed"),
    "commit": ("This chat commits but does not push: the task is done only when the change is committed in each "
               "repository it touched. Tell the Coder to commit; nobody pushes.", " and committed"),
    "off": ("This chat leaves changes uncommitted: nobody commits or pushes.", ""),
}
PUBLISH_ATTEMPTS = 2

WORKER_SYSTEM = (
    "Manager Strategy: you are {role} in a team led by the Manager {manager}. Your work is in the Manager's "
    "latest message in your assignment. Do that part completely with your tools and verify it. Then reply "
    "with a report for the Manager: what you did, the evidence (commands and their results, commit SHAs, log "
    "lines), and what is still open. Do not give work to other teammates and do not ask the person anything: "
    "the Manager decides the next step.{extra}")

WORKER_EXTRA = {
    "code": " You are the one who changes code; commit and push when the Manager asks for it. If a push has no "
            "credentials and PushWithCompanyCredential is available, use it.",
    "test": " Run the tests you write or are asked to run, and report each result exactly.",
    "logs": " Read logs, telemetry and deployment status; quote the decisive lines with their timestamps.",
}

ROLE_NAMES = {"code": "the Coder", "test": "the Tester", "logs": "the Logs agent", "work": "a teammate"}


def _name(roster, agent):
    for member, names in roster or ():
        if member == agent and names:
            return "@" + str(names[0]).lstrip("@")
    return agent or "the Manager"


class ManagerTurn:
    """Hooks for one Manager Strategy turn (tools, system, handles, call, before_tool, finish)."""

    def __init__(self, stage: str, assignment=None, workspace: str = ""):
        self.stage = stage
        self.workspace = workspace
        self.parameters = dict(getattr(assignment, "parameters", ()) or ())
        self.roster = tuple(getattr(assignment, "roster", ()) or ())
        members = {agent for agent, _names in self.roster}
        self.coder = self.parameters.get("coder") if self.parameters.get("coder") in members else None
        publish = self.parameters.get("publish", "push")
        self.publish = publish if publish in PUBLISH_RULES else "off"
        self.asked_back = False
        self.publish_asks = 0

    def team(self) -> str:
        manager = self.parameters.get("manager")
        slots = {self.parameters.get(slot): label for slot, label in SLOT_LABELS if self.parameters.get(slot)}
        rows = [f"{_name(self.roster, agent)} ({slots.get(agent, 'teammate')})"
                for agent, _names in self.roster if agent != manager]
        return ", ".join(rows) or "no teammates yet (do the work yourself)"

    def tools(self) -> dict:
        return {}

    def system(self) -> str:
        if self.stage == "manage":
            rule = ("do not change files yourself: the Coder does that." if self.coder else
                    "no Coder is on the team, so you may change files yourself.")
            publish_rule, published = PUBLISH_RULES[self.publish]
            return MANAGER_SYSTEM.format(team=self.team(), write_rule=rule, publish_rule=publish_rule,
                                         published=published)
        if self.stage == "direct":
            return ""
        return WORKER_SYSTEM.format(role=ROLE_NAMES.get(self.stage, "a teammate"),
                                    manager=_name(self.roster, self.parameters.get("manager")),
                                    extra=WORKER_EXTRA.get(self.stage, ""))

    def handles(self, name: str) -> bool:
        return False

    def call(self, name: str, arguments: dict) -> str:
        raise KeyError(name)

    def before_tool(self, name: str, arguments: dict) -> str | None:
        if self.stage == "manage" and self.coder:
            from .crew_turn import _writes
            if _writes(name, arguments or {}):
                return (f"Error: MANAGER_DELEGATES: the Manager does not change files. Give this change to "
                        f"{_name(self.roster, self.coder)} with exact instructions in your reply.")
        return None

    async def finish(self, text, run, ask, emit, model: str = ""):
        if self.stage == "manage":
            return self._manager_finish(text, run, emit)
        if self.stage == "direct" or self.asked_back:
            return "accept", text
        from .ledger_turn import asks_back
        if asks_back(text):
            # A teammate reports to the Manager; a closing question to the person stalls the team.
            self.asked_back = True
            return "continue", ("Your reply ends with a question. You report to the Manager, who decides: do "
                                "the remaining part now if it belongs to your instructions, otherwise state it "
                                "as open in your report, without a question. Then finish again.")
        return "accept", text

    # --- the Manager's answer to the person: the runtime checks the Publish setting -----------

    def _manager_finish(self, text, run, emit):
        from .schedulers.manager_v1 import mentioned
        manager = self.parameters.get("manager")
        if self.publish == "off" or not self.workspace or mentioned(text, self.roster, exclude=(manager,)):
            # Off, or the Manager hands work to a teammate: nothing to check yet.
            return "accept", text
        from .crew_turn import CHECK_SECONDS, CrewTurn
        from .language_models.contracts import ModelResult
        probe = CrewTurn("ship", workspace=self.workspace, publish=self.publish)
        checks = [("committed", probe._clean_check())]
        pushed_output = ""
        if self.publish == "push":
            checks.append(("pushed", probe._pushed_check()))
        for key, command in checks:
            output = run(command, CHECK_SECONDS)
            if isinstance(output, ModelResult):
                return "stop", output
            output = str(output)
            if not (output.startswith("Error:") or "[exit code " in output):
                if key == "pushed":
                    pushed_output = output
                continue
            self.publish_asks += 1
            if self.publish_asks > PUBLISH_ATTEMPTS:
                return "stop", ModelResult("blocked", f"{text}\n\nBLOCKED: publishing did not complete "
                                           f"({key} check failed):\n{output[-1500:]}",
                                           error_code="MANAGER_PUBLISH_FAILED")
            emit("activity", {"text": f"Manager Strategy: the task is not {key} yet"})
            action = "commit inside each repository with changes (for a submodule, inside the submodule)" + (
                " and push to main" if self.publish == "push" else "")
            who = (f"Hand this to {_name(self.roster, self.coder)} now with its @name: {action}, then report the "
                   f"commit SHAs{' and the push' if self.publish == 'push' else ''}." if self.coder else
                   f"No Coder is on the team: {action} yourself, then answer again.")
            return "continue", (f"The runtime checked the task folder: the change is not {key} yet, and this "
                                f"chat's Publish setting requires it before the task is done.\n{output[-1500:]}\n"
                                f"{who} Do not ask the person.")
        if self.publish == "push" and "No commit of this task to push." not in pushed_output:
            emit("activity", {"text": "Manager Strategy: committed and pushed, verified by the runtime"})
            return "accept", text + "\n\nPublish (verified by the runtime): committed and pushed to main."
        return "accept", text
