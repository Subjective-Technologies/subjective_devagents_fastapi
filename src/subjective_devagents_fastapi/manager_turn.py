"""Turn hooks of the Manager Strategy (manager_v1).

The Manager's turn gets its team (each teammate's @name and slot) and the rules for handing
work out; it does not change files while a Coder is on the team. A teammate's turn gets the
rules for reporting back to the Manager and does not end by asking the person a question.
A teammate the person addressed directly (stage `direct`) runs without extra rules.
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
    "When the whole request is done and verified, answer the person with the result and its evidence and "
    "@mention no teammate. If only the person can decide something, ask them and @mention no teammate.")

WORKER_SYSTEM = (
    "Manager Strategy: you are {role} in a team led by the Manager {manager}. Your work is in the Manager's "
    "latest message in your assignment. Do that part completely with your tools and verify it. Then reply "
    "with a report for the Manager: what you did, the evidence (commands and their results, commit SHAs, log "
    "lines), and what is still open. Do not give work to other teammates and do not ask the person anything: "
    "the Manager decides the next step.{extra}")

WORKER_EXTRA = {
    "code": " You are the one who changes code; commit and push when the Manager asks for it.",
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
        self.asked_back = False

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
            return MANAGER_SYSTEM.format(team=self.team(), write_rule=rule)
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
        if self.stage in {"manage", "direct"} or self.asked_back:
            return "accept", text
        from .ledger_turn import asks_back
        if asks_back(text):
            # A teammate reports to the Manager; a closing question to the person stalls the team.
            self.asked_back = True
            return "continue", ("Your reply ends with a question. You report to the Manager, who decides: do "
                                "the remaining part now if it belongs to your instructions, otherwise state it "
                                "as open in your report, without a question. Then finish again.")
        return "accept", text
