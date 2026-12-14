import subprocess
import time

from subjective_devagents_fastapi.ledger_turn import LedgerTurn


def test_publish_across_turns(tmp_path):
    repo = tmp_path / "base"
    repo.mkdir(parents=True)

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    def check(command):
        return subprocess.run(["bash", "-c", command], capture_output=True).returncode

    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.org")
    git("commit", "--allow-empty", "-m", "unrelated starting point")
    git("init", "--bare", "-b", "main", str(tmp_path / "origin"))
    git("remote", "add", "origin", str(tmp_path / "origin"))
    git("push", "origin", "main")
    tree = tmp_path / ".worktrees" / "glass"
    git("worktree", "add", "-b", "task/glass", str(tree))
    repo = tree
    later = LedgerTurn(workspace=str(repo), started=time.time() + 600)
    assert check(later._committed_check()) != 0
    (repo / "menu").write_text("Home")
    git("add", "menu")
    git("commit", "-m", "trim desktop menu")
    assert check(later._committed_check()) == 0
    assert check(later._pushed_check()) != 0
    git("push", "origin", "HEAD:main")
    assert check(later._pushed_check()) == 0
