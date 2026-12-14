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


def test_nested_clone_counts_across_turns_and_does_not_dirty_the_parent(tmp_path):
    parent = tmp_path / "base"
    parent.mkdir()

    def git(cwd, *args):
        subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)

    def check(command):
        return subprocess.run(["bash", "-c", command], capture_output=True, text=True)

    git(parent, "init", "-b", "main")
    git(parent, "config", "user.name", "Test")
    git(parent, "config", "user.email", "test@example.org")
    git(parent, "commit", "--allow-empty", "-m", "parent start")
    git(parent, "init", "--bare", "-b", "main", str(tmp_path / "origin"))
    git(parent, "remote", "add", "origin", str(tmp_path / "origin"))
    git(parent, "push", "origin", "main")
    tree = tmp_path / ".worktrees" / "glass"
    git(parent, "worktree", "add", "-b", "task/glass", str(tree))

    source = tmp_path / "app-source"
    source.mkdir()
    git(source, "init", "-b", "main")
    git(source, "config", "user.name", "Test")
    git(source, "config", "user.email", "test@example.org")
    git(source, "commit", "--allow-empty", "-m", "clone start")
    origin = tmp_path / "app-origin"
    git(source, "init", "--bare", "-b", "main", str(origin))
    git(source, "remote", "add", "origin", str(origin))
    git(source, "push", "origin", "main")
    nested = tree / "virtuaglass_app"
    git(tree, "clone", str(origin), str(nested))
    git(nested, "config", "user.name", "Test")
    git(nested, "config", "user.email", "test@example.org")

    later = LedgerTurn(workspace=str(tree), started=time.time() + 600)
    before = check(later._committed_check())
    assert before.returncode != 0, before.stdout + before.stderr

    (nested / "menu").write_text("Home\n")
    git(nested, "add", "menu")
    git(nested, "commit", "-m", "trim desktop menu")
    committed = check(later._committed_check())
    assert committed.returncode == 0, committed.stdout + committed.stderr
    assert "virtuaglass_app: committed" in committed.stdout
    pushed = check(later._pushed_check())
    assert pushed.returncode != 0
    git(nested, "push", "origin", "HEAD:main")
    pushed = check(later._pushed_check())
    assert pushed.returncode == 0, pushed.stdout + pushed.stderr

    (nested / "menu").write_text("Home\nPrivacy\n")
    dirty = check(later._committed_check())
    assert dirty.returncode != 0
    assert "Uncommitted changes:" in dirty.stdout
