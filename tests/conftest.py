import subprocess

import pytest


@pytest.fixture
def git_repo(tmp_path):
    """A throwaway git checkout with one commit, for code-version capture."""
    repo = tmp_path / "repo"
    repo.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    run("init", "-q", "-b", "main")
    run("config", "user.email", "test@example.invalid")
    run("config", "user.name", "test")
    (repo / "a.txt").write_text("hello\n")
    run("add", "a.txt")
    run("commit", "-q", "-m", "init")
    return repo
