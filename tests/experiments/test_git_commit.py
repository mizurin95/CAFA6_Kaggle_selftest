"""Run records keep the commit SHA and say when the working tree had uncommitted changes."""
import subprocess

from cafa6.experiments.baseline import current_git_commit


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin:/usr/local/bin"})


def make_repo(path):
    git(path, "init", "-q")
    (path / "a.txt").write_text("x")
    git(path, "add", "a.txt")
    git(path, "commit", "-q", "-m", "init")
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True).stdout.strip()


def test_clean_tree_gives_the_bare_sha(tmp_path, monkeypatch):
    sha = make_repo(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert current_git_commit() == sha


def test_modified_tracked_file_marks_the_sha_dirty(tmp_path, monkeypatch):
    sha = make_repo(tmp_path)
    (tmp_path / "a.txt").write_text("changed")
    monkeypatch.chdir(tmp_path)
    assert current_git_commit() == f"{sha}-dirty"


def test_untracked_files_do_not_make_the_sha_dirty(tmp_path, monkeypatch):
    sha = make_repo(tmp_path)
    (tmp_path / "scratch.log").write_text("noise")
    monkeypatch.chdir(tmp_path)
    assert current_git_commit() == sha


def test_outside_a_repository_it_is_unknown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert current_git_commit() == "unknown"
