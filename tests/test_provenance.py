import hashlib
import subprocess

from bank_churn import provenance


def test_sha256_file_matches_hashlib(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"hello bank")
    assert provenance.sha256_file(p) == hashlib.sha256(b"hello bank").hexdigest()


def test_sha256_file_streams_large_files(tmp_path):
    p = tmp_path / "big.bin"
    payload = b"x" * (3 * (1 << 20) + 17)
    p.write_bytes(payload)
    assert provenance.sha256_file(p, chunk_size=1000) == hashlib.sha256(payload).hexdigest()


def test_one_changed_byte_changes_hash(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"abc")
    b.write_bytes(b"abd")
    assert provenance.sha256_file(a) != provenance.sha256_file(b)


def test_sha256_text_is_deterministic():
    assert provenance.sha256_text("x") == provenance.sha256_text("x")
    assert provenance.sha256_text("x") != provenance.sha256_text("y")


def test_utc_now_iso_is_timezone_aware():
    assert provenance.utc_now_iso().endswith("+00:00")


def test_git_info_outside_repo_is_unknown(tmp_path):
    info = provenance.git_info(tmp_path)
    assert info == {"commit": "unknown", "dirty": None}


def test_git_info_detects_clean_and_dirty(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "f.txt").write_text("1")
    git("add", "f.txt")
    git("commit", "-q", "-m", "init")
    clean = provenance.git_info(tmp_path)
    assert len(clean["commit"]) == 40 and clean["dirty"] is False
    (tmp_path / "f.txt").write_text("2")
    assert provenance.git_info(tmp_path)["dirty"] is True


def test_environment_info_lists_key_packages():
    env = provenance.environment_info()
    assert env["python"]
    assert env["packages"]["scikit-learn"] != "not-installed"
    assert provenance.package_version("definitely-not-a-package") == "not-installed"
