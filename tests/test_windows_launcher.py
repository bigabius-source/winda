"""Tests for the standard-library Windows updater bootstrapper."""
import hashlib
import io
import json
import zipfile

import pytest

from scripts.windows import launcher
from scripts.windows.launcher import (
    _read_active,
    _safe_extract,
    _verify_sha256,
    _version_key,
    _write_active,
)


def test_version_key_ignores_v_prefix():
    assert _version_key("v1.12.3") == (1, 12, 3)
    assert _version_key("1.12.3") > _version_key("1.9.9")


def test_version_key_rejects_non_version_and_path_traversal():
    for invalid in ("latest", "../../outside", "v1.2.3-rc1"):
        with pytest.raises(ValueError):
            _version_key(invalid)


def test_active_version_is_written_atomically(tmp_path):
    _write_active(tmp_path, "v0.3.9")
    assert _read_active(tmp_path) == "v0.3.9"
    assert json.loads((tmp_path / "active.json").read_text()) == {"version": "v0.3.9"}
    assert not (tmp_path / "active.json.tmp").exists()


def test_update_checksum_accepts_matching_archive(tmp_path):
    archive = tmp_path / "package.zip"
    archive.write_bytes(b"winda update")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    _verify_sha256(archive, f"{digest}  Winda-win-x64.zip")


def test_update_checksum_rejects_mismatch(tmp_path):
    archive = tmp_path / "package.zip"
    archive.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256"):
        _verify_sha256(archive, f"{'0' * 64}  Winda-win-x64.zip")


def test_safe_extract_unpacks_normal_archive(tmp_path):
    archive = tmp_path / "good.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("WindaApp.exe", "binary-placeholder")
        bundle.writestr("_internal/runtime.dat", "runtime")
    destination = tmp_path / "staging"
    destination.mkdir()
    _safe_extract(archive, destination)
    assert (destination / "WindaApp.exe").read_text() == "binary-placeholder"
    assert (destination / "_internal/runtime.dat").read_text() == "runtime"


def test_safe_extract_rejects_path_traversal(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../outside.txt", "not allowed")
    destination = tmp_path / "staging"
    destination.mkdir()
    with pytest.raises(RuntimeError, match="Unsafe path"):
        _safe_extract(archive, destination)


def test_update_download_is_verified_and_activated(tmp_path, monkeypatch):
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w") as bundle:
        bundle.writestr("WindaApp.exe", "new-app")
    archive_bytes = archive_buffer.getvalue()
    digest = hashlib.sha256(archive_bytes).hexdigest()

    responses = {
        "https://example.test/checksum": f"{digest}  Winda-win-x64.zip".encode(),
    }

    def fake_download(url, destination, timeout=300):
        assert url == "https://example.test/package"
        destination.write_bytes(archive_bytes)

    monkeypatch.setattr(launcher, "_download", fake_download)
    monkeypatch.setattr(launcher, "_request", lambda url, timeout=20: responses[url])
    release = {
        "tag_name": "v0.3.9",
        "assets": [
            {"name": "Winda-win-x64.zip", "browser_download_url": "https://example.test/package"},
            {"name": "Winda-win-x64.zip.sha256", "browser_download_url": "https://example.test/checksum"},
        ],
    }

    installed = launcher._install_update(tmp_path, release)

    assert installed == "v0.3.9"
    assert (tmp_path / "versions" / "v0.3.9" / "WindaApp.exe").read_text() == "new-app"
    assert _read_active(tmp_path) == "v0.3.9"
