"""Windows Winda launcher with safe, release-based self-updating.

This file intentionally uses only the Python standard library so it can be
frozen into a small, independent Winda.exe bootstrapper.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

REPOSITORY = "bigabius-source/winda"
RELEASE_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
PACKAGE_ASSET = "Winda-win-x64.zip"
CHECKSUM_ASSET = PACKAGE_ASSET + ".sha256"
APP_EXECUTABLE = "WindaApp.exe"
USER_AGENT = "Winda-Updater"


def _version_key(value: str) -> tuple[int, ...]:
    """Convert v1.2.3 or 1.2.3 to a comparable numeric tuple."""
    if not re.fullmatch(r"v?\d+(?:\.\d+)*", value):
        raise ValueError(f"Invalid release version: {value!r}")
    return tuple(int(part) for part in value.removeprefix("v").split("."))


def _read_active(install_dir: Path) -> str | None:
    try:
        data = json.loads((install_dir / "active.json").read_text(encoding="utf-8"))
        version = str(data["version"]).strip()
        _version_key(version)
        return version
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _write_active(install_dir: Path, version: str) -> None:
    install_dir.mkdir(parents=True, exist_ok=True)
    target = install_dir / "active.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps({"version": version}, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, target)


def _request(url: str, timeout: int = 20) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _download(url: str, destination: Path, timeout: int = 300) -> None:
    """Stream a release package to disk instead of buffering a large ZIP in RAM."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)


def _release_asset(release: dict, name: str) -> str:
    for asset in release.get("assets", []):
        if asset.get("name") == name and asset.get("browser_download_url"):
            return str(asset["browser_download_url"])
    raise RuntimeError(f"GitHub release is missing required asset: {name}")


def _safe_extract(archive: Path, destination: Path) -> None:
    """Extract a ZIP while rejecting absolute paths and traversal entries."""
    root = destination.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"Unsafe path in update archive: {member.filename}")
            target = (root / Path(*relative.parts)).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe path in update archive: {member.filename}")
        bundle.extractall(root)


def _verify_sha256(archive: Path, checksum_text: str) -> None:
    match = re.search(r"\b([0-9a-fA-F]{64})\b", checksum_text)
    if not match:
        raise RuntimeError("The release checksum file is malformed.")
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest().lower() != match.group(1).lower():
        raise RuntimeError("The downloaded update failed SHA-256 verification.")


def _install_update(install_dir: Path, release: dict) -> str:
    version = str(release.get("tag_name", "")).strip()
    _version_key(version)
    package_url = _release_asset(release, PACKAGE_ASSET)
    checksum_url = _release_asset(release, CHECKSUM_ASSET)

    versions_dir = install_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    final_dir = versions_dir / version
    # This path is only reached for a version newer than the active install.
    # Discard any stale partial directory from an earlier interrupted attempt.
    if final_dir.exists():
        shutil.rmtree(final_dir)

    staging = versions_dir / f".staging-{version}-{os.getpid()}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        with tempfile.TemporaryDirectory(prefix="winda-update-") as temporary:
            temp_dir = Path(temporary)
            archive = temp_dir / PACKAGE_ASSET
            _download(package_url, archive, timeout=300)
            checksum = _request(checksum_url, timeout=30).decode("utf-8", errors="replace")
            _verify_sha256(archive, checksum)
            _safe_extract(archive, staging)

        if not (staging / APP_EXECUTABLE).is_file():
            raise RuntimeError(f"Update archive does not contain {APP_EXECUTABLE}.")
        if final_dir.exists():
            shutil.rmtree(final_dir)
        os.replace(staging, final_dir)
        _write_active(install_dir, version)
        return version
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _current_version(install_dir: Path) -> str | None:
    active = _read_active(install_dir)
    if active and (install_dir / "versions" / active / APP_EXECUTABLE).is_file():
        return active
    versions_dir = install_dir / "versions"
    candidates = []
    if versions_dir.is_dir():
        for path in versions_dir.iterdir():
            if not path.is_dir() or path.name.startswith("."):
                continue
            if not (path / APP_EXECUTABLE).is_file():
                continue
            try:
                _version_key(path.name)
            except ValueError:
                continue
            candidates.append(path.name)
    if not candidates:
        return None
    return max(candidates, key=_version_key)


def _check_for_updates(install_dir: Path) -> tuple[str | None, str | None]:
    current = _current_version(install_dir)
    try:
        release = json.loads(_request(RELEASE_API, timeout=12).decode("utf-8"))
        latest = str(release.get("tag_name", "")).strip()
        _version_key(latest)
        if current is None or _version_key(latest) > _version_key(current):
            installed = _install_update(install_dir, release)
            print(f"[Winda] Updated to {installed}.")
            return installed, current
        print(f"[Winda] Version {current} is up to date.")
        return current, None
    except Exception as exc:
        print(f"[Winda] Update check unavailable: {exc}")
        return current, None


def _cleanup_old_versions(install_dir: Path, active: str) -> None:
    versions_dir = install_dir / "versions"
    if not versions_dir.is_dir():
        return
    candidates = []
    for path in versions_dir.iterdir():
        if not path.is_dir() or path.name.startswith("."):
            continue
        if not (path / APP_EXECUTABLE).is_file():
            continue
        try:
            _version_key(path.name)
        except ValueError:
            continue
        candidates.append(path)
    candidates.sort(key=lambda path: _version_key(path.name), reverse=True)
    keep = {active}
    keep.update(path.name for path in candidates[:2])
    for path in candidates:
        if path.name not in keep:
            shutil.rmtree(path, ignore_errors=True)


def main() -> int:
    install_dir = Path(sys.executable).resolve().parent
    if not getattr(sys, "frozen", False):
        install_dir = Path(__file__).resolve().parents[2]

    skip_update = "--no-update" in sys.argv[1:]
    app_args = [arg for arg in sys.argv[1:] if arg != "--no-update"]
    previous = _current_version(install_dir)
    version = previous
    if not skip_update:
        version, previous = _check_for_updates(install_dir)

    if not version:
        print("[Winda] No installed application was found. Reinstall Winda.")
        return 1

    app_dir = install_dir / "versions" / version
    executable = app_dir / APP_EXECUTABLE
    if not executable.is_file():
        print(f"[Winda] Application executable is missing: {executable}")
        return 1

    try:
        process = subprocess.Popen(
            [str(executable), *app_args],
            cwd=str(app_dir),
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        try:
            code = process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            _cleanup_old_versions(install_dir, version)
            return 0
        if code not in (0, None) and previous and previous != version:
            print(f"[Winda] New version exited with code {code}; rolling back to {previous}.")
            _write_active(install_dir, previous)
            old_executable = install_dir / "versions" / previous / APP_EXECUTABLE
            if old_executable.is_file():
                subprocess.Popen(
                    [str(old_executable), *app_args],
                    cwd=str(old_executable.parent),
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                )
                return 0
        return int(code or 0)
    except OSError as exc:
        if previous and previous != version:
            _write_active(install_dir, previous)
        print(f"[Winda] Could not start the application: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
