# Winda for Windows

Winda is distributed as a Windows application. You do not need Python, Node.js,
Git, or a source checkout to install or update it.

## Install

1. Install [Ollama for Windows](https://ollama.com/download).
2. Download and run **Winda-Setup.exe** from the
   [GitHub Releases page](https://github.com/bigabius-source/winda/releases).
3. Launch Winda from the desktop shortcut.
4. In Command Prompt, download the models once:

   ```bat
   ollama pull gemma4:e4b
   ollama pull nomic-embed-text
   ```

5. Open http://localhost:8000.

Winda uses an already-installed Chrome, Edge, or Chromium browser for Google
search. It does not bundle a browser. Google may request a CAPTCHA, sign-in, or
consent confirmation; complete that request in the visible Winda browser.

## Automatic updates

The desktop shortcut starts `Winda.exe`, a small Windows launcher. At startup it
checks the latest stable GitHub release. If a newer version exists, it:

- downloads the Windows application package;
- verifies its SHA-256 checksum;
- extracts the new version into a separate version directory;
- switches to the new version only after the package passes validation;
- keeps the previous version available for rollback.

If GitHub is unavailable or an update cannot be verified, the installed version
is launched instead. You can also start Winda without checking for updates by
running `Winda.exe --no-update`.

The launcher updates the Winda application. It does not update Ollama, Windows,
Chrome/Edge, or the AI models.

## User data and upgrades

Settings, conversation history, ChromaDB memory, the Google browser profile, and
other mutable data remain in `%USERPROFILE%\.local2`. Application updates do not
overwrite this directory, and an existing Python installation's data is reused.
If you previously installed the Python version, launch the new application from
the **Winda** desktop shortcut; the old `local2` command still starts the
separate Python installation.

Uninstalling Winda does not require deleting the data directory; remove it
manually only if you intentionally want to erase local Winda data.

## Web search fallback

Google is the primary search provider and uses the visible Chrome or Edge browser.
Winda includes a DDGS metasearch backup for additional searches or when Google is
unavailable; it does not require Docker, a local server, or an API key. SearXNG is
still available as an optional alternative, but must be explicitly configured.

## Troubleshooting

- **Winda cannot connect to Ollama:** make sure the Ollama application is
  running, then check `ollama list`.
- **A model is missing:** run the corresponding `ollama pull` command above.
- **Google cannot find a browser:** install Chrome or Edge and restart Winda.
- **An update cannot be downloaded:** Winda starts the currently installed
  version and tries again on the next launch.
- **The web interface does not open:** open http://localhost:8000 manually and
  inspect the Winda console window for the startup error.

## Building and publishing

Windows release builds are produced by GitHub Actions. After merging the Windows
distribution changes, run **Build and publish Windows release** from the Actions
tab to create the first release from the version in `pyproject.toml`. Later
releases can be started by pushing a version tag such as `v0.3.9`. The release
must contain:

- `Winda-Setup.exe` — first install and launcher upgrade;
- `Winda-win-x64.zip` — application payload used by automatic updates;
- `Winda-win-x64.zip.sha256` — checksum verified by the launcher.
