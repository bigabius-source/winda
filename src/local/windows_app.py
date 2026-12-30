"""Entry point used by the Windows PyInstaller application bundle.

Winda runs the LAN chat UI and routes every chat turn through OllamaBridge.
Ollama and the selected model run separately; they are not bundled in this app.
"""
from local.remote_app import main


if __name__ == "__main__":
    raise SystemExit(main())
