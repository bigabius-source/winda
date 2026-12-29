"""Entry point used by the Windows PyInstaller application bundle.

Winda now runs as a lightweight LAN bridge to Google AI Mode. The legacy
LoCAL2/Ollama runtime remains available to source users but is not started by
the Windows application.
"""
from local.remote_app import main


if __name__ == "__main__":
    raise SystemExit(main())
