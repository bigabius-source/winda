"""Entry point used by the Windows PyInstaller application bundle."""
from local.cli import _cmd_setup, main
from local.data_dir import get_data_dir, get_defaults_dir


def _ensure_first_run_config() -> None:
    config_dir = get_data_dir() / "config"
    defaults_dir = get_defaults_dir()
    missing_defaults = any(
        not (config_dir / source.name).exists()
        for source in defaults_dir.glob("*.yaml")
    )
    if missing_defaults:
        print("[Winda] Initializing user configuration without overwriting existing files.")
        _cmd_setup(config_only=True, launcher_name="Winda")
        print("[Winda] Install/start Ollama and pull the models listed in the Windows guide.")


if __name__ == "__main__":
    _ensure_first_run_config()
    main()
