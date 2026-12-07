"""Root entry-point shim — delegates to factory.cli."""
from factory.cli import main, build_parser, cmd_run, cmd_status, cmd_reset  # noqa: F401

if __name__ == "__main__":
    main()
