import argparse
import re
import sys
from uuid import uuid4

from .utils.createFolders import OUT_DIR

TEMP_DIR = OUT_DIR / "tmp"
DIAGNOSTIC_NAME = re.compile(r"(?:failed|timeout)_code_[0-9a-f]{32}\.py")


def _diagnostic_dir():
    if TEMP_DIR.resolve() != TEMP_DIR:
        raise OSError(f"Temporary directory resolves outside its expected path: {TEMP_DIR}")
    return TEMP_DIR


def save_code_diagnostic(code, reason):
    try:
        directory = _diagnostic_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{reason}_code_{uuid4().hex}.py"
        with path.open("x", encoding="utf-8") as stream:
            stream.write(code)
    except OSError as error:
        print(f"Could not save the {reason} code diagnostic: {error}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Remove GenSO's temporary code diagnostics.")
    parser.add_argument("--dry-run", action="store_true", help="List files that would be removed.")
    args = parser.parse_args()

    try:
        directory = _diagnostic_dir()
        diagnostics = [
            path for path in sorted(directory.glob("*.py"))
            if DIAGNOSTIC_NAME.fullmatch(path.name) and not path.is_symlink() and path.is_file()
        ]
        for path in diagnostics:
            if not args.dry_run:
                path.unlink(missing_ok=True)
            print(path)
        if not diagnostics:
            print("No temporary diagnostics found.")
    except OSError as error:
        parser.exit(1, f"Could not clean GenSO's temporary files: {error}\n")


if __name__ == "__main__":
    main()
