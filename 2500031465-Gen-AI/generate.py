import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main() -> int:
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "generation" / "generation.py"),
            *sys.argv[1:],
        ],
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
