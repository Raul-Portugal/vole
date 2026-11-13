"""Entry point of the packaged application (PyInstaller starts here)."""

import sys

from vole.app.main import main

if __name__ == "__main__":
    sys.exit(main())
