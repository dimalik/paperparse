import sys

from .config import main  # plan / init --config (PKG-185); every other command goes on to index.cli

sys.exit(main())
