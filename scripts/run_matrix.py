import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gomoku_research.cli import main

if __name__ == '__main__':
    main(['run-matrix'] + sys.argv[1:])
