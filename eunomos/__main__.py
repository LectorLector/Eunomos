"""支援 `python -m eunomos` 執行。"""

import sys

from eunomos.app import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
