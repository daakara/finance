"""One-shot CLI for read-only verification of the 4 unresolved BRK-B Form 4 filings."""
from __future__ import annotations

import json
import sys

from analyst_dashboard.smart_money.brkb_doc_verify import run_brkb_doc_verification


def main() -> int:
    report = run_brkb_doc_verification()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
