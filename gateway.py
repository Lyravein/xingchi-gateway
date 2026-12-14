#!/usr/bin/env python3
"""Gateway entrypoint: load configuration and start the HTTP server.

Contains no protocol or translation logic; all implementation lives in xingchi_gateway.
"""

from xingchi_gateway.server import run

if __name__ == "__main__":
    raise SystemExit(run())
