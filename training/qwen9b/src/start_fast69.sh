#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec "$PY" -u src/controller_fast69.py "$@"
