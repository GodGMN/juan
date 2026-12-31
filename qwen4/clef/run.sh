#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh" "$1" "$2"
exec "$libdir/juan"
