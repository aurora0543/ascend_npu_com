#!/usr/bin/env bash
set -eo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
source "$ROOT_DIR/tools/setup_env.sh"
exec "$@"
