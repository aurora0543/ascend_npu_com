#!/usr/bin/env bash
# Run a command with the matching CANN, ATB and ATB-Models environments loaded.
set -eo pipefail

CANN_ENV=${CANN_ENV:-/usr/local/Ascend/cann-9.0.1/set_env.sh}
ATB_ENV=${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}
ATB_MODELS_ENV=${ATB_MODELS_ENV:-/usr/local/Ascend/atb-models/set_env.sh}

for env_file in "$CANN_ENV" "$ATB_ENV" "$ATB_MODELS_ENV"; do
    if [[ ! -f "$env_file" ]]; then
        echo "Missing environment setup: $env_file" >&2
        exit 2
    fi
    # shellcheck disable=SC1090
    source "$env_file"
done

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 COMMAND [ARG ...]" >&2
    exit 2
fi
exec "$@"
