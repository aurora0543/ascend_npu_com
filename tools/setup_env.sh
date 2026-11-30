# Source from Bash once per session.
source "${CANN_ENV:-/usr/local/Ascend/cann-9.0.1/set_env.sh}" || return 1
source "${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}" || return 1
source "${ATB_MODELS_ENV:-${ATB_ROOT:-/usr/local/Ascend/atb-models}/set_env.sh}" || return 1
source "${MINDIE_SERVICE_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-service}/set_env.sh" || return 1
export MINDIE_LLM_HOME_PATH="${MINDIE_LLM_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-llm}"
TORCH_LIB_DIR=$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch").origin).parent / "lib")') || return 1
LLM_LIB_DIRS=$(find "${MINDIE_LLM_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-llm}/lib" "$TORCH_LIB_DIR" -type d -printf '%p:') || return 1
export LD_LIBRARY_PATH="${LLM_LIB_DIRS}${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${MINDIE_LLM_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-llm}:${MINDIE_LLM_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-llm}/lib:${PYTHONPATH:-}"
