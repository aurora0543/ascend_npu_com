# Source from Bash once per session.
source /usr/local/Ascend/cann-9.0.1/set_env.sh || return 1
source /usr/local/Ascend/nnal/atb/set_env.sh || return 1
source /usr/local/Ascend/atb-models/set_env.sh || return 1
source "${MINDIE_SERVICE_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-service}/set_env.sh" || return 1
export MINDIE_LLM_HOME_PATH="${MINDIE_LLM_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-llm}"
LLM_LIB_DIRS=$(find "${MINDIE_LLM_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-llm}/lib" /usr/local/lib64/python3.11/site-packages/torch/lib -type d -printf '%p:')
export LD_LIBRARY_PATH="${LLM_LIB_DIRS}${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${MINDIE_LLM_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-llm}:${MINDIE_LLM_ROOT:-/usr/local/Ascend/mindie/3.1.0/mindie-llm}/lib:${PYTHONPATH:-}"
