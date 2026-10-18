# Source before any project command. Heavy state lives on art2's local disk:
# /home is NFS-shared from art1 and nearly full.
export ML_ROOT=/var/tmp/twtom/ml_final
export UV_PROJECT_ENVIRONMENT=$ML_ROOT/venv
export UV_CACHE_DIR=/var/tmp/twtom/uv-cache
export UV_PYTHON_PREFERENCE=only-managed
export HF_HOME=$ML_ROOT/hf
export DATA_ROOT=$ML_ROOT/data
export SAM3_CKPT=$ML_ROOT/ckpt/sam3/sam3.pt
# agent_server/ has its own environment: uv --project agent_server with this venv.
export AGENT_VENV=$ML_ROOT/agent-venv
# The repo is on NFS; art2 can see stale source mtimes and load outdated .pyc files.
export PYTHONDONTWRITEBYTECODE=1
