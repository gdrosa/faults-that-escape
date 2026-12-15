# Shared environment for bootstrap_cluster.sh and start_classification.sh.
# Source this file, do not execute it. All paths follow the cluster's fixed
# layout and can be overridden via environment variables.

CONDA_ROOT=${CONDA_ROOT:-/scratch/gderosa/tools/miniconda3}
# name or full prefix; default is a dedicated env in the shared envs dir
CONDA_ENV=${CONDA_ENV:-/scratch/gderosa/tmp/conda-data/envs/taxonomy}
MODELS_DIR=${MODELS_DIR:-/scratch/gderosa/models}
# A job that sets HF_HOME expects its weights under $HF_HOME/hub; setting the
# cluster default unconditionally would silently look somewhere else.
export HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-${HF_HOME:+$HF_HOME/hub}}
export HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-/scratch/gderosa/.cache/huggingface/hub}
# high-performance downloads: Xet on huggingface_hub >= 1.x
export HF_XET_HIGH_PERFORMANCE=1

# keep module-loaded or inherited state out of the way (same hygiene as the
# cluster's own job scripts)
unset LD_LIBRARY_PATH PYTHONPATH PYTHONHOME

taxenv_python() {
    case "$CONDA_ENV" in
        */*) echo "$CONDA_ENV/bin/python" ;;
        *)   echo "$CONDA_ROOT/envs/$CONDA_ENV/bin/python" ;;
    esac
}

# activate the shared conda env; returns 1 if it does not exist yet
taxenv_activate() {
    if [ -d "$CONDA_ROOT" ]; then
        unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL
        export PATH="$CONDA_ROOT/bin:/usr/bin:/bin"
        # shellcheck disable=SC1091
        source "$CONDA_ROOT/etc/profile.d/conda.sh"
        [ -x "$(taxenv_python)" ] || return 1
        conda activate "$CONDA_ENV"
    elif [ -d .venv ]; then
        # dev-machine fallback (no conda root): plain venv
        # shellcheck disable=SC1091
        source .venv/bin/activate
    else
        return 1
    fi
}

# create the shared env if missing (used by bootstrap only)
taxenv_create() {
    [ -d "$CONDA_ROOT" ] || { python3 -m venv .venv && return; }
    export PATH="$CONDA_ROOT/bin:/usr/bin:/bin"
    case "$CONDA_ENV" in
        */*) conda create -y -p "$CONDA_ENV" python=3.11 pip ;;
        *)   conda create -y -n "$CONDA_ENV" python=3.11 pip ;;
    esac
}
