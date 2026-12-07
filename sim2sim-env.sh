#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project="$root/sim2sim"
venv="$project/.venv"

usage() {
    cat <<'EOF'
Usage:
  sim2sim-env.sh setup [uv options]    Sync the Linux x86-64 sim2sim environment
  sim2sim-env.sh sim [args...]         Start the MuJoCo simulator
  sim2sim-env.sh policy [args...]      Start the CReF depth policy
  sim2sim-env.sh run <command> [...]   Run a command in the sim2sim environment

UV installs playback into sim2sim/.venv. Set UV_CACHE_DIR to reuse another cache.
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    setup|sim|policy|run) action=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac

unset PYTHONPATH
export PYTHONNOUSERSITE=1

if [[ "$action" == setup ]]; then
    export UV_PROJECT_ENVIRONMENT="$venv"
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$project/.uv-cache}"
    exec uv sync --project "$project" --locked --python 3.10 "$@"
fi

if [[ ! -x "$venv/bin/python" ]]; then
    printf 'Sim2sim environment missing at %s. Run sim2sim-env.sh setup first.\n' "$venv" >&2
    exit 1
fi

case "$action" in
    sim) exec "$venv/bin/python" -m cref_mjlab.sim2sim.run_sim "$@" ;;
    policy) exec "$venv/bin/python" -m cref_mjlab.sim2sim.run_policy "$@" ;;
    run)
        if [[ $# -eq 0 ]]; then
            usage >&2
            exit 2
        fi
        command_path="$venv/bin/$1"
        shift
        if [[ ! -x "$command_path" ]]; then
            printf 'Command is missing from the sim2sim environment at %s. Run sim2sim-env.sh setup first.\n' \
                "$command_path" >&2
            exit 1
        fi
        exec "$command_path" "$@"
        ;;
esac
