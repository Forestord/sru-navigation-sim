#!/usr/bin/env bash
# Reproduce the Go2 Air / D435i tasks using two adjacent source checkouts.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$root"
mode=${1:-help}
usage() {
  echo "Usage: bash run.sh {env|assets|check|dev|smoke [num_envs]|train [num_envs]|play CHECKPOINT}"
}
case "$mode" in
  env|assets|check|dev) [[ $# == 1 ]] || { usage; exit 2; } ;;
  smoke|train) [[ $# -le 2 ]] || { usage; exit 2; } ;;
  play) [[ $# == 2 && -s "$2" ]] || { usage; exit 2; } ;;
  help|-h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export NAV_REPO="$root"
# Resolve overrides before the short runs change into test-runs/.
LEARNING_REPO=$(realpath -m -- "${LEARNING_REPO:-../sru-navigation-learning}")
SRU_ASSET_ROOT=$(realpath -m -- "${SRU_ASSET_ROOT:-assets}")
export LEARNING_REPO SRU_ASSET_ROOT
export PYTHONPATH="$root:$LEARNING_REPO${PYTHONPATH:+:$PYTHONPATH}"

# Support an activated Python environment or Isaac Lab's binary installation.
if [[ -n "${ISAACLAB_PATH:-}" ]]; then
  for ext in isaaclab isaaclab_assets isaaclab_tasks isaaclab_rl isaaclab_mimic; do
    export PYTHONPATH="$PYTHONPATH:$ISAACLAB_PATH/source/$ext"
  done
fi
if [[ -n "${ISAAC_PYTHON:-}" ]]; then
  py=("$ISAAC_PYTHON")
elif [[ -n "${ISAACLAB_PATH:-}" ]]; then
  # Isaac Lab's shell launcher calls tabs, including in non-interactive shells.
  if [[ -z "${TERM:-}" || "$TERM" == dumb ]]; then export TERM=xterm; fi
  py=(bash "$ISAACLAB_PATH/isaaclab.sh" -p)
else
  py=(python3)
fi
case "$mode" in
  env) exec "${py[@]}" scripts/collect_environment.py ;;
  assets) exec "${py[@]}" scripts/prepare_go2_assets.py ;;
esac
[[ -f "$LEARNING_REPO/rsl_rl/modules/actor_critic_sru.py" ]] || {
  echo "Set LEARNING_REPO to your sru-navigation-learning checkout." >&2; exit 1;
}
algo=${ALGO:-PPO}
case "$algo" in PPO|MDPO) ;; *) echo "ALGO must be PPO or MDPO." >&2; exit 2 ;; esac
task="Isaac-Nav-${algo}-Go2-D435i"
envs=16
if [[ "$mode" == smoke || "$mode" == train ]]; then
  envs=${2:-256}
  multiple=4
  if [[ "$algo" == MDPO ]]; then multiple=8; fi
  if [[ ! "$envs" =~ ^[1-9][0-9]*$ ]] || (( envs % multiple )); then
    echo "Use a positive multiple of $multiple for $algo minibatches." >&2; exit 2
  fi
fi

policies="$root/isaaclab_nav_task/navigation/assets/data/Policies"
if [[ -z "${SRU_GO2_LOCOMOTION_POLICY:-}" && -s "$SRU_ASSET_ROOT/go2_flat_policy.pt" ]]; then
  export SRU_GO2_LOCOMOTION_POLICY="$SRU_ASSET_ROOT/go2_flat_policy.pt"
fi
if [[ ! -s "${SRU_GO2_LOCOMOTION_POLICY:-$policies/locomotion/go2/policy.pt}" ]]; then
  echo "Missing gait. Run 'bash run.sh assets' or set SRU_GO2_LOCOMOTION_POLICY." >&2
  exit 1
fi
kit_args="--/app/settings/persistent=false --/app/asyncRendering=false"
if [[ -d "$SRU_ASSET_ROOT/Isaac" ]]; then
  kit_args+=" --/persistent/isaac/asset_root/cloud=$SRU_ASSET_ROOT"
fi
app=(--headless --kit_args="$kit_args")
device=${SIM_DEVICE:-cuda:0}
if [[ "$mode" == check ]]; then
  report=$(mktemp)
  trap 'rm -f "$report"' EXIT
  "${py[@]}" scripts/check_go2.py --task "$task-v0" --device cpu "${app[@]}" 2>&1 | tee "$report"
  grep -q '^PASS check' "$report"
  exit
elif [[ "$mode" == play ]]; then
  exec "${py[@]}" scripts/play.py --task "$task-Play-v0" --checkpoint "$2" \
    --num_envs 1 --device "$device" --export_onnx --max_steps 32 "${app[@]}"
fi

iterations=2
if [[ "$mode" == train ]]; then
  iterations=15000
else
  mkdir -p test-runs
  cd test-runs
  if [[ "$mode" == dev ]]; then task+="-Dev"; fi
fi
tag="go2_${mode}_$(date +%Y%m%d_%H%M%S)_$$"
echo "Task $task-v0, $envs environments, $iterations iterations, seed 60"
"${py[@]}" "$root/scripts/train.py" --task "$task-v0" --num_envs "$envs" \
  --device "$device" --agent_device "${AGENT_DEVICE:-$device}" --seed 60 \
  --max_iterations "$iterations" --run_name "$tag" "${app[@]}"
# Check the unique run's last file even if Kit returned zero after an exception.
last=("$PWD/logs/rsl_rl/go2_air_d435i_${algo,,}"/*_"$tag"/model_"$((iterations-1))".pt)
[[ -s "${last[0]}" ]] || { echo "Missing final checkpoint for $tag" >&2; exit 1; }
echo "PASS $mode  ${last[0]}"
