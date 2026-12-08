#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PREPROC_ENV="${PREPROC_ENV:-speaker_roles_preproc}"
VLLM_ENV="${VLLM_ENV:-speaker_roles_vllm}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
PYTORCH_CUDA_INDEX="${PYTORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu128}"
ALLOW_NO_GPU="${ALLOW_NO_GPU:-0}"
FORCE="${FORCE:-0}"
SKIP_PREPROC=0
SKIP_VLLM=0
SKIP_SMOKE=0
DRY_RUN=0

TMP_FILES=()

cleanup() {
  local f
  for f in "${TMP_FILES[@]:-}"; do
    if [[ -n "${f}" && -f "${f}" ]]; then
      rm -f "${f}" || true
    fi
  done
  return 0
}
trap cleanup EXIT

usage() {
  cat <<'USAGE'
Install the speaker-role prediction pipeline into two conda environments.

Default environments:
  speaker_roles_preproc  WhisperX + InsightFace/ONNX GPU + NeMo/TitaNet + drafter
  speaker_roles_vllm     vLLM server for the resolver

Usage:
  scripts/install_pipeline_envs.sh [options]

Options:
  --preproc-env NAME   Conda env for preprocessing/drafter stages
  --vllm-env NAME      Conda env for vLLM serving/resolver stages
  --force              Remove and recreate target envs if they already exist
  --allow-no-gpu       Do not abort when nvidia-smi/torch CUDA checks fail
  --skip-preproc       Do not install the preprocessing/drafter env
  --skip-vllm          Do not install the vLLM env
  --skip-smoke         Do not run import/provider smoke tests
  --dry-run            Print commands without executing them
  -h, --help           Show this help

Environment overrides:
  PREPROC_ENV, VLLM_ENV, PYTHON_VERSION, PYTORCH_CUDA_INDEX, ALLOW_NO_GPU, FORCE
USAGE
}

log() {
  printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

run() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '+'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --preproc-env)
        PREPROC_ENV="${2:?missing value for --preproc-env}"
        shift 2
        ;;
      --vllm-env)
        VLLM_ENV="${2:?missing value for --vllm-env}"
        shift 2
        ;;
      --force)
        FORCE=1
        shift
        ;;
      --allow-no-gpu)
        ALLOW_NO_GPU=1
        shift
        ;;
      --skip-preproc)
        SKIP_PREPROC=1
        shift
        ;;
      --skip-vllm)
        SKIP_VLLM=1
        shift
        ;;
      --skip-smoke)
        SKIP_SMOKE=1
        shift
        ;;
      --dry-run)
        DRY_RUN=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "Unknown option: $1"
        ;;
    esac
  done
}

command_exists() {
  command -v "$1" >/dev/null 2>&1
}

env_exists() {
  conda env list | awk '{print $1}' | grep -Fxq "$1"
}

conda_prefix() {
  local env_name="$1"
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '/tmp/%s-dry-run-prefix\n' "${env_name}"
    return
  fi
  conda run -n "${env_name}" python -c 'import sys; print(sys.prefix)'
}

conda_python() {
  local env_name="$1"
  shift
  local prefix
  prefix="$(conda_prefix "${env_name}")"
  run env "LD_LIBRARY_PATH=${prefix}/lib:${LD_LIBRARY_PATH:-}" \
    conda run -n "${env_name}" python "$@"
}

pip_install() {
  local env_name="$1"
  shift
  conda_python "${env_name}" -m pip install "$@"
}

check_prereqs() {
  command_exists conda || die "conda is required on PATH"

  if ! command_exists nvidia-smi || ! nvidia-smi >/dev/null 2>&1; then
    if [[ "${ALLOW_NO_GPU}" != "1" ]]; then
      die "nvidia-smi is not working. Re-run with --allow-no-gpu for import-only installation."
    fi
    log "GPU driver check skipped because ALLOW_NO_GPU=1"
  fi

  cd "${REPO_ROOT}"
}

remove_env_if_needed() {
  local env_name="$1"
  if env_exists "${env_name}"; then
    if [[ "${FORCE}" == "1" ]]; then
      log "Removing existing env: ${env_name}"
      run conda env remove -y -n "${env_name}"
    else
      die "Conda env '${env_name}' already exists. Use --force or choose a different env name."
    fi
  fi
}

create_base_env() {
  local env_name="$1"
  remove_env_if_needed "${env_name}"
  log "Creating conda env: ${env_name}"
  run conda create -y -n "${env_name}" -c conda-forge \
    "python=${PYTHON_VERSION}" pip ffmpeg libgcc libstdcxx
}

install_activation_hooks() {
  local env_name="$1"
  local prefix
  prefix="$(conda_prefix "${env_name}")"

  log "Installing activation hooks for ${env_name}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '+ mkdir -p %q %q\n' \
      "${prefix}/etc/conda/activate.d" \
      "${prefix}/etc/conda/deactivate.d"
    return
  fi

  mkdir -p "${prefix}/etc/conda/activate.d" "${prefix}/etc/conda/deactivate.d"

  cat > "${prefix}/etc/conda/activate.d/speaker_roles_runtime.sh" <<'HOOK'
export _SPEAKER_ROLES_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

export _SPEAKER_ROLES_OLD_MPLCONFIGDIR="${MPLCONFIGDIR:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${CONDA_DEFAULT_ENV}-${USER:-user}}"
mkdir -p "${MPLCONFIGDIR}" >/dev/null 2>&1 || true

export _SPEAKER_ROLES_OLD_PIP_CACHE_DIR="${PIP_CACHE_DIR:-}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/tmp/pip-cache-${USER:-user}}"
mkdir -p "${PIP_CACHE_DIR}" >/dev/null 2>&1 || true
HOOK

  cat > "${prefix}/etc/conda/deactivate.d/speaker_roles_runtime.sh" <<'HOOK'
if [[ -n "${_SPEAKER_ROLES_OLD_LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${_SPEAKER_ROLES_OLD_LD_LIBRARY_PATH}"
else
  unset LD_LIBRARY_PATH
fi
unset _SPEAKER_ROLES_OLD_LD_LIBRARY_PATH

if [[ -n "${_SPEAKER_ROLES_OLD_MPLCONFIGDIR:-}" ]]; then
  export MPLCONFIGDIR="${_SPEAKER_ROLES_OLD_MPLCONFIGDIR}"
else
  unset MPLCONFIGDIR
fi
unset _SPEAKER_ROLES_OLD_MPLCONFIGDIR

if [[ -n "${_SPEAKER_ROLES_OLD_PIP_CACHE_DIR:-}" ]]; then
  export PIP_CACHE_DIR="${_SPEAKER_ROLES_OLD_PIP_CACHE_DIR}"
else
  unset PIP_CACHE_DIR
fi
unset _SPEAKER_ROLES_OLD_PIP_CACHE_DIR
HOOK
}

install_preproc_env() {
  create_base_env "${PREPROC_ENV}"
  install_activation_hooks "${PREPROC_ENV}"

  log "Installing OpenCV runtime libraries into ${PREPROC_ENV}"
  run conda install -y -n "${PREPROC_ENV}" -c conda-forge \
    libgl xorg-libsm xorg-libxext xorg-libx11

  log "Installing PyTorch 2.8 cu128 stack into ${PREPROC_ENV}"
  pip_install "${PREPROC_ENV}" --upgrade "pip<26" setuptools wheel "packaging==24.2"
  pip_install "${PREPROC_ENV}" --index-url "${PYTORCH_CUDA_INDEX}" \
    "torch==2.8.0" "torchvision==0.23.0" "torchaudio==2.8.0"

  log "Installing WhisperX transcription runtime"
  pip_install "${PREPROC_ENV}" "whisperx==3.8.5"

  log "Installing NeMo/TitaNet ASR runtime"
  pip_install "${PREPROC_ENV}" \
    "nemo_toolkit[asr]==2.5.3" \
    "librosa==0.11.0" \
    "soundfile==0.13.1" \
    "pandas==3.0.0"

  log "Installing feature extraction and drafter packages"
  pip_install "${PREPROC_ENV}" --upgrade \
    "numpy==2.2.6" \
    "opencv-python==4.12.0.88" \
    "tqdm==4.67.1" \
    "scikit-learn==1.7.2" \
    "insightface==0.7.3" \
    "moviepy==2.2.1" \
    "imageio-ffmpeg==0.6.0" \
    "openai==2.24.0" \
    "google-genai==3.7.0" \
    "python-dotenv==1.2.2"

  log "Installing ONNX Runtime GPU last so CUDAExecutionProvider wins"
  pip_install "${PREPROC_ENV}" --upgrade --force-reinstall \
    "onnxruntime-gpu==1.19.0" \
    "protobuf==5.29.5"

  log "Aligning transitive dependencies for WhisperX, NeMo, OpenCV, and pip check"
  pip_install "${PREPROC_ENV}" --upgrade \
    "numpy==2.2.6" \
    "packaging==24.2" \
    "pyannote-core==6.0.1" \
    "pyannote-database==6.1.1" \
    "pyannote-metrics==4.0.0" \
    "pyannote-pipeline==4.0.0"
}

make_vllm_constraints() {
  local f
  f="$(mktemp /tmp/speaker_roles_vllm_constraints.XXXXXX.txt)"
  TMP_FILES+=("${f}")
  cat > "${f}" <<'CONSTRAINTS'
torch==2.10.0
torchvision==0.25.0
torchaudio==2.10.0
transformers==4.57.6
tokenizers==0.22.2
openai==2.24.0
numba==0.61.2
vllm==0.18.0
CONSTRAINTS
  printf '%s\n' "${f}"
}

install_vllm_env() {
  local constraints
  constraints="$(make_vllm_constraints)"

  create_base_env "${VLLM_ENV}"
  install_activation_hooks "${VLLM_ENV}"

  log "Installing PyTorch 2.10 cu128 stack into ${VLLM_ENV}"
  pip_install "${VLLM_ENV}" --upgrade "pip<26" setuptools wheel packaging
  pip_install "${VLLM_ENV}" --index-url "${PYTORCH_CUDA_INDEX}" \
    "torch==2.10.0" "torchvision==0.25.0" "torchaudio==2.10.0"

  log "Installing vLLM server and API resolver dependencies"
  pip_install "${VLLM_ENV}" -c "${constraints}" --extra-index-url "${PYTORCH_CUDA_INDEX}" \
    "vllm==0.18.0" \
    "transformers==4.57.6" \
    "openai==2.24.0" \
    "google-genai==3.7.0" \
    "python-dotenv==1.2.2"
}

smoke_preproc_env() {
  log "Running smoke tests for ${PREPROC_ENV}"
  conda_python "${PREPROC_ENV}" -c "import torch, whisperx; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); import preprocessing.transcribe_video; print('transcribe import ok')"
  conda_python "${PREPROC_ENV}" -c "import onnxruntime as ort; providers=ort.get_available_providers(); print('onnxruntime', ort.__version__, providers); assert 'CUDAExecutionProvider' in providers"
  conda_python "${PREPROC_ENV}" -c "from google import genai; import preprocessing.generate_features_video; import preprocessing.video_add_bbox; import drafter; import vlm_resolver_api; print('pipeline imports ok')"

  if [[ "${ALLOW_NO_GPU}" != "1" ]]; then
    conda_python "${PREPROC_ENV}" -c "import torch; assert torch.cuda.is_available(), 'torch CUDA is not available'"
  fi

  conda_python "${PREPROC_ENV}" -m pip check
}

smoke_vllm_env() {
  log "Running smoke tests for ${VLLM_ENV}"
  conda_python "${VLLM_ENV}" -c "import torch, vllm, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print('vllm', vllm.__version__); print('transformers', transformers.__version__)"
  conda_python "${VLLM_ENV}" -c "import vlm_resolver; import vlm_resolver_api; print('resolver imports ok')"

  if [[ "${ALLOW_NO_GPU}" != "1" ]]; then
    conda_python "${VLLM_ENV}" -c "import torch; assert torch.cuda.is_available(), 'torch CUDA is not available'"
  fi

  conda_python "${VLLM_ENV}" -m pip check
}

print_next_steps() {
  cat <<EOF

Install complete.

Start the vLLM server in another terminal:
  conda run -n ${VLLM_ENV} vllm serve Qwen/Qwen3.5-27B --port 8002 --allowed-local-media-path /path/to/your/cloned/repo

Run one sample:
  conda run -n ${PREPROC_ENV} python run_pipeline.py --video_path assets/house_s02e19_seg02_clip_11/house_s02e19_seg02_clip_11.mp4 --facecrop_path assets/house_s02e19_seg02_clip_11/face_crops/

Run a batch:
  conda run -n ${PREPROC_ENV} python run_pipeline.py --samples_json assets/samples_to_process.json
EOF
}

main() {
  parse_args "$@"
  check_prereqs

  if [[ "${SKIP_PREPROC}" != "1" ]]; then
    install_preproc_env
  fi

  if [[ "${SKIP_VLLM}" != "1" ]]; then
    install_vllm_env
  fi

  if [[ "${SKIP_SMOKE}" != "1" && "${DRY_RUN}" != "1" ]]; then
    [[ "${SKIP_PREPROC}" == "1" ]] || smoke_preproc_env
    [[ "${SKIP_VLLM}" == "1" ]] || smoke_vllm_env
  fi

  print_next_steps
}

main "$@"
