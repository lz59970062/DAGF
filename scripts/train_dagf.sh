#!/usr/bin/env bash
set -euo pipefail

CONFIG_FILE="configs/dagf_vitl16.yaml"
RESUME_FROM=""
NUM_GPUS=1
MIXED_PRECISION="fp16"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29500}"

show_help() {
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  -c, --config FILE       YAML config path"
    echo "  -r, --resume PATH       checkpoint directory to resume from"
    echo "  -g, --num-gpus NUM      number of GPUs"
    echo "  -p, --precision TYPE    fp16, bf16, or no"
    echo "  --port PORT             accelerate main process port"
    echo "  -h, --help              show this help"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        -r|--resume)
            RESUME_FROM="$2"
            shift 2
            ;;
        -g|--num-gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        -p|--precision)
            MIXED_PRECISION="$2"
            shift 2
            ;;
        --port)
            MAIN_PROCESS_PORT="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

CMD=(
    accelerate launch
    --num_processes "$NUM_GPUS"
    --mixed_precision "$MIXED_PRECISION"
    --main_process_port "$MAIN_PROCESS_PORT"
    -m dagf.train.train_dagf
    --config "$CONFIG_FILE"
)

if [[ -n "$RESUME_FROM" ]]; then
    CMD+=(--resume "$RESUME_FROM")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"

