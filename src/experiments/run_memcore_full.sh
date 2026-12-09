#!/bin/bash
#SBATCH --job-name=memcore-leiden
#SBATCH --account=st-li1210-1-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --output=./logs/memcore-leiden-out.txt
#SBATCH --error=./logs/memcore-leiden-err.txt
#SBATCH --mail-user=yijun127@student.ubc.ca
#SBATCH --mail-type=ALL

set -euo pipefail

module load gcc
module load cuda
export TRITON_CACHE_DIR=/scratch/st-li1210-1/yijun/triton_cache
export TORCHINDUCTOR_CACHE_DIR=/scratch/st-li1210-1/yijun/torchinductor_cache

mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
export TOKENIZERS_PARALLELISM=false

# LoCoMo conversation 0
python pilot.py \
    --architecture paper \
    --evaluation-mode full-memory \
    --data /scratch/st-li1210-1/yijun/ChatBot/data/locomo/data/locomo10.json \
    --model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-8B \
    --embed-model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B \
    --output /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction/sample_0_tracking_off \
    --sample 0 \
    --sessions 0 \
    --max-questions 0 \
    --memory-tokens 0 \
    --max-iterations 3 \
    --lifecycle-tracking off \
    --lifecycle-visibility off \
    --lifecycle-ranking off

# LoCoMo conversation 1
python pilot.py \
    --architecture paper \
    --evaluation-mode full-memory \
    --data /scratch/st-li1210-1/yijun/ChatBot/data/locomo/data/locomo10.json \
    --model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-8B \
    --embed-model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B \
    --output /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction/sample_1_tracking_off \
    --sample 1 \
    --sessions 0 \
    --max-questions 0 \
    --memory-tokens 0 \
    --max-iterations 3 \
    --lifecycle-tracking off \
    --lifecycle-visibility off \
    --lifecycle-ranking off

# LoCoMo conversation 2
python pilot.py \
    --architecture paper \
    --evaluation-mode full-memory \
    --data /scratch/st-li1210-1/yijun/ChatBot/data/locomo/data/locomo10.json \
    --model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-8B \
    --embed-model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B \
    --output /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction/sample_2_tracking_off \
    --sample 2 \
    --sessions 0 \
    --max-questions 0 \
    --memory-tokens 0 \
    --max-iterations 3 \
    --lifecycle-tracking off \
    --lifecycle-visibility off \
    --lifecycle-ranking off

# LoCoMo conversation 3
python pilot.py \
    --architecture paper \
    --evaluation-mode full-memory \
    --data /scratch/st-li1210-1/yijun/ChatBot/data/locomo/data/locomo10.json \
    --model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-8B \
    --embed-model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B \
    --output /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction/sample_3_tracking_off \
    --sample 3 \
    --sessions 0 \
    --max-questions 0 \
    --memory-tokens 0 \
    --max-iterations 3 \
    --lifecycle-tracking off \
    --lifecycle-visibility off \
    --lifecycle-ranking off

# LoCoMo conversation 4
python pilot.py \
    --architecture paper \
    --evaluation-mode full-memory \
    --data /scratch/st-li1210-1/yijun/ChatBot/data/locomo/data/locomo10.json \
    --model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-8B \
    --embed-model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B \
    --output /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction/sample_4_tracking_off \
    --sample 4 \
    --sessions 0 \
    --max-questions 0 \
    --memory-tokens 0 \
    --max-iterations 3 \
    --lifecycle-tracking off \
    --lifecycle-visibility off \
    --lifecycle-ranking off

# LoCoMo conversation 5
python pilot.py \
    --architecture paper \
    --evaluation-mode full-memory \
    --data /scratch/st-li1210-1/yijun/ChatBot/data/locomo/data/locomo10.json \
    --model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-8B \
    --embed-model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B \
    --output /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction/sample_5_tracking_off \
    --sample 5 \
    --sessions 0 \
    --max-questions 0 \
    --memory-tokens 0 \
    --max-iterations 3 \
    --lifecycle-tracking off \
    --lifecycle-visibility off \
    --lifecycle-ranking off

# LoCoMo conversation 6
python pilot.py \
    --architecture paper \
    --evaluation-mode full-memory \
    --data /scratch/st-li1210-1/yijun/ChatBot/data/locomo/data/locomo10.json \
    --model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-8B \
    --embed-model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B \
    --output /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction/sample_6_tracking_off \
    --sample 6 \
    --sessions 0 \
    --max-questions 0 \
    --memory-tokens 0 \
    --max-iterations 3 \
    --lifecycle-tracking off \
    --lifecycle-visibility off \
    --lifecycle-ranking off

# LoCoMo conversation 7
python pilot.py \
    --architecture paper \
    --evaluation-mode full-memory \
    --data /scratch/st-li1210-1/yijun/ChatBot/data/locomo/data/locomo10.json \
    --model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-8B \
    --embed-model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B \
    --output /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction/sample_7_tracking_off \
    --sample 7 \
    --sessions 0 \
    --max-questions 0 \
    --memory-tokens 0 \
    --max-iterations 3 \
    --lifecycle-tracking off \
    --lifecycle-visibility off \
    --lifecycle-ranking off

# LoCoMo conversation 8
python pilot.py \
    --architecture paper \
    --evaluation-mode full-memory \
    --data /scratch/st-li1210-1/yijun/ChatBot/data/locomo/data/locomo10.json \
    --model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-8B \
    --embed-model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B \
    --output /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction/sample_8_tracking_off \
    --sample 8 \
    --sessions 0 \
    --max-questions 0 \
    --memory-tokens 0 \
    --max-iterations 3 \
    --lifecycle-tracking off \
    --lifecycle-visibility off \
    --lifecycle-ranking off

# LoCoMo conversation 9
python pilot.py \
    --architecture paper \
    --evaluation-mode full-memory \
    --data /scratch/st-li1210-1/yijun/ChatBot/data/locomo/data/locomo10.json \
    --model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-8B \
    --embed-model /scratch/st-li1210-1/yijun/ChatBot/src/pretrained_models/Qwen3-Embedding-0.6B \
    --output /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction/sample_9_tracking_off \
    --sample 9 \
    --sessions 0 \
    --max-questions 0 \
    --memory-tokens 0 \
    --max-iterations 3 \
    --lifecycle-tracking off \
    --lifecycle-visibility off \
    --lifecycle-ranking off

# Aggregate the complete benchmark results.
python aggregate_results.py \
    --root /scratch/st-li1210-1/yijun/ChatBot/outputs/memcore_reproduction \
    --tracking off
