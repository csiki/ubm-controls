# Paths. WS defaults to /workspace (cloud volume); override before sourcing: WS=/data source scripts/env.sh
export WS=${WS:-/workspace}
mkdir -p "$WS"
export REPOS=$WS/repos
export UNIVERSAL_BRAIN_DIR=$WS/ubm                     # timeline caches, runs, fetch status
export NEURALSET_STUDY_FOLDER=$WS/studies              # raw downloads (deleted after caching)
export OPENNEURO_MEG_PATH=$WS/studies/openneuro_meg
export NEURALSET_PRESETS_CACHE_FOLDER=$WS/ubm/presets  # EEG/MEG float16 caches, stimulus features
export HF_HOME=$WS/hf
export NEURALBENCH_CONFIG=$WS/neuralbench_config.json
export WANDB_PROJECT=ubm-controls                        # set WANDB_API_KEY for online logging
export UBM_CPUS=${UBM_CPUS:-$(( $(nproc) > 5 ? $(nproc) - 4 : 1 ))}  # preprocessing workers
export UBM_LOADER_WORKERS=${UBM_LOADER_WORKERS:-8}                 # dataloader workers per GPU
export NUMPY_MADVISE_HUGEPAGE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ulimit -n $(ulimit -Hn) 2>/dev/null || true
cat > $NEURALBENCH_CONFIG.tmp <<JSON
{"USER": "ubm", "ENTITY_NAME": "", "PROJECT_NAME": "neuralbench-ubm-controls", "N_CPUS": 16,
 "CACHE_DIR": "$WS/neuralbench/cache", "SAVE_DIR": "$WS/neuralbench/results",
 "DATA_DIR": "$WS/studies", "CLUSTER": null, "WANDB_HOST": ""}
JSON
[ -f $NEURALBENCH_CONFIG ] || mv $NEURALBENCH_CONFIG.tmp $NEURALBENCH_CONFIG; rm -f $NEURALBENCH_CONFIG.tmp
