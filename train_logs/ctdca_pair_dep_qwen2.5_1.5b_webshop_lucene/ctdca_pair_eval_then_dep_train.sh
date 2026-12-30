#!/bin/bash
# Usage: ctdca_pair_eval_then_dep_train.sh
# 1) three-seed eval of the ctdca_pair (target-fields-only control) step-150 model,
# 2) ctdca_pair_dep 150-step WebShop training (dependency-subgraph features),
# 3) merge + three-seed eval of the ctdca_pair_dep step-150 model.
set -u
cd ~/verl-agent
export CUDA_VISIBLE_DEVICES=0,1
CKPT=/data/oss_bucket_0/zhq_graphgpo_runs/checkpoints
RUNS=/data/oss_bucket_0/zhq_graphgpo_runs
LOGS=$HOME/logs
CTRL=ctdca_pair_qwen2.5_1.5b_webshop_lucene
DEP=ctdca_pair_dep_qwen2.5_1.5b_webshop_lucene

wait_ray_down() {
    for _ in $(seq 1 60); do
        pgrep -u "$USER" -x raylet > /dev/null 2>&1 || return 0
        sleep 10
    done
    echo "WARN raylet still running $(date '+%m-%d %H:%M:%S')"
}

eval_seeds() {  # $1 run name, $2 merged model dir
    export PATH=/data/conda_envs/verl-agent-webshop/bin:$PATH
    for SEED in 0 1 500; do
        exp=${1}_eval_seed${SEED}
        echo "EVAL $exp $(date '+%m-%d %H:%M:%S')"
        timeout 3600 bash recipe/GraphGPO/eval_webshop_qwen2.5_1.5b.sh vllm eval $2 \
            env.seed=$SEED +env.lazy_val_envs=True \
            trainer.experiment_name=$exp \
            trainer.val_dump_dir=$HOME/val_outputs/$exp \
            trainer.default_local_dir=$CKPT/$exp > $LOGS/${exp}.log 2>&1
        echo "EVAL_DONE $exp exit=$? $(date '+%m-%d %H:%M:%S') $(grep -oE "'val/success_rate': [0-9.]+" $LOGS/${exp}.log | tail -n 1)"
        wait_ray_down
    done
}

merge_step150() {  # $1 run name, $2 target dir
    export PATH=/data/conda_envs/verl-agent-webshop/bin:$PATH
    python scripts/model_merger.py merge --backend fsdp \
        --local_dir $CKPT/$1/global_step_150/actor --target_dir $2 > $LOGS/${1}_merge.log 2>&1
    if [ ! -s $2/config.json ]; then
        echo "MERGE_FAILED $1 $(date '+%m-%d %H:%M:%S')"
        return 1
    fi
    echo "MERGED $1 -> $2 $(date '+%m-%d %H:%M:%S')"
}

echo "START $(date '+%m-%d %H:%M:%S')"

# 1) control evals (model merged earlier, stored at $RUNS/merged_step_150_ctdca_pair_webshop)
done_evals=1
for SEED in 0 1 500; do
    grep -q "Final validation metrics" $LOGS/${CTRL}_eval_seed${SEED}.log 2>/dev/null || done_evals=0
done
if [ $done_evals = 1 ]; then
    echo "SKIP control evals (all three seeds already scored)"
else
    eval_seeds $CTRL /dev/shm/ctdca_pair_webshop_merged_step_150
    wait_ray_down
fi

# 2) dependency-feature training; relaunch from the last checkpoint when a run dies
#    (a WebshopWorker segfaulted once while the env pool was rebuilt after validation)
export PATH=/data/conda_envs/verl-agent/bin:$PATH
OVERRIDES="actor_rollout_ref.rollout.gpu_memory_utilization=0.5 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 trainer.save_freq=25"
prev=-1
for ATTEMPT in 1 2 3 4 5 6; do
    log=$LOGS/${DEP}.log
    EXTRA=""
    if [ $ATTEMPT -gt 1 ]; then
        log=$LOGS/${DEP}_resume$((ATTEMPT-1)).log
        EXTRA="trainer.val_before_train=False"
    fi
    echo "TRAIN $DEP attempt=$ATTEMPT log=$log $(date '+%m-%d %H:%M:%S')"
    RAY_memory_usage_threshold=0.97 EXPERIMENT_NAME=$DEP \
    bash recipe/GraphGPO/run_qwen2.5_1.5b_webshop_train_ctdca_pair.sh vllm $OVERRIDES $EXTRA > $log 2>&1
    rc=$?
    last=$(grep -oE "step:[0-9]+ - " $log | tail -n 1 | grep -oE "[0-9]+")
    echo "TRAIN_DONE exit=$rc last_step=${last:-0} attempt=$ATTEMPT $(date '+%m-%d %H:%M:%S')"
    if [ -s $CKPT/$DEP/global_step_150/actor/model_world_size_2_rank_0.pt ]; then break; fi
    wait_ray_down
    if [ "${last:-0}" -le "$prev" ]; then
        echo "NO_PROGRESS attempt=$ATTEMPT last_step=${last:-0} prev=$prev - stopping relaunches"
        break
    fi
    prev=${last:-0}
done
wait_ray_down

# 3) merge + eval of the dependency-feature run
if [ -s $CKPT/$DEP/global_step_150/actor/model_world_size_2_rank_0.pt ]; then
    MODEL=/dev/shm/ctdca_pair_dep_webshop_merged_step_150
    if merge_step150 $DEP $MODEL; then
        eval_seeds $DEP $MODEL
        cp -r $MODEL $RUNS/merged_step_150_ctdca_pair_dep_webshop && echo "STORED $RUNS/merged_step_150_ctdca_pair_dep_webshop"
    fi
else
    echo "TRAIN_INCOMPLETE latest=$(cat $CKPT/$DEP/latest_checkpointed_iteration.txt 2>/dev/null) $(date '+%m-%d %H:%M:%S')"
fi
echo "ALL DONE $(date '+%m-%d %H:%M:%S')"
