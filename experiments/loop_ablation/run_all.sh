#!/bin/bash
# Works through the list of runs below on 4 GPUs: bash run_all.sh DATA OUT HOURS [EPOCHS] ["RUNS"]. Several jobs can share one OUT folder; each takes the next free
# run, and an interrupted run is continued by the next job. "best" = the K chosen from the Poisson run of the same size (see evaluate.py).
data=$1; out=$2; hours=$3; epochs=${4:-2}; begin=$(date +%s); here=$(cd "$(dirname "$0")" && pwd); export PYTHONPATH=$here/../..:$here:$PYTHONPATH
all="x1:poisson:42 x1:4:42 x1:uniform:42 x0.25:poisson:42 x0.5:poisson:42 x1:8:42 x1:4:42:flat flat_same_size:4:42:flat x1:2:42 x0.25:best:42 x0.5:best:42 x2:poisson:42
x0.25:uniform:42 x0.5:uniform:42 x2:best:42 x1:4:43 x1:poisson:43 x1:uniform:43 x2:uniform:42"
runs=${5:-$all}
mkdir -p "$out/claims"
for round in 1 2; do                                             # a second round for runs whose best K was not known yet
  for run in $runs; do
    IFS=: read -r size k seed flat <<< "$run"
    if [ "$k" = best ]; then
      file=$out/${size}_poisson_s$seed/k_best.json; [ -f "$file" ] || continue
      k=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['best'])" "$file")
    fi
    name=${size}_${k}_s$seed${flat:+_flat}; folder=$out/$name
    [ -f "$folder/k_sweep.npz" ] && continue
    left=$(python -c "print($hours - ($(date +%s) - $begin) / 3600)"); [ "$(python -c "print($left < 0.25)")" = True ] && exit 0
    mkdir "$out/claims/$name" 2>/dev/null || continue            # another job has it
    trap 'rmdir "$out/claims/$name" 2>/dev/null' EXIT
    echo "$(date +%H:%M) $name, $left hours left"
    mkdir -p "$folder"
    torchrun --standalone --nproc_per_node=4 "$here/train.py" --data-dir "$data" --out-dir "$folder" --size "$size" --loops "$k" --seed "$seed" --epochs "$epochs" ${flat:+--flat} \
      --hours "$(python -c "print($left - 0.12)")" >> "$folder/log.txt" 2>&1 || echo "FAILED: $name"
    [ -f "$folder/base.safetensors" ] && torchrun --standalone --nproc_per_node=4 "$here/evaluate.py" "$folder" --data-dir "$data" 2>&1 | grep -E "^K|best|Error" | tee "$folder/k_sweep.txt"
    rmdir "$out/claims/$name"; trap - EXIT                       # from here on, $name can be a run of another job, whose claim must stay
  done
done
