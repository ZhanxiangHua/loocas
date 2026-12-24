#!/bin/bash
# Times all models on the GPU of this machine, one after the other: bash run_all.sh FOLDER results/NAME [group ...]
# FOLDER holds code, weights and envs/ (see README.md). A model that fails does not stop the others. Finished results are kept.
folder=$1; out=$2; shift 2
groups=${*:-torch onnx arches jax}
sizes="1 2 5 10 25 50"                               # timing.py stops when a larger batch no longer helps
cd "$(dirname "$0")" || exit 1
unset LD_LIBRARY_PATH PYTHONPATH                      # the environments bring their own CUDA libraries
export PYTHONNOUSERSITE=1 XLA_PYTHON_CLIENT_MEM_FRACTION=.95
run() {                                               # environment, file name of the result, arguments of timing.py
  [ -f "$out/$2.json" ] || timeout 10800 "$folder/envs/$1/bin/python" timing.py "${@:3}" --weights "$folder" --out "$out/$2.json" 2>&1 | grep -E "^\{|\{\"members|Error" | cut -c1-600
}
# one group of models per environment
for g in $groups; do
  case $g in
    torch)
      for m in loocas_ensemble loocas_deterministic sonny stormer u_cast; do
        run torch $m $m --members $sizes; run torch ${m}_compile $m --members $sizes --compile
      done
      run torch loocas_ensemble_turbo loocas_ensemble_turbo --members $sizes
      run torch loocas_deterministic_turbo loocas_deterministic_turbo --members $sizes ;;
    onnx) run onnx pangu pangu; run onnx fuxi fuxi ;;          # released with a fixed batch size of one
    arches)
      for m in archesweather archesweathergen; do
        run arches ${m}_compile $m --members $sizes --repeats 3 --compile; run arches $m $m --members $sizes --repeats 3
      done ;;
    jax) run jax graphcast graphcast --members $sizes --repeats 3; run jax gencast gencast --members $sizes --repeats 2 --warmup 0 ;;
  esac
done
