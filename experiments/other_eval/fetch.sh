#!/bin/bash
# Downloads the code and the weights of the other models: bash fetch.sh FOLDER [sonny u-cast stormer pangu fuxi arches graphcast gencast]
# Everything goes into FOLDER, outside this repository. Read the licences in README.md first. Repeat the command after an interruption.
set -eu
folder=$1; shift
models=${*:-sonny u-cast stormer pangu}
mkdir -p "$folder/weights"; cd "$folder"

code() { [ -d "$2" ] || { git clone -q "$1" "$2"; git -C "$2" checkout -q "$3"; }; }                # repository, folder, commit
get() { mkdir -p "$(dirname "$2")"; [ -f "$2.done" ] || { curl -fL --retry 5 -C - -o "$2" "$1"; touch "$2.done"; }; }   # address, file

hub=https://huggingface.co
ecmwf=https://get.ecmwf.int/repository/test-data/ai-models
deepmind=https://storage.googleapis.com/dm_graphcast
# one block per model
for m in $models; do
  echo "== $m"
  case $m in
    sonny)
      code https://github.com/jmj2316/Sonny sonny_github f59d244d49a8877acddab13cea999291cfb66026
      for f in config.json sonny_final.safetensors $(for h in mean std diff_std_6 diff_std_12 diff_std_24; do echo "normalization/normalize_$h.npz"; done); do
        get $hub/Francismj/sonny/resolve/main/$f sonny_hf/$f
      done ;;
    u-cast)
      code https://github.com/Rose-STL-Lab/u-cast u-cast f6ca2ae408f9c36174dadc7902a08e64daff123b
      for f in ucast ucast_de2 ucast_de3 ucast_de4; do                                             # 7.2 GB each; timing needs only the first
        get $hub/salv47/u-cast/resolve/main/$f.ckpt weights/u-cast/$f.ckpt
      done
      for f in mean std residual_std min; do                                                       # only for skill.py
        get $hub/salv47/u-cast/resolve/main/stats/era5_$f.nc weights/u-cast/era5_$f.nc
      done ;;
    stormer)
      code https://github.com/tung-nd/stormer stormer 58dfee5a6037399a40fefd492bc00421e0c885a8
      get $hub/tungnd/stormer/resolve/main/stormer_1.40625_patch_size_2.ckpt weights/stormer/stormer_1.40625_patch_size_2.ckpt ;;   # 5.6 GB
    pangu)
      get $ecmwf/pangu-weather/pangu_weather_24.onnx weights/pangu/pangu_weather_24.onnx ;;        # 1.2 GB
    fuxi)
      for f in short medium; do                                                                    # 3.1 GB each
        get $ecmwf/fuxi/$f weights/fuxi/$f; get $ecmwf/fuxi/$f.onnx weights/fuxi/$f.onnx
      done ;;
    arches)
      # needed only to load ArchesWeatherGen, for its built-in metrics
      get $hub/gcouairon/ArchesWeather/resolve/b93acfab1061cbd6792bc02533434c1125065893/era5-quantiles-2016_2022.nc weights/arches/era5-quantiles-2016_2022.nc
                                                          # the configurations must match the version of the code in envs/arches
      for n in archesweather-m-seed0 archesweather-m-seed1 archesweather-m-skip-seed0 archesweather-m-skip-seed1 archesweathergen; do   # 3.3 GB
        get https://raw.githubusercontent.com/INRIA/geoarches/b2bdb0766749aa484c422da134e9b77827026ded/paper/configs/$n.yaml weights/arches/$n/config.yaml
        get $hub/gcouairon/ArchesWeather/resolve/main/${n}_checkpoint.ckpt weights/arches/$n/checkpoints/checkpoint.ckpt
      done ;;
    graphcast)
      get "$deepmind/graphcast/params/GraphCast%20-%20ERA5%201979-2017%20-%20resolution%200.25%20-%20pressure%20levels%2037%20-%20mesh%202to6%20-%20precipitation%20input%20and%20output.npz" weights/graphcast/params.npz
      get $deepmind/graphcast/dataset/source-era5_date-2022-01-01_res-0.25_levels-37_steps-01.nc weights/graphcast/example.nc   # 2.8 GB
      for f in diffs_stddev_by_level mean_by_level stddev_by_level; do get $deepmind/graphcast/stats/$f.nc weights/graphcast/$f.nc; done ;;
    gencast)
      get "$deepmind/gencast/params/GenCast%200p25deg%20%3C2019.npz" weights/gencast/params.npz
      get $deepmind/gencast/dataset/source-era5_date-2019-03-29_res-0.25_levels-13_steps-01.nc weights/gencast/example.nc       # 1.1 GB
      for f in diffs_stddev_by_level mean_by_level stddev_by_level min_by_level; do get $deepmind/gencast/stats/$f.nc weights/gencast/$f.nc; done ;;
    *) echo "unknown model $m"; exit 1 ;;
  esac
done
