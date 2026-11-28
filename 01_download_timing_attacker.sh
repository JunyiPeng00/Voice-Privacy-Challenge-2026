#!/bin/bash
# Download the models of the timing attacker (see evaluation/privacy/timing_attacker/README.md) to exp/timing_attacker/models.

set -e

source env.sh

repo=https://huggingface.co/JYP2024/vpc2026-timing-attacker/resolve/970cfd69889fdbbb2947ea5f7b1b6b2682423fa3
models_dir=exp/timing_attacker/models

for model in libri en de es fr; do
    if [ ! -f $models_dir/$model/model.safetensors ] || [ ! -f $models_dir/$model/model.json ]; then
        echo "Download timing attacker model '$model'..."
        mkdir -p $models_dir/$model
        for file in model.safetensors model.json; do
            wget -nv -O $models_dir/$model/$file $repo/$model/$file
        done
    fi
done
