#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p samples
run() {
    n=$1 t=$2 k=$3 seed=$4
    ./compare "../models/people_daily_${n}gram.arpa" "$t" "$k" "$seed" > "samples/n${n}_t${t}_k${k}_s${seed}.txt"
}
for seed in 42 7 19; do
    for n in 2 3 5; do run "$n" 1 20 "$seed"; done
    for t in 0.5 1.5; do run 3 "$t" 20 "$seed"; done
    for k in 1 5 50; do run 3 1 "$k" "$seed"; done
done
