#!/bin/bash
# Run from any directory with an order, e.g. bash hw1/train.sh 3
set -eu
cd "$(dirname "$0")"
n=${1:?Specify an n-gram order}
mkdir -p models/tmp
model="models/people_daily_${n}gram"
TIMEFORMAT='%3R seconds elapsed'
{ time lmplz -o "$n" -S 1G -T models/tmp < cleaned/people_daily_1998H1.txt > "$model.arpa" 2> "$model.log"; } 2> "$model.time"
