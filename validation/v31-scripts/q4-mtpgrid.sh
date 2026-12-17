#!/bin/bash
# q4-mtpgrid.sh <build> : MTP draft depth x confidence grid (m1-mtp-grid.sh, basket of 3 code + 3 general prompts, both
# passes) on the Qwen4 single :XL:SHQ rung (14 expert blocks on CPU) then the dual :HQ:XXL rung (all in VRAM).
# Waits for the GPUs to be free. Output v31val/q4-mtpgrid-{s,d}.log, rows in m1-q4s.jsonl / m1-q4d.jsonl.
cd /mnt/cache/bench
b=${1:-v31dev}
while pgrep -x llama-server > /dev/null || pgrep -f test-llama-archs > /dev/null; do sleep 10; done
P="2:0.0 3:0.0 4:0.0 2:0.5 3:0.5 4:0.5 2:0.75 3:0.75 4:0.75 6:0.75"
rm -f m1-q4s.jsonl m1-q4d.jsonl
M1_REP=1 bash m1-mtp-grid.sh $b v31val/q4-s-prod.args q4s $P > v31val/q4-mtpgrid-s.log 2>&1
M1_REP=1 bash m1-mtp-grid.sh $b v31val/q4-d-prod.args q4d $P > v31val/q4-mtpgrid-d.log 2>&1
touch v31val/q4-mtpgrid.done
