#!/bin/bash
# s9-fatest.sh <tag> [build, default v31dev] : test-backend-ops -o FLASH_ATTN_EXT on each GPU in turn, logs tbo-s9-<tag>-dev<n>.log, summary in tbo-s9-<tag>.out. One GPU job at a time.
cd /mnt/cache/bench
tag=$1; B=/opt/llamacpp/llama-cpp-mine-${2:-v31dev}/build3/bin
for d in 0 1; do
  HIP_VISIBLE_DEVICES=$d $B/test-backend-ops -o FLASH_ATTN_EXT > tbo-s9-$tag-dev$d.log 2>&1
  echo "dev$d exit $? ok $(grep -c OK tbo-s9-$tag-dev$d.log) fail $(grep -c FAIL tbo-s9-$tag-dev$d.log)"
  grep FAIL tbo-s9-$tag-dev$d.log | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-300 | head
done > tbo-s9-$tag.out 2>&1
echo S9T_DONE >> tbo-s9-$tag.out
