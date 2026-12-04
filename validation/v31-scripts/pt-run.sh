#!/bin/bash
# pt-run.sh <build>... : the server python unit tests (PT_FILES, default the slot / completion / speculative / router
# set) of each build on port 18080 (8080 is taken on the rig), models from v31val/hfcache (pt_nopreload.py: the builds
# have no HTTPS). Output v31val/pytest-<build>.out. Uses the first GPU: one GPU job at a time.
V=/mnt/gguf/r9v/bench/v31val
F=${PT_FILES:-unit/test_slot_save.py unit/test_completion.py unit/test_chat_completion.py unit/test_ctx_shift.py unit/test_speculative.py unit/test_spec_methods.py unit/test_kv_keep_only_active.py unit/test_router.py}
for b in "$@"; do
  cd /opt/llamacpp/llama-cpp-mine-$b/tools/server/tests && mkdir -p tmp
  PYTHONPATH=/mnt/gguf/r9v/bench:. LLAMA_CACHE=$V/hfcache/hub HIP_VISIBLE_DEVICES=0 PORT=18080 LLAMA_SERVER_TEST_PORT_BASE=18080 \
    LLAMA_SERVER_BIN_PATH=/opt/llamacpp/llama-cpp-mine-$b/build3/bin/llama-server LD_LIBRARY_PATH=/opt/llamacpp/llama-cpp-mine-$b/build3/bin \
    timeout 3000 $V/venv/bin/pytest -p pt_nopreload -v --durations=10 $F > $V/pytest-$b.out 2>&1
done
echo PYTEST_DONE > $V/pytest-done
