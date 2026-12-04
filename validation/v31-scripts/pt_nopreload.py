# pytest plugin for tools/server/tests on a build without HTTPS: skip the session preload of every preset
# (ServerPreset.load_all); the presets then run offline from LLAMA_CACHE, filled beforehand with
# huggingface_hub.snapshot_download. Use: PYTHONPATH=<this dir>:. pytest -p pt_nopreload unit/...
import utils

utils.ServerPreset.load_all = staticmethod(lambda: None)
