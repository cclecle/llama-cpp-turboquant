#!/usr/bin/env python3
# apply_edits.py [--config DIR] [--edits FILE] [--dry]
# Applies the pending value edits the user typed on profiles.php (edits.json) to the preset files, EXACTLY as typed:
# each "key": "value" is set in the rung's own section ("" removes the key) and nothing else is touched. Prints
# rung / key / before -> after (the effective value, so a value inherited from main.ini shows as before) and the list
# of the rungs it changed (one per line, GROUP/name) on the last lines, to be measured. Does not archive the edits.
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ini_edit import Preset

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='/opt/llamacpp-config')
ap.add_argument('--edits', default='/var/lib/llamacpp-profiles/edits.json')
ap.add_argument('--dry', action='store_true')
a = ap.parse_args()

edits = json.load(open(a.edits))
p = Preset(a.config)
changed = []
for key, entry in edits.items():
    rung = key.removeprefix('rung:')
    before = p.effective(rung)
    for k, v in entry['values'].items():
        old = before.get(k, '')
        print(f'{rung.split("/", 1)[1]:40s} {k:24s} {old or "(unset)":>10s} -> {v or "(unset)"}')
        p.set(rung, **{k: v if v != '' else '-'})
    changed.append(rung)
if not a.dry:
    p.save()
print('CHANGED', *changed, sep='\n')
