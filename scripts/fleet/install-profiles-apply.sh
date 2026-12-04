#!/bin/bash
# install-profiles-apply.sh (as root, on the server): installs what the APPLY button of profiles.php needs:
#  - /usr/local/sbin/profiles-apply (root:root 0755, from this folder): checks 2 arguments, starts apply_pending.py
#  - /etc/sudoers.d/profiles-apply: www-data may run exactly that one file as root without a password
#    (validated with visudo -c before it is put in place)
#  - the store directory /var/lib/llamacpp-profiles with its jobs/ folder and the lock file
# apply_pending.py, ini_edit.py and vram_measure.py must be in /home/chacha/fleet (the wrapper runs them from there:
# whoever can write that folder can run code as root through the button - it is the user's own tooling folder).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
install -o root -g root -m 0755 "$here/profiles-apply" /usr/local/sbin/profiles-apply
tmp=$(mktemp)
echo 'www-data ALL=(root) NOPASSWD: /usr/local/sbin/profiles-apply' > "$tmp"
visudo -c -f "$tmp"
install -o root -g root -m 0440 "$tmp" /etc/sudoers.d/profiles-apply
rm -f "$tmp"
install -d -o www-data -g www-data -m 0755 /var/lib/llamacpp-profiles /var/lib/llamacpp-profiles/jobs
touch /var/lib/llamacpp-profiles/job.lock && chmod 0644 /var/lib/llamacpp-profiles/job.lock
visudo -c
echo "installed: /usr/local/sbin/profiles-apply + /etc/sudoers.d/profiles-apply"
