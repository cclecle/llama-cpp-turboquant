#!/usr/bin/env python3
# fn_restructure.py <Qwen3.8-Flash-Next.ini> : 2026-12-05 (user): drop the IQ4_XS rungs, the Q4_K_XL line (:HQ) becomes
# the normal line, the Q5_K_XL line (:VHQ) becomes :HQ. The VISION rungs of the normal line are added afterwards.
import re, sys
f = sys.argv[1]
L = open(f).read().split('\n')
i0 = next(i for i, l in enumerate(L) if l.startswith('; 2026-10-11, v24 :XL campaign'))
i1 = next(i for i, l in enumerate(L) if l.startswith('; Qwen3.8-Flash-Next-Q4_K_XL:XL'))
assert L[0].startswith('; Qwen3.8-Flash-Next') and i0 < i1
note = [
    '; 2026-12-05 (user): the IQ4_XS rungs are dropped (:XL / :M / :S, their VISION and :SHQ variants; in git history,',
    '; commit b3ab45f and before). The UD-Q4_K_XL rungs, named :HQ until then, are now the normal line',
    '; ([Qwen3.8-Flash-Next:XL] ...), the UD-Q5_K_XL rungs, named :VHQ until then, are now :HQ. In the comments below',
    '; that predate this change, ":HQ" means today\'s normal line and ":VHQ" means today\'s :HQ.',
    '',
]
body = '\n'.join(L[i1:])
assert body.count('[Qwen3.8-Flash-Next:HQ:') == 3 and body.count('[Qwen3.8-Flash-Next:VHQ:') == 3
body = body.replace('[Qwen3.8-Flash-Next:HQ:', '[Qwen3.8-Flash-Next:').replace('[Qwen3.8-Flash-Next:VHQ:', '[Qwen3.8-Flash-Next:HQ:')
open(f, 'w', newline='\n').write('\n'.join(L[:i0] + note) + '\n' + body)
print([l for l in body.split('\n') if l.startswith('[')])
