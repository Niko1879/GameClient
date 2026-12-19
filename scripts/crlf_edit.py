"""crlf_edit.py FILE EDITS.json: apply [[old, new], ...] (LF text) to a CRLF file, each old exactly once."""
import json, sys
path, edits = sys.argv[1], json.load(open(sys.argv[2], encoding='utf-8'))
b = open(path, 'rb').read(); crlf = b'\r\n' in b
s = b.decode('utf-8').replace('\r\n', '\n')
for old, new in edits:
    n = s.count(old)
    if n != 1:
        raise SystemExit(f'{path}: {n} matches for {old[:80]!r}')
    s = s.replace(old, new)
open(path, 'wb').write((s.replace('\n', '\r\n') if crlf else s).encode('utf-8'))
print(path, 'ok', len(edits), 'edits')
