"""Port an INI mod written against retail Zero Hour 1.04 onto the Generals Online Community Patch (6 Dec 2026).

The game we play loads the Community Patch's INIs (GeneralsOnlineGameData/500_900_CommunityPatch_CoreINI.big), which
split many 1.04 files into folders (CommandSet/, CommandButton/, Object/Faction/, ...). A 1.04 mod's whole-file
replacements then redefine blocks the patch already defines and the engine aborts. So the port works per top-level
block ('Object X', 'Weapon X', 'CommandSet X', 'AIData', ...):
  - a block the mod changed against 1.04 replaces the patch's block whole when the patch only reformatted it (same
    lines in any order); otherwise the mod's edits (difflib, 1.04 -> mod) are applied to the patch's block as
    settings changed in place, modules added before the block's End or removed by tag, and lines inserted after
    their context line; an edit that cannot be placed exactly once stops the port and is reported;
  - a block the mod added goes to <out>/INI/<same file or folder>/ZZ_<mod>.ini, a new file in the folder the patch
    loads (or, for a file the patch keeps whole, appended to that file);
  - a block the mod deleted is reported, not applied.
Output: <out>/INI/** holds only the patch files that changed plus the added files: loose files that override the
archive's entries of the same path. Copy <mod>/SkirmishScripts.scb alongside yourself (play_vs_hard_ai --mod).

usage: python -I -B scripts/port_ini_mod.py --base INI --mod "advanced AI" --patch CP_EXTRACT/Data --out DIR
  --base: retail 1.04 INI folder (the repo root's INI/); --patch: the extracted patch archive's Data folder.
"""
import argparse, re
from collections import defaultdict
from pathlib import Path

HEADER = re.compile(r'^(Object|ObjectReskin|ChildObject|Weapon|CommandButton|CommandSet|AIData|Armor|Locomotor|Upgrade|'
                    r'SpecialPower|Science|FXList|ObjectCreationList|ParticleSystem|DamageFX|PlayerTemplate|'
                    r'CrateData|MappedImage|Rank|ExperienceLevel|MultiplayerSettings|GameData)\b(?!\s*=)(.*)$')  # 'Object = X' inside Prerequisites is no header


def read(path):
    return path.read_bytes().decode('latin1').replace('\r\n', '\n')


def blocks(text):
    """[(key, text)] of a file's top-level blocks, in order; key None for text before the first block. A block runs
    from its header to the next header, so the trailing comments of one block belong to it."""
    out, key, lines = [], None, []
    for line in text.split('\n'):
        match = HEADER.match(line)
        if match:
            out.append((key, '\n'.join(lines)))
            key, lines = (match.group(1), match.group(2).split(';')[0].strip()), [line]
        else:
            lines.append(line)
    out.append((key, '\n'.join(lines)))
    return out


def canonical(text):
    """Block text as the patch writes it: no comments or blank lines, single spaces, 'key = value'. The patch strips
    1.04's comments and indentation, so merges and comparisons run on this form."""
    out = []
    for line in text.split('\n'):
        line = re.sub(r'\s+', ' ', line.split(';')[0].split('//')[0]).strip()
        if '=' in line:
            key, value = line.split('=', 1)
            line = key.strip()+' = '+value.strip()
        if line:
            out.append(line)
    return '\n'.join(out)


def normal(text):
    return canonical(text).lower()


MODULE = re.compile(r'^(Behavior|Body|Draw|ClientUpdate|ClientBehavior) = \S+ (\S+)$', re.I)


def comparable(line):
    """A canonical line for matching across the patch's rewrite: any case, '100.0' = '100'."""
    return re.sub(r'\b(\d+)\.0+\b', r'\1', line.lower())


def find(lines, wanted, start=0):
    """Indexes i where lines[i:i+len(wanted)] matches `wanted` (comparable)."""
    wanted = [comparable(w) for w in wanted]
    return [i for i in range(start, len(lines)-len(wanted)+1)
            if [comparable(x) for x in lines[i:i+len(wanted)]] == wanted]


def module_tag(line):
    match = MODULE.match(line)
    return match.group(2).lower() if match else None


def module_span(lines, tag):
    """(start, end+1) of the simple module with this tag (no nested blocks: header to its first End), or None."""
    heads = [i for i, line in enumerate(lines) if module_tag(line) == tag]
    if len(heads) != 1:
        return None
    end = next((j for j in range(heads[0]+1, len(lines)) if lines[j].lower() == 'end'), None)
    return None if end is None else (heads[0], end+1)


def setting_key(line):
    """The key a line sets: 'Weapon = PRIMARY X' -> 'weapon = primary', 'ScanRange = 100' -> 'scanrange'."""
    if ' = ' not in line:
        return None
    key, value = line.split(' = ', 1)
    if key.lower() in ('weapon', 'autochoosesources', 'preferredagainst', 'weaponslot', 'conditions'):
        return key.lower()+' = '+value.split(' ')[0].lower()
    return key.lower()


def apply_edits(base, mod, ours):
    """The mod's edits of one block (base -> mod), applied to the patch's block. Returns (text, [notes]) or raises
    ValueError when an edit cannot be placed unambiguously. All three are canonical texts."""
    import difflib
    x, y, out, notes = base.split('\n'), mod.split('\n'), ours.split('\n'), []
    for op, i1, i2, j1, j2 in reversed(difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes()):
        if op == 'equal':
            continue
        removed, added = x[i1:i2], y[j1:j2]
        removed_tags = [t for t in map(module_tag, removed) if t]
        added_tags = [t for t in map(module_tag, added) if t]
        if added_tags and not removed:  # a whole module added: before the block's final End
            if any(module_tag(line) in added_tags for line in out):
                raise ValueError(f'module {added_tags} already in the patch block')
            last = max(i for i, line in enumerate(out) if line.lower() == 'end')
            out[last:last] = added
            notes.append('add module '+' '.join(added_tags))
        elif removed_tags and not added:  # a whole module removed (difflib may align it across an End)
            for tag in removed_tags:
                span = module_span(out, tag)
                if span is None:
                    raise ValueError(f'module {tag} not found once in the patch block')
                del out[span[0]:span[1]]
                notes.append('remove module '+tag)
        elif removed and len(removed) == len(added):  # settings changed in place
            for old, new in zip(removed, added):
                places = find(out, [old])
                if len(places) != 1:
                    key = setting_key(old)
                    places = [i for i, line in enumerate(out) if key and setting_key(line) == key]
                    if len(places) != 1:
                        raise ValueError(f'"{old}" -> "{new}": {len(places)} places in the patch block')
                    notes.append(f'patch had "{out[places[0]]}", now "{new}"')
                else:
                    notes.append(f'"{old}" -> "{new}"')
                out[places[0]] = new
        elif added and not removed:  # lines inserted after their context line
            context = x[i1-1]
            places = find(out, [context])
            if len(places) != 1:
                raise ValueError(f'insert {added} after "{context}": {len(places)} places in the patch block')
            out[places[0]+1:places[0]+1] = added
            notes.append(f'insert {added} after "{context}"')
        else:
            raise ValueError(f'edit not understood: -{removed} +{added}')
    return '\n'.join(out), notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', required=True)
    parser.add_argument('--mod', required=True)
    parser.add_argument('--patch', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    base_root, mod_root, patch_root = Path(args.base), Path(args.mod)/'INI', Path(args.patch)/'INI'
    out_root = Path(args.out)/'INI'
    tag = re.sub(r'\W+', '', Path(args.mod).name) or 'mod'

    # Where the patch defines each block: key -> [(file, index)].
    patch_files = {p: blocks(read(p)) for p in sorted(patch_root.rglob('*.ini'))}
    where = defaultdict(list)
    for path, items in patch_files.items():
        for index, (key, _) in enumerate(items):
            if key is not None:
                where[key].append((path, index))

    changed, added, conflicts, report = set(), defaultdict(list), [], []
    for mod_path in sorted(mod_root.rglob('*.ini')):
        relative = mod_path.relative_to(mod_root)
        base_items = {key: text for key, text in blocks(read(base_root/relative)) if key is not None}
        mod_items = [(key, text) for key, text in blocks(read(mod_path)) if key is not None]
        for key, text in mod_items:
            if key in base_items and normal(base_items[key]) == normal(text):
                continue
            label = '%s %s' % key
            if key not in base_items:
                if key in where:
                    conflicts.append(f'{relative}: added {label}, but the patch already defines it')
                    continue
                added[relative].append(text)
                report.append(f'added    {label}  ({relative})')
                continue
            places = [(path, index) for path, index in where.get(key, []) if 'Default' not in path.relative_to(patch_root).parts]
            if len(places) != 1:
                conflicts.append(f'{relative}: {label} is defined {len(places)} times in the patch')
                continue
            path, index = places[0]
            ours = patch_files[path][index][1]
            if sorted(normal(ours).split('\n')) == sorted(normal(base_items[key]).split('\n')):
                merged, how = text, 'whole (the patch only reformatted it)'
            else:
                try:
                    merged, notes = apply_edits(canonical(base_items[key]), canonical(text), canonical(ours))
                except ValueError as error:
                    conflicts.append(f'{relative}: {label} in {path.relative_to(patch_root)}: {error}')
                    continue
                how = '; '.join(notes)
            patch_files[path][index] = (key, merged)
            changed.add(path)
            report.append(f'{label} -> {path.relative_to(patch_root)}: {how}')
        mod_keys = {key for key, _ in mod_items}
        for key in base_items:
            if key not in mod_keys:
                report.append(f'NOT APPLIED: the mod deletes {key[0]} {key[1]} ({relative})')

    if conflicts:
        print('\n\n'.join(conflicts))
        raise SystemExit(f'{len(conflicts)} conflicts: nothing written')
    for path in changed:
        target = out_root/path.relative_to(patch_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes('\n'.join(text for _, text in patch_files[path]).replace('\n', '\r\n').encode('latin1'))
    for relative, texts in added.items():
        folder = patch_root/relative.with_suffix('')
        if folder.is_dir():  # the patch loads this folder: a new file of its own in it
            target = out_root/relative.with_suffix('')/f'ZZ_{tag}.ini'
            body = '\n\n'.join(texts)
        else:  # the patch keeps the file whole: append to its (possibly merged) copy
            target = out_root/relative
            source = target if target.exists() else patch_root/relative
            body = read(source).rstrip('\n')+'\n\n'+'\n\n'.join(texts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((body+'\n').replace('\n', '\r\n').encode('latin1'))
    print('\n'.join(report))
    print(f'{len(changed)} patch files changed, {sum(map(len, added.values()))} blocks added -> {out_root}')


if __name__ == '__main__':
    main()
