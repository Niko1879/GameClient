"""Unpack the shards a bundle uses from a tar stream, each checked against its SHA-256 as it is written.

The offloader's parts (shard_offload.py) hold whatever was exported at the time: also superseded exports and games that
data cleaning drops, which unpacked would take ~60 GB more disk on the instance (25 Dec 2026). The bundle's shards.txt
names the wanted ones, a line each as sha256sum writes them: "<sha256>  <name>".

cloud_storage.py pull runs it on the rented machine before setup.sh, so with whatever Python 3 is there: standard library
only, nothing newer than 3.8.

  rclone cat REMOTE/PART | zstd -dc | python3 code/unpack_shards.py shards.txt data
  python3 code/unpack_shards.py shards.txt data --missing    # names the shards that are not there yet; none: exit 0
"""
import hashlib
import os
import sys
import tarfile


def listing(path):
    with open(path, encoding='utf-8') as stream:
        return {name: sha for sha, name in (line.rstrip('\n').split('  ', 1) for line in stream)}


def unpack(stream, wanted, folder):
    """How many shards of the stream were wanted and written. A shard gets its name only once it is whole and right."""
    count = 0
    with tarfile.open(fileobj=stream, mode='r|', bufsize=1 << 20) as archive:
        for member in archive:
            expected = wanted.get(member.name)
            if expected is None:
                continue
            path = os.path.join(folder, member.name)
            digest, source = hashlib.sha256(), archive.extractfile(member)
            with open(path+'.partial', 'wb') as output:
                for block in iter(lambda: source.read(1 << 20), b''):
                    digest.update(block)
                    output.write(block)
            if digest.hexdigest() != expected:
                raise ValueError('Shard differs from the manifest: '+member.name)
            os.replace(path+'.partial', path)
            count += 1
    while stream.read(1 << 20):  # The padding after the archive's end: closing the pipe before it makes zstd fail.
        pass
    return count


def missing(wanted, folder):
    return sorted(set(wanted)-set(os.listdir(folder)))


if __name__ == '__main__':
    names, target = listing(sys.argv[1]), sys.argv[2]
    if sys.argv[3:] == ['--missing']:
        absent = missing(names, target)
        print(len(names)-len(absent), 'of', len(names), 'shards are there')
        if absent:
            sys.exit('Missing: '+', '.join(absent[:5])+(' ...' if absent[5:] else ''))
    else:
        unpack(sys.stdin.buffer, names, target)
