"""Package a frozen prepared-data selection and the learner for an NVIDIA cloud GPU.

The bundle holds no shards: data/ has only dataset.json, and bundle.json
names training-data/ as the shard source, from which scripts/cloud_upload.py
streams every shard into data/ on the instance. Nothing is copied or linked on
the workstation, so a full bundle takes no disk space. code/ holds every script
(tests included, so the GPU path can be checked on the instance); setup.sh runs
them and train.sh trains with SCC's supervised recipe (notes/plan.md §3).
Gameplay checks stay local: the native engine is Windows-only.

  python -B scripts/cloud_bundle.py --output D:/bundles/v7-all --validation 1000
  python -B scripts/cloud_bundle.py --output ... --training 15000 --validation 1000
  python -B scripts/cloud_bundle.py --output ... --size large   # or medium (SIZES); required

bundle.json records the learner's parameter count, which changes as inputs and
heads are added; the preset names deliberately carry no size.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
TORCH = '2.14.0'
NUMPY = '2.4.5'
PYTHON = '3.14'

SETUP = f"""#!/usr/bin/env bash
# Python {PYTHON}, torch {TORCH} (CUDA) and numpy {NUMPY}: the versions the workstation learner uses.
# CUDA wheel index: cu130 for recent drivers; use cu126 if `nvidia-smi` shows an older CUDA.
set -euo pipefail
cd "$(dirname "$0")"
INDEX=${{TORCH_INDEX:-https://download.pytorch.org/whl/cu130}}
if command -v uv >/dev/null; then
  uv venv --clear --python {PYTHON} .venv  # --clear: setup.sh can be rerun
  uv pip install --python .venv "numpy=={NUMPY}" "torch=={TORCH}" --index-url "$INDEX" --extra-index-url https://pypi.org/simple
else
  python{PYTHON} -m venv .venv
  .venv/bin/pip install "numpy=={NUMPY}"
  .venv/bin/pip install "torch=={TORCH}" --index-url "$INDEX"
fi
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
# The learner's CPU reference, parity and continuation tests, on this GPU;
# test_compiled_learner checks the --compile encoder against eager updates;
# test_distributed_training checks NCCL ranks against one GPU on a multi-GPU host.
# Deterministic kernels for the tests only: the bitwise continuation/staging tests compare two runs, and
# CUDA's atomic scatter_add/index_add sums vary in the last bit between runs (12 Nov, 5090: 1e-10 in
# map_project_b). Training keeps the fast atomic kernels.
cd code && TEST_TORCH_DEVICE=cuda CUBLAS_WORKSPACE_CONFIG=:4096:8 ../.venv/bin/python -c \\
  'import sys, torch, unittest; torch.use_deterministic_algorithms(True, warn_only=True); unittest.main(module=None, argv=sys.argv)' \\
  test_event_policy test_event_training_batches test_scheduled_capture test_policy \\
  test_unit_tasks test_command_actions test_build_placement test_resume_construction \\
  test_event_dataset test_compiled_learner test_enemy_and_clock test_prepared_training test_learner_bench \\
  test_distributed_training test_staged_updates test_alphagenerals test_noop_snapshots test_network_alphastar \\
  test_relative_positions test_construction_bearings test_weapon_art test_plain_scalars test_apm_input \\
  test_order_cleaning test_training_config test_sighting_retirement test_production_scope test_phase_metrics
"""

TRAIN = """#!/usr/bin/env bash
# AlphaGenerals with SCC's supervised recipe (notes/plan.md §3), with cloud resource limits.
# Several runs can share this folder's data: give each its own RUN (output folder) and DATASET (subset_manifest.py writes
# manifests of another size or of one faction beside data/dataset.json, keeping its annotation).
# Extra arguments are appended, e.g. --resume run/latest.npz; for a second pass --init <first run's best.npz>
# --seed 124 with LR=0.0005 (the same seed would deal the games in the first pass's order); or for the winners' fine-tune
# --init <stage-2 best.npz> with LR=0.00001 LR_SCHEDULE=constant on its own bundle.
# Resume needs identical settings: keep PRECISION, COMPILE, WORLD, LANES, UNROLL, PART_LANES and the learning-rate
# variables unchanged. READERS and CACHE_MIB only change the speed, so another machine may choose its own.
set -euo pipefail
cd "$(dirname "$0")"
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
WORLD=${WORLD:-1}  # One GPU (user decision, 9 Nov); WORLD=N for data-parallel ranks (lanes split between them).
# An update is LANES episodes x UNROLL consecutive decisions: 960 x 16 = 15,360, SCC's final batch (plan §3). The
# network has no memory, so the decisions need not follow each other: until 24 Dec 2026 it was 240 x 64, for an LSTM, a
# quarter of the games and four times as many near-identical neighbours. (A recurrent network needs the long unroll.)
LANES=${LANES:-960}
UNROLL=${UNROLL:-16}
# Reader preparation unit: 960 decisions, so a 512-row chunk cap fills two chunks. 16 parts an update share evenly
# between 1, 2, 4 or 8 readers; a lane always has the same reader.
PART_LANES=${PART_LANES:-60}
# Reader processes per rank: each rank's main thread needs a core of its own.
PER_RANK=$(( ($(nproc) - WORLD) / WORLD ))
# Inductor otherwise forks one ~0.5 GB compile worker per CPU thread (12 GB on a
# 24-thread host), which with the readers overran a 31 GB container (11 Nov).
export TORCHINDUCTOR_COMPILE_THREADS=1
# What a reader takes (measured 24 Dec 2026): ~0.8 GB of dataset index for 165,000 games, ~0.4 GB of its own and shared
# memory for four prepared parts (~160 MB each on average, the largest set the size). The lanes' chunk caches take ~4 MB
# a lane between them, however many readers share them, and the main process ~8 GB plus the updates in host memory.
# Readers are capped by cores, by memory, by /dev/shm and by the parts of an update (a lane always has the same reader, so
# more readers than parts would stand idle and take a share of CACHE_MIB with them).
SHM_PER_READER=1200
MEM_LIMIT=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
[ "$MEM_LIMIT" = max ] && MEM_LIMIT=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) * 1024 ))
SHM_MB=$(df -m /dev/shm | awk 'NR==2 {print $4}')
MEM_READERS=$(( (MEM_LIMIT / 1048576 - 16384 - LANES * 4) / (1792 + SHM_PER_READER) / WORLD ))
SHM_READERS=$(( SHM_MB / SHM_PER_READER / WORLD ))
MOST=8
for CAP in "$PER_RANK" "$MEM_READERS" "$SHM_READERS" "$(( LANES / PART_LANES / WORLD ))"; do
  if [ "$CAP" -lt "$MOST" ]; then MOST=$CAP; fi
done
READERS=${READERS:-$(( MOST > 1 ? MOST : 1 ))}
# Decoded chunks a reader keeps while its lanes read their episodes, counted at twice their real memory. With 8.5 MiB a
# lane each chunk is decoded once; with less, again for every update that reads it.
CACHE_MIB=${CACHE_MIB:-$(( (LANES * 17 / 2 + READERS * WORLD - 1) / (READERS * WORLD) ))}
PRECISION=${PRECISION:-bf16}
COMPILE=${COMPILE:-0}  # --compile crashed against checkpointing and, with empty groups padded, compiled for 7+ minutes (22 Nov).
# Validation rounds per epoch; PATIENCE counts rounds. One round scores the 500 validation matches' whole episodes in
# order, then as many training matches, always the same (--probe): "memorised" in the report is the difference.
VALIDATIONS=${VALIDATIONS:-4}
PATIENCE=${PATIENCE:-0}  # 0: early stopping would end a cosine run at its high-LR plateau.
# How much lower a validation loss must be to count as better. A margin is for early stopping only: best.npz follows it too,
# and a cosine's last rounds, its best, gain less than 0.005 (v16's last pass: 8.458 -> 8.453).
MIN_DELTA=${MIN_DELTA:-$([ "$PATIENCE" = 0 ] && echo 0 || echo 0.005)}
# SCC's recipe: 1e-3, then x0.1 after 154M decisions (its 40k steps at batch 3,850); warmup ours.
WARMUP=${WARMUP:-500}
LR=${LR:-0.001}
LR_SCHEDULE=${LR_SCHEDULE:-cosine}  # Cosine to 0 over EPOCHS; PATIENCE must be 0 (user, 22 Nov).
LR_STEP_DECISIONS=${LR_STEP_DECISIONS:-154000000}
# Passes over the training games, which set the cosine's length: no default (24 Dec 2026: one pass over every faction's
# games is ~90M decisions, four of v16's; the old default of 8 would have run for days).
EPOCHS=${EPOCHS:?set it to the number of passes over the data, e.g. EPOCHS=1 bash train.sh}
# Running out of shared memory kills a reader hours into the run.
if [ "$SHM_MB" -lt $(( READERS * WORLD * SHM_PER_READER )) ]; then
  echo "/dev/shm has $SHM_MB MB free; $(( READERS * WORLD )) readers need ~$(( READERS * WORLD * SHM_PER_READER )) MB: raise the container's --shm-size" >&2
  exit 1
fi
# Rating input ON (user, 15/17 Nov 2026: it helped the top-20% run). It is no config key (that would change
# the feature key), so the run directory carries the RATING_INPUT marker play_head_to_head checks.
export GENERALS_RATING_INPUT=${GENERALS_RATING_INPUT:-1}
RUN=${RUN:-run}
mkdir -p "$RUN"
if [ "$GENERALS_RATING_INPUT" = 1 ]; then touch "$RUN/RATING_INPUT"; fi
EXTRA=()
if [ "$COMPILE" = 1 ]; then EXTRA+=(--compile); fi
if [ "$LR_SCHEDULE" = step ]; then EXTRA+=(--lr-step-decisions "$LR_STEP_DECISIONS"); fi
DATASET=${DATASET:-data/dataset.json}  # Or a thinned manifest next to it, e.g. data/dataset-r25.json.
if ! .venv/bin/python -B code/order_cleaning.py annotated "$DATASET"; then
  .venv/bin/python -B code/order_cleaning.py annotate "$DATASET" --workers "$(( $(nproc) < 48 ? $(nproc) : 48 ))"
fi
exec .venv/bin/python -B code/train_events.py train --dataset "$DATASET" --output "$RUN" \\
  --device cuda --epochs "$EPOCHS" --early-stopping-patience "$PATIENCE" --validations-per-epoch "$VALIDATIONS" \\
  --min-delta "$MIN_DELTA" --probe --seed TRAIN_SEED --threads 1 \\
  --world-size "$WORLD" --lanes "$LANES" --unroll "$UNROLL" --part-lanes "$PART_LANES" --cache-mib "$CACHE_MIB" \\
  --pair-budget 16000000 --checkpoint-seconds 600 \\
  --lr "$LR" --lr-warmup-updates "$WARMUP" --lr-schedule "$LR_SCHEDULE" --precision "$PRECISION" "${EXTRA[@]}" \\
  --reader-processes "$READERS" --prefetch-batches 2 \\
  --min-free-ram-mib 4096 --max-private-mib 1048576 --min-free-disk-gib 10 \\
  --max-gpu-mib $(( GPU_MIB * 9 / 10 )) --stop-file "$RUN/stop" "$@"
"""

# The network of a run: model-only settings (event_store.model_only), so the feature key and shards are unchanged.
# There is no default: without 'network' the config silently means the old 47M LSTM network (found 23 Dec 2026).
_DEEP = {'network': 'deep', 'effects': 'map', 'head_hidden': 512, 'entity_width': 512, 'entity_heads': 4, 'entity_head_width': 64}
SIZES = {'medium': {**_DEEP, 'core_width': 1024}, 'large': {**_DEEP, 'core_width': 1536}}


def check_shards(entries, source, report=None):
    """Bytes of the selected shards, each hashed in place: the upload sends exactly these."""
    from prepared_io import _digest
    total = 0
    for ordinal, entry in enumerate(entries, 1):
        if 'offloaded' in entry:  # Hashed before its upload (shard_offload.py); cloud_storage.py pull hashes it again.
            total += entry['bytes']
            continue
        path = Path(source)/entry['path']
        if not path.is_file() or _digest(path) != entry['archive_sha256']:
            raise ValueError('Shard missing or changed in '+str(source)+': '+entry['path'])
        total += path.stat().st_size
        if report and ordinal % 1000 == 0:
            report({'verified': ordinal, 'total': len(entries)})
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', required=True)
    parser.add_argument('--training', type=int, help='Training replays; omit to take every remaining one')
    parser.add_argument('--validation', type=int, default=1500,
                        help='Validation matches, stratified by length and rating (run_prepared_training.choose)')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--validation-from', help='Reuse the validation matches of an earlier dataset.json')
    import run_prepared_training as selection_options
    selection_options.add_archive_arguments(parser)
    parser.add_argument('--train-seed', type=int, default=123, help='Learner seed baked into train.sh (initialisation, shuffling)')
    parser.add_argument('--size', required=True,
                        help="The network: 'medium', 'large' (SIZES) or a JSON object of model-only settings naming a network")
    args = parser.parse_args()
    from engine_runtime import disable_power_throttling
    disable_power_throttling()
    from event_store import DATA_CONFIG, model_only
    widths = SIZES[args.size] if args.size in SIZES else json.loads(args.size)
    if not isinstance(widths, dict) or not model_only(widths):
        raise ValueError('The size must be model-only settings, none of: '+', '.join(sorted(DATA_CONFIG)))
    if 'network' not in widths:
        raise ValueError("Name the network ('deep'): without it the old LSTM network is built")
    import run_prepared_training as experiment
    from event_dataset import EventDataset
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError('Choose a new bundle directory')
    (output/'data').mkdir(parents=True); (output/'code').mkdir()
    started = time.time()
    doc, key = experiment.selection(args)
    # Repeat-order cleaning is the default (user, 30 Nov: clean 22-12 over plain at 10k); '{"order_cleaning": false}' opts out.
    doc['config'] = {'order_cleaning': True, **doc['config'], **widths}
    # Every model setting, before anything is hashed or uploaded (user: show the hidden ones); a missing one stops here.
    from event_policy import check_settings
    from event_store import feature_identity
    from generals_policy import NeuralPolicy
    settings = check_settings(doc['config'])
    print('Model settings:\n'+'\n'.join('  %s: %s' % (k, 'not set' if v is None else json.dumps(v))
                                       for k, v in settings.items()), flush=True)
    if feature_identity(NeuralPolicy(doc['config'], parameters=False)) != key:
        raise ValueError('The training config changes the feature key of its own shards')
    parameters = sum(value.data.size for value in NeuralPolicy(doc['config'], args.seed).parameters.values())
    experiment.save(output/'data/dataset.json', doc)
    # What cloud_storage.py pull takes out of the stored parts (unpack_shards.py).
    (output/'shards.txt').write_text(''.join(f"{e['archive_sha256']}  {e['path']}\n" for e in doc['entries']),
                                     encoding='utf-8', newline='\n')
    EventDataset(output/'data/dataset.json')  # The manifest's own checks.
    shard_bytes = check_shards(doc['entries'], experiment.DATA, lambda item: print(json.dumps(item), flush=True))
    import order_cleaning
    # Chunk sizes for the lanes, annotated once: here, or by train.sh on the instance when shards are only in storage.
    if order_cleaning.enabled(doc['config']) and not any('offloaded' in e for e in doc['entries']):
        order_cleaning.annotate(output/'data/dataset.json', 8, str(experiment.DATA))
    for script in sorted((ROOT/'scripts').glob('*.py')):
        shutil.copy2(script, output/'code'/script.name)
    (output/'replay-runtime').mkdir()
    # Relative positions read each map's ground-distance table (ground_distance.py): ship every cached table (~32 MB a
    # map; the manifests do not list the maps, and a missing table fails the read loudly).
    tables = []
    from relative_positions import relative
    if relative(doc['config']):
        import ground_distance
        tables = sorted(ground_distance.cache_directory().glob('*.gd'))
        if not tables:
            raise ValueError('Relative positions need the ground-distance tables (export with the current engine)')
        (output/'replay-runtime/ground-distance').mkdir()
        for table in tables:
            place = output/'replay-runtime/ground-distance'/table.name
            try:
                os.link(table, place)  # ~16 GB in all: no second copy on the workstation.
            except OSError:
                shutil.copy2(table, place)
    for name, text in (('setup.sh', SETUP), ('train.sh', TRAIN.replace('TRAIN_SEED', str(args.train_seed)))):
        (output/name).write_text(text, encoding='utf-8', newline='\n')
    summary = {'schema': 1, 'kind': 'generals_cloud_training_bundle', 'created': time.time(),
               'feature_key': key, 'dataset_sha256': experiment.digest(output/'data/dataset.json'),
               'training': sum(e['split'] == 'train' for e in doc['entries']),
               'validation': sum(e['split'] == 'validation' for e in doc['entries']),
               'enemy_unknown': sum(not e.get('faction_identities') for e in doc['entries']),
               'ground_tables': len(tables), 'shard_source': str(experiment.DATA), 'shard_bytes': shard_bytes, 'widths': widths, 'settings': settings,
               'parameters': parameters, 'train_seed': args.train_seed, 'selection': doc.get('selection'),
               'python': PYTHON, 'torch': TORCH, 'numpy': NUMPY, 'seconds': time.time()-started}
    experiment.save(output/'bundle.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
