"""RL against the skirmish AI, on the rented GPU: one policy-gradient update (rl_vs_ai.py uploads and starts it).

~/rl/updates/UPDATE holds rl.json (dataset entries of our games), advantages.json (RowWeights games), settings.json
and shards/. Builds UPDATE/data/dataset.json from the games (order-cleaning annotated here), a seeded sample of
human train matches (human_per_game per game, the anchor, weight human_weight) and the human validation matches
(the drift monitor: validation NLL is unweighted), trains from the init checkpoint for the set epochs at a constant
LR with a fresh optimizer, and writes ~/rl/ckpt/UPDATE/weights.npz (parameters + metadata) for the inference servers
and the actors. UPDATE/DONE (or FAILED) marks the end; UPDATE/result.json has the counts and validation.
With UPDATE/critic.json (the learned critic), rl_critic_learned.py first fine-tunes the critic and writes
advantages.json from it (UPDATE/critic.log, critic-summary.json).

  .venv/bin/python -B code/rl_learner.py UPDATE      (cwd ~/rl)
"""
import json
import os
import random
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

HOME = Path.home()/'rl'


def main(update):
    u = HOME/'updates'/update
    settings = json.loads((u/'settings.json').read_text())
    env = dict(os.environ, PYTHONPATH=str(HOME/'code'))
    python = str(HOME/'.venv/bin/python')
    # A rerun after a crash (19 Dec: u81's training ran out of GPU memory at epoch 2) keeps what is done: the critic
    # stage wrote advantages.json last, and the training resumes from its latest checkpoint.
    if (u/'critic.json').exists() and not (u/'advantages.json').exists():
        # before the learner: the critic's fine-tune and scoring have the GPU alone
        with (u/'critic.log').open('a') as log:
            code = subprocess.run([python, '-B', str(HOME/'code/rl_critic_learned.py'), update], env=env,
                                  cwd=HOME/'code', stdout=log, stderr=subprocess.STDOUT).returncode
        if code == 3:  # the retrained critic lost its gate: no update on a stale critic (rl_critic_learned.reject)
            (u/'CRITIC_REJECTED').touch()
            return False
        if code:
            raise subprocess.CalledProcessError(code, 'rl_critic_learned.py')
    data = u/'data'
    data.mkdir(parents=True, exist_ok=True)
    human = json.loads((HOME/'human.json').read_text())
    header = {k: v for k, v in human.items() if k != 'entries'}
    rl = json.loads((u/'rl.json').read_text())
    for entry in rl:
        link = data/entry['path']
        if not link.exists():
            link.hardlink_to(u/'shards'/entry['path'])
    rl_doc = data/'rl-only.json'
    rl_doc.write_text(json.dumps({**header, 'entries': rl}))
    subprocess.run([python, '-B', str(HOME/'code/order_cleaning.py'), 'annotate', str(rl_doc), '--workers', '8'],
                   check=True, env=env, cwd=HOME/'code', stdout=subprocess.DEVNULL)
    rl = json.loads(rl_doc.read_text())['entries']
    train = [e for e in human['entries'] if e['split'] == 'train']
    validation = [e for e in human['entries'] if e['split'] == 'validation']
    sample = random.Random(settings['seed']).sample(train, min(len(train), round(settings['human_per_game']*len(rl))))
    for entry in sample+validation:
        link = data/entry['path']
        if not link.exists():
            link.hardlink_to(HOME/'human'/entry['path'])
    (data/'dataset.json').write_text(json.dumps({**header, 'entries': sample+validation+rl}))
    advantages = json.loads((u/'advantages.json').read_text())
    (u/'weights.json').write_text(json.dumps({'human_weight': settings['human_weight'],
                                              'gae_lambda': settings['gae_lambda'], 'weighting': settings['weighting'],
                                              'awr_beta': settings['awr_beta'], 'awr_max': settings['awr_max'],
                                              # KL to the anchor policy on the game rows (RowWeights): the run's
                                              # start, or a later checkpoint (settings kl_reference, 15 Dec)
                                              'kl_weight': settings['kl_weight'],
                                              'kl_reference': str(HOME/settings.get('kl_reference', 'ckpt/u0/weights.npz')),
                                              # PPO's behaviour policy: the checkpoint that played these games
                                              'ppo_old': str(HOME/settings['init']),
                                              'ppo_clip': settings.get('ppo_clip', 0.2),
                                              'ppo_dual': settings.get('ppo_dual', 3.0),
                                              'games': advantages}))
    command = [python, '-B', str(HOME/'code/train_events.py'), 'train',
               '--dataset', str(data/'dataset.json'), '--output', str(u/'run'), '--init', str(HOME/settings['init']),
               '--advantages', str(u/'weights.json'), '--device', 'cuda', '--epochs', str(settings['epochs']),
               '--validations-per-epoch', '1', '--early-stopping-patience', '0', '--seed', str(settings['seed']),
               '--threads', '1', '--lanes', str(settings['lanes']), '--unroll', str(settings['unroll']),
               '--part-lanes', '16', '--cache-mib', '256', '--pair-budget', '16000000', '--checkpoint-seconds', '600',
               '--lr', str(settings['lr']), '--lr-schedule', 'constant', '--precision', 'bf16',
               '--reader-processes', str(settings['reader_processes']), '--prefetch-batches', '2',
               '--min-free-ram-mib', '4096', '--max-private-mib', '1048576', '--min-free-disk-gib', '5',
               '--max-gpu-mib', str(settings['max_gpu_mib']),
               *(['--resume', str(u/'run'/'latest.npz')] if (u/'run'/'latest.npz').exists() else [])]
    (u/'run').mkdir(exist_ok=True)
    (u/'run'/'RATING_INPUT').touch()
    with (u/'train.log').open('w') as log:
        subprocess.run(command, check=True, env=dict(env, GENERALS_RATING_INPUT='1'), cwd=HOME/'code',
                       stdout=log, stderr=subprocess.STDOUT)
    target = HOME/'ckpt'/update
    target.mkdir(parents=True, exist_ok=True)
    with np.load(u/'run'/'latest.npz', allow_pickle=False) as source:
        kept = {k: source[k] for k in source.files if k == 'metadata' or k.startswith('p_')}
    np.savez(target/'weights.part.npz', **kept)
    os.replace(target/'weights.part.npz', target/'weights.npz')
    (target/'RATING_INPUT').touch()
    report = json.loads((u/'run'/'report.json').read_text())
    last = report['history'][-1]
    result = dict(update=update, rl_entries=len(rl), human_train=len(sample), human_validation=len(validation),
                  optimizer_updates=report['optimizer_updates'], train_seconds=round(last['train_seconds']),
                  validation_nll=round(last['validation']['mean_nll'], 4),
                  validation_accuracy=round(last['validation']['decision_accuracy'], 4))
    (u/'result.json').write_text(json.dumps(result, default=str))
    if json.loads((u/'critic.json').read_text()).get('retrain') if (u/'critic.json').exists() else False:
        # The next update's sliding-window critic, on the GPU while its games are collected (rl_critic_learned.retrain).
        following = f'u{int(update[1:])+1}'
        with (HOME/'critic'/f'{following}.prepare.log').open('a') as log:
            subprocess.Popen([python, '-B', str(HOME/'code/rl_critic_learned.py'), following, '--prepare'], env=env,
                             cwd=HOME/'code', stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(result, default=str))
    return True


if __name__ == '__main__':
    done = HOME/'updates'/sys.argv[1]
    try:
        if main(sys.argv[1]):
            (done/'DONE').touch()
    except BaseException:
        (done/'FAILED').write_text(traceback.format_exc())
        raise
