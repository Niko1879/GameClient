"""Self-play games end once one side has clearly lost (user, 31 Dec 2026): a third of generation 1's playing time was spent on
games the critic already had under 2% for one side for a full minute (2,848 games; 0.7% of those were still won by it).

Every 10 s of the game its process shows the critic (on the inference server, scripts/inference_server.py --critic) both players'
own views. A side below LIMIT at every look for HOLD_SECONDS surrenders. A fixed share of games plays to the end all the same and
only notes who would have given up and when: how the model still learns to finish, and how the rule's mistakes are counted."""
from __future__ import annotations

import random

LIMIT, HOLD_SECONDS, LOOK_SECONDS = .003, 60, 10  # Was .02: a judge that has not seen the builds of the day is wrong more often there.


def plays_on(seed, share):
    """Whether this game plays to the end whatever the critic says: fixed by its seed."""
    return random.Random(f'plays-on {seed}').random() < share


class Rule:
    """When a side gives up, from the chance of player `us` at each look."""

    def __init__(self, us, them):
        self.sides, self.since = (us, them), {}

    def look(self, seconds, chance):
        """The player who surrenders now, or None."""
        for player, own in zip(self.sides, (chance, 1-chance)):
            if own >= LIMIT:
                self.since.pop(player, None)
            elif seconds-self.since.setdefault(player, seconds) >= HOLD_SECONDS:
                return player
        return None


class Referee:
    """generals_env.run_episode's `stop` hook."""
    coasts = True  # It needs no steps of its own: the engine still runs straight to the next decision.

    def __init__(self, ask, config, players, opponent, ticks_per_second, play_on):
        """players(): (us, them), known once the match has started. opponent: critic.WHO code of the other side."""
        from critic import any_faction_encoder, critic_config
        from generals_policy import NeuralPolicy
        self.ask, self.reference = ask, NeuralPolicy(config, parameters=False)
        self.encoder = any_faction_encoder(critic_config(config))
        self.players, self.opponent, self.rate, self.play_on = players, opponent, ticks_per_second, play_on
        self.homes, self.due, self.series, self.verdict = {}, 0, [], None

    def __call__(self, state, terrain):
        from critic import encode_pair, stage_rows
        from generals_policy import initial_home
        if not self.homes:
            self.us, self.them = self.players()
            self.rule, self.who = Rule(self.us, self.them), {str(self.us): 1, str(self.them): self.opponent}
            self.homes = {player: initial_home(state['observations'][str(player)]) for player in (self.us, self.them)}
        frame = state['frame']
        if self.verdict or frame < self.due:
            return None
        self.due = frame+LOOK_SECONDS*self.rate
        views = {player: state['observations'][str(player)] for player in (self.us, self.them)}
        rows = [stage_rows(self.reference, [row]) for row in
                encode_pair(self.encoder, terrain, self.homes, frame, views, self.us, self.who)]
        chance, *timed = self.ask(rows)
        self.series.append([frame, round(chance, 4)])
        loser = self.rule.look(frame/self.rate, chance)
        if loser is None:
            return None
        # The critic's time-discounted result here, for `us` at each of critic.DECAYS: what a game that stops now is worth. Calling it
        # won on the spot would count the time it still takes to finish as saved.
        self.verdict = dict(player=loser, frame=frame, us=self.us, timed=[round(value, 5) for value in timed])
        return None if self.play_on else 'surrendered'

    def result(self):
        return dict(played_on=self.play_on, surrender=self.verdict, chances=self.series)
