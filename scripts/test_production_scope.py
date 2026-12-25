"""Every playable side's production is learned, captured producers' included; scripted sides' is not."""
from collections import Counter
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from event_ingest import check_vocabulary
from event_policy import EventActor, default_config
from event_dataset import EventDataset
from event_store import feature_identity, write_shard
from generals_identity import hierarchy_config, every_production
from generals_policy import KINDS, NeuralPolicy, Unrepresentable
from prepared_io import _write_json
from replay_events import decisions, encoded_events
from test_fixtures import RECORDING, SMALL, observation_fixture


class ProductionScopeTests(unittest.TestCase):
    def setUp(self):
        vocabulary, self.obs, self.terrain = observation_fixture()
        vocabulary['types'] += ['GLAArmsDealer','GLATankScorpion','AmericaVehicleDozer',
                                'AmericaPowerPlant','Nuke_ChinaCommandCenter']
        vocabulary['templates'] += ['GLATankScorpion','AmericaPowerPlant']
        vocabulary['menus'].update({'GLAArmsDealer|train':['GLATankScorpion'],
            'AmericaVehicleDozer|build':['AmericaPowerPlant'],
            'Nuke_ChinaCommandCenter|train':['ChinaVehicleDozer']})
        self.config = default_config(vocabulary)
        self.config.update(SMALL)
        self.wide = copy.deepcopy(self.config)
        self.wide.pop('production_scope')
        self.wide['templates'] = vocabulary['templates']
        self.wide['identity_hierarchy'] = hierarchy_config(self.wide['types'],self.wide['templates'])
        for number,kind in ((30,'GLAArmsDealer'),(31,'GLATankScorpion'),
                            (32,'AmericaVehicleDozer'),(33,'AmericaPowerPlant'),
                            (40,'Nuke_ChinaCommandCenter')):
            entity=copy.deepcopy(self.obs['own_entities'][0])
            entity.update(id=number,type=kind,position=[200+number,250,0])
            self.obs['own_entities'].append(entity)
        self.policy = NeuralPolicy(self.config,5)
        self.encoded = self.policy.encoder.encode(self.obs,self.terrain,0)

    def row(self,frame,actions):
        return dict(frame=frame,observation=copy.deepcopy(self.obs),actions=actions,unsupported=[],
            imitation_loss_mask=True,hold_ticks=6,terminal_sample=False)

    def test_outputs_cover_every_playable_side(self):
        self.assertEqual(self.config['production_scope'],'every_faction')
        self.assertEqual(self.config['templates'],['AmericaPowerPlant','ChinaPowerPlant','ChinaVehicleDozer','GLATankScorpion'])
        self.assertEqual(every_production(self.wide),self.config)
        for changes in (dict(production_scope='unsupported'),dict(base_faction='Boss')):
            with self.assertRaises(ValueError): NeuralPolicy(dict(self.config,**changes))

    def captured(self):
        """The observation with the captured producers' own menus available."""
        obs=copy.deepcopy(self.obs)
        for e in obs['own_entities']:
            if e['id']==30: e['trainable_templates']=['GLATankScorpion']
            if e['id']==32: e['buildable_templates']=['AmericaPowerPlant']
        return obs

    def test_captured_producers_offer_everything_they_can_make(self):
        encoded=self.policy.encoder.encode(self.captured(),self.terrain,0)
        train=dict(kind='train',producer=30,template='GLATankScorpion')
        build=dict(kind='build',builder=32,template='AmericaPowerPlant',position=[300,400,0])
        for action in (train,build,dict(kind='move',units=[31],position=[400,500,0]),
                       dict(kind='attack',units=[31],target=99),dict(kind='sell',units=[30]),
                       dict(kind='rally',producer=30,position=[400,500,0])):
            teacher=self.policy.target(encoded,[action])
            self.assertEqual(teacher['kind'],action['kind'])
            self.assertTrue(self.policy.live_mask(encoded)[self.policy.action_choice(teacher)])
        # Nothing available now: masked, and the order is refused without ending the game.
        with self.assertRaises(Unrepresentable): self.policy.target(self.encoded,[train])

    def test_foreign_production_keeps_the_episode(self):
        stop=[dict(kind='stop',units=[10])]
        rows=[self.row(0,stop),self.row(30,[dict(kind='train',producer=30,template='GLATankScorpion')]),self.row(60,stop)]
        rows[1]['observation']=self.captured()
        game=dict(rows=rows,map=self.terrain,source_ticks_per_second=60,player=2,slot=0,replay_sha256=RECORDING)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            result=write_shard(root/'shards/a.zip',[game],self.policy,dict(match_key='test:scope'))
            episode,=result['index']['episodes']
            self.assertEqual((episode['slot'],episode['faction'],episode['commands']),(0,'FactionChina',3))
            _write_json(root/'dataset.json',dict(schema=1,kind='generals_event_dataset',config=self.config,
                entries=[dict(result,path='shards/a.zip',match_key='test:scope',split='train')]))
            loaded=[row for batch,_ in EventDataset(root/'dataset.json').batches('train',seed=3,epoch=0) for row in batch]
            self.assertEqual(sorted(row['frame'] for row in loaded),[0,30,60])
            teacher=next(row for row in loaded if row['frame']==30)
            self.assertEqual(self.config['templates'][teacher['target']['template']],'GLATankScorpion')

    def test_sciences_that_are_not_for_sale_are_never_offered(self):
        """The exporter's list held the MOAB (cost 0, "not purchasable") for every USA player: read or seen live, a row
        equals that of an engine that leaves it out."""
        from test_event_training_batches import assert_same
        sale,fake=self.config['sciences'][:2]
        def rows(*offers):
            result=[self.row(30*i,[dict(kind='stop',units=[10])]) for i in range(len(offers))]
            for row,offer in zip(result,offers): row['observation']['player'].update(purchasable_sciences=list(offer))
            result.append(self.row(30*len(offers),[dict(kind='science',science=sale)]))
            result[-1]['observation']['player'].update(purchasable_sciences=[*offers[-1]],science_points=1)
            return result
        def loaded(root,games):
            result=write_shard(root/'shards/a.zip',[dict(rows=games,map=self.terrain,source_ticks_per_second=60,player=2,
                replay_sha256=RECORDING)],self.policy,dict(match_key='test:scope'))
            _write_json(root/'dataset.json',dict(schema=1,kind='generals_event_dataset',config=self.config,
                entries=[dict(result,path='shards/a.zip',match_key='test:scope',split='train')]))
            return sorted((row for batch,_ in EventDataset(root/'dataset.json').batches('train',seed=3,epoch=0) for row in batch),
                          key=lambda row:row['frame'])
        listed,fixed=rows([],[fake],[sale,fake]),rows([],[],[sale])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            as_stored=loaded(root/'before',listed)
            with patch('generals_policy.UNBUYABLE_SCIENCES',(fake,)):
                repaired,expected=loaded(root/'listed',listed),loaded(root/'fixed',fixed)
                actor=EventActor(self.policy)
                live=[actor._encode(row['observation'],self.terrain,row['frame']) for row in listed]
        science=KINDS.index('science')
        self.assertEqual([bool(row['encoded']['_training_legality']['verb'][science]) for row in as_stored],[False,True,True,True])
        self.assertEqual([bool(row['encoded']['_training_legality']['verb'][science]) for row in repaired],[False,False,True,True])
        assert_same(self,repaired,expected)
        for row,encoded in zip(repaired,live):
            for name in ('purchasable_sciences','player_flags'):
                np.testing.assert_array_equal(encoded[name],row['encoded'][name])
            np.testing.assert_array_equal(self.policy.live_mask(encoded),row['encoded']['_training_legality']['action'])

    def test_science_rows_train_the_selected_action_only(self):
        from train_events import EventLearner
        science=self.config['sciences'][0]
        rows=[self.row(0,[dict(kind='stop',units=[10])]),self.row(30,[dict(kind='science',science=science)])]
        rows[1]['observation']['player'].update(purchasable_sciences=[science],science_points=1)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            result=write_shard(root/'shards/a.zip',[dict(rows=rows,map=self.terrain,source_ticks_per_second=60,player=2,
                replay_sha256=RECORDING)],self.policy,dict(match_key='test:scope'))
            _write_json(root/'dataset.json',dict(schema=1,kind='generals_event_dataset',config=self.config,
                entries=[dict(result,path='shards/a.zip',match_key='test:scope',split='train')]))
            loaded=[row for batch,_ in EventDataset(root/'dataset.json').batches('train',seed=3,epoch=0) for row in batch]
        self.assertEqual({row['target']['kind'] for row in loaded},{'stop','science'})
        for events in (loaded,[row for row in loaded if row['target']['kind']=='science']):
            learner=EventLearner(self.policy,device='cpu',threads=1)
            self.assertTrue(all(np.isfinite(value) for value in learner.batch(events,train=True).values()))

    def test_entity_tracks_link_rows_by_first_sight(self):
        base = copy.deepcopy(self.obs)
        later = copy.deepcopy(base)
        gone = later['own_entities'].pop()
        later['known_nonowned_entities'].append(
            {**later['known_nonowned_entities'][0], 'id': 3})  # a low engine ID, seen late
        rows = [{**self.row(frame, [dict(kind='stop', units=[10])]), 'observation': obs}
                for frame, obs in ((0, base), (30, later), (60, base))]
        stored = list(encoded_events(self.policy, dict(rows=rows, map=self.terrain, source_ticks_per_second=60, player=2,
                                                       replay_sha256=RECORDING), Counter()))
        self.assertEqual(len(stored), 3)
        linked = [dict(zip((e['id'] for e in row['encoded']['entities']), row['encoded']['entity_tracks'].tolist())) for row in stored]
        self.assertEqual(linked[0], linked[2])
        self.assertNotIn(gone['id'], linked[1])
        self.assertEqual({k: v for k, v in linked[1].items() if k != 3}, {k: v for k, v in linked[0].items() if k != gone['id']})
        self.assertEqual(linked[1][3], len(linked[0])+1)

    def test_generals_production_is_learned_and_played_as_vanilla_twins(self):
        from generals_identity import production_twin
        self.assertEqual(production_twin(self.config,'Nuke_ChinaVehicleDozer'),'ChinaVehicleDozer')
        self.assertEqual(production_twin(self.config,'Tank_ChinaTankEmperor'),'ChinaTankOverlord')
        # The Infantry General (29 Nov): its own units by prefix, its Minigunner as the Red Guard it replaces.
        self.assertEqual(production_twin(self.config,'Infa_ChinaVehicleDozer'),'ChinaVehicleDozer')
        self.assertEqual(production_twin(self.config,'Infa_ChinaInfantryMiniGunner'),'ChinaInfantryRedguard')
        self.assertEqual(production_twin(self.config,'GLATankScorpion'),'GLATankScorpion')
        self.assertEqual(production_twin(self.wide,'Nuke_ChinaVehicleDozer'),'Nuke_ChinaVehicleDozer')
        obs=copy.deepcopy(self.obs)
        nuke=next(e for e in obs['own_entities'] if e['id']==40)
        nuke['trainable_templates']=['Nuke_ChinaVehicleDozer']
        obs['player']['faction']='FactionChinaNukeGeneral'
        encoded=self.policy.encoder.encode(obs,self.terrain,0)
        action=dict(kind='train',producer=40,template='Nuke_ChinaVehicleDozer')
        teacher=self.policy.target(encoded,[action])
        self.assertEqual(self.config['templates'][teacher['template']],'ChinaVehicleDozer')
        played=self.policy.decide(encoded,teacher=teacher)[0][0]
        self.assertEqual(played['template'],'Nuke_ChinaVehicleDozer')
        rows=[self.row(0,[action]),self.row(30,[action])]
        for row in rows: row['observation']=obs
        counts=Counter(); events=list(decisions(rows,self.config,counts))
        self.assertEqual([event['source']['frame'] for event in events],[0,30])

    def test_vocabulary_check_ignores_only_out_of_scope_production(self):
        check_vocabulary(self.config,self.wide)
        observed=copy.deepcopy(self.wide)
        observed['templates'].append('ChinaMissingUnit')
        with self.assertRaisesRegex(ValueError,'ChinaMissingUnit'): check_vocabulary(self.config,observed)
        observed=copy.deepcopy(self.wide); observed['types'].append('UnknownEnemyUnit')
        with self.assertRaisesRegex(ValueError,'UnknownEnemyUnit'): check_vocabulary(self.config,observed)

if __name__ == '__main__': unittest.main()
