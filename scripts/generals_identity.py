"""Serializable object-family and faction identities for the learner.

Names describe the equipment's lineage, not its current owner's faction. Only
observed template names and the controlled player's own faction are consumed.
Unknown prefixes stay distinct; this is parameter sharing, not engine aliases.
"""
from __future__ import annotations

import numpy as np
import copy
from functools import lru_cache


BASE_FACTIONS = ('<unknown>', 'USA', 'China', 'GLA')
GENERALS = ('<unknown>', 'vanilla', 'air_force', 'laser', 'superweapon',
            'tank', 'infantry', 'nuke', 'toxin', 'demolition', 'stealth')
PREFIXES = {
    'AirF_': ('USA', 'air_force'), 'Lazr_': ('USA', 'laser'),
    'SupW_': ('USA', 'superweapon'), 'Tank_': ('China', 'tank'),
    'Infa_': ('China', 'infantry'), 'Nuke_': ('China', 'nuke'),
    'Chem_': ('GLA', 'toxin'), 'Demo_': ('GLA', 'demolition'),
    'Slth_': ('GLA', 'stealth'),
    # The Air Force General's own Chinook (AFG_AmericaVehicleChinook), beside its AirF_ templates (21 Dec 2026).
    'AFG_': ('USA', 'air_force'),
}
PLAYER_FACTIONS = {
    'FactionAmerica': ('USA', 'vanilla'), 'FactionChina': ('China', 'vanilla'),
    'FactionGLA': ('GLA', 'vanilla'),
    'FactionAmericaAirForceGeneral': ('USA', 'air_force'),
    'FactionAmericaLaserGeneral': ('USA', 'laser'),
    'FactionAmericaSuperWeaponGeneral': ('USA', 'superweapon'),
    'FactionChinaTankGeneral': ('China', 'tank'),
    'FactionChinaInfantryGeneral': ('China', 'infantry'),
    'FactionChinaNukeGeneral': ('China', 'nuke'),
    'FactionGLAToxinGeneral': ('GLA', 'toxin'),
    'FactionGLADemolitionGeneral': ('GLA', 'demolition'),
    'FactionGLAStealthGeneral': ('GLA', 'stealth'),
}
# Separate the major archetypes already identified by the user. Other general
# differences are represented by trainable residuals, not assumed nonexistent.
FAMILY_OVERRIDES = {
    'SupW_AmericaPatriotBattery': 'AmericaPatriotBattery::EMP',
    'Lazr_AmericaPatriotBattery': 'AmericaPatriotBattery::laser',
    'Chem_GLATunnelNetwork': 'GLATunnelNetwork::toxin',
    'Chem_GLASneakAttackTunnelNetwork': 'GLASneakAttackTunnelNetwork::toxin',
    'Chem_GLASneakAttackTunnelNetworkStart': 'GLASneakAttackTunnelNetworkStart::toxin',
}


def template_identity(name):
    """Return a candidate family plus explicit base/general identity."""
    family, base, general = name, '<unknown>', '<unknown>'
    for prefix, lineage in PREFIXES.items():
        if name.startswith(prefix) and len(name) > len(prefix):
            family, (base, general) = name[len(prefix):], lineage
            break
    else:
        # FakeGLA...: GLA's decoy buildings (vanilla; a general's are Demo_FakeGLA... etc. through PREFIXES).
        for prefix, faction in (('America', 'USA'), ('China', 'China'), ('GLA', 'GLA'), ('FakeGLA', 'GLA')):
            if name.startswith(prefix):
                base, general = faction, 'vanilla'
                break
    return FAMILY_OVERRIDES.get(name, family), base, general


# One production vocabulary for every policy (user, 22 Dec 2026): each base faction's vanilla choices, because a
# player can use everything a captured building or stolen dozer offers. Bosses and other scripted sides stay out.
SCOPE = 'every_faction'
BASES = BASE_FACTIONS[1:]


@lru_cache(maxsize=None)
def _vanilla(name):
    # Base faction and general depend only on the constant prefix table.
    return name in OWN_CHOICES or template_identity(name)[2] == 'vanilla'


# Four-faction China (user, 14 Nov 2026; Infantry General added 29 Nov): Tank, Infantry and Nuke generals'
# production is learned and played as its vanilla twin, so the output vocabulary stays vanilla China's. The general
# stays visible through entity types and the player identity. Each general's unique unit maps to the vanilla unit it
# replaces: the Emperor is the Overlord, the Infantry General's Minigunner its Red Guard.
TWIN_OVERRIDES = {'Tank_ChinaTankEmperor': 'ChinaTankOverlord',
                  'Infa_ChinaInfantryMiniGunner': 'ChinaInfantryRedguard',
                  # A script-only button of the Stealth General's Arms Dealer, after their real bike's.
                  'GLAVehicleCombatBikeTerrorist': 'GLAVehicleCombatBike'}

# Production with no vanilla counterpart, a choice of its own: the Air Force General trains the plain Chinook (AFG_)
# and the armed Combat Chinook at the same Supply Center.
OWN_CHOICES = frozenset({'AirF_AmericaVehicleChinook'})


def base_players(base):
    """The player factions a base faction's policy plays: vanilla and its three generals."""
    return tuple(name for name, (owner, _) in PLAYER_FACTIONS.items() if owner == base)


def policy_factions(config):
    """The player factions a policy plays: its 'base_faction' entry's (model-only), every one without it."""
    base = config.get('base_faction')
    return tuple(PLAYER_FACTIONS) if base is None else base_players(base)


@lru_cache(maxsize=None)
def _twin(name):
    if name in OWN_CHOICES:
        return name
    twin = TWIN_OVERRIDES.get(name)
    if twin is None:
        prefix = next((p for p in PREFIXES if name.startswith(p)), None)
        if prefix is None:
            return name
        twin = name[len(prefix):]
    return twin if _vanilla(twin) else name


def production_twin(config, name):
    """The vanilla template a general's production template is learned as (identity otherwise)."""
    if config.get('production_scope') is None or not isinstance(name, str):
        return name
    return _twin(name)


def in_production_scope(config, name):
    """Whether a (twinned) template belongs to a playable side, whoever owns or observes it."""
    scope = config.get('production_scope')
    if scope is None:
        return True
    if scope != SCOPE:
        raise ValueError('Unsupported production scope: '+str(scope))
    return _vanilla(name)


def every_production(config):
    """Every playable side's production, commands and sciences as output choices; scripted sides' left out."""
    result = copy.deepcopy(config)
    result['production_scope'] = SCOPE
    allowed = {production_twin(result, name) for key, values in result['menus'].items()
               if key.rsplit('|', 1)[1] in ('build', 'train')
               and in_production_scope(result, production_twin(result, key.rsplit('|', 1)[0])) for name in values}
    allowed = {name for name in allowed if in_production_scope(result, name)}
    # A producer is looked up by its vanilla twin, so that menu also needs what only a general's own building offers
    # (the Air Force Supply Center's armed Chinook); what an actor can really train is its trainable_templates.
    for key, values in config['menus'].items():
        owner, operation = key.rsplit('|', 1)
        twin = production_twin(result, owner)
        if operation in ('build', 'train') and twin != owner and in_production_scope(result, twin):
            menu = result['menus'].setdefault(twin+'|'+operation, [])
            menu += sorted({production_twin(result, name) for name in values} & allowed
                           - {production_twin(result, name) for name in menu})
    # A twin is learned as its vanilla unit, never as a choice of its own.
    result['templates'] = sorted(allowed - set(TWIN_OVERRIDES))
    if not result['templates']:
        raise ValueError('Vanilla production needs a nonempty native production menu')
    # The generals' buttons (their upgrades, abilities and powers) are learned under their own names: a producer
    # counts by its vanilla twin (user, 15 Nov 2026), and so do the generals' shortcut bars and science trees.
    offered = {name for owner, names in result['command_menus'].items()
               if in_production_scope(result, production_twin(result, owner)) for name in names}
    for side in PLAYER_FACTIONS:
        offered.update(result['command_shortcuts'].get(side, []))
    result['commands'] = sorted(set(result['commands']) & offered)
    result['sciences'] = sorted({name for side in PLAYER_FACTIONS for name in result['promotions'].get(side, [])})
    result['identity_hierarchy'] = hierarchy_config(result['types'], result['templates'])
    return result


def validate_production_scope(config):
    if config.get('production_scope') not in (None, SCOPE):
        raise ValueError('Unsupported production scope')
    if config.get('production_scope') is not None:
        if any(not in_production_scope(config, name) for name in config['templates']):
            raise ValueError('Policy template outside declared production scope')
    if config.get('base_faction') not in (None, *BASES):
        raise ValueError('Unknown base faction')
    if any(config['command_info'].get(name, [None])[0] not in ('upgrade', 'ability') for name in config['commands']):
        raise ValueError('Policy command outside the native command catalogue')


def player_faction(config, identity):
    """The native player faction of an encoded (base faction, general) index pair, or None."""
    pair = [int(value) for value in identity]
    return next((name for name, indices in config['identity_hierarchy']['player_factions'].items()
                 if list(indices) == pair), None)


def hierarchy_config(types, templates):
    """Freeze all mappings in the checkpoint, including unobserved catalogue types."""
    objects = ['<unknown>'] + sorted((set(types) | set(templates)) - {'<unknown>'})
    identities = [template_identity(name) for name in objects]
    families = ['<unknown>'] + sorted({row[0] for row in identities} - {'<unknown>'})
    object_ids = {name: i for i, name in enumerate(objects)}
    family_ids = {name: i for i, name in enumerate(families)}
    base_ids = {name: i for i, name in enumerate(BASE_FACTIONS)}
    general_ids = {name: i for i, name in enumerate(GENERALS)}
    return {'objects': objects, 'families': families,
            'base_factions': list(BASE_FACTIONS), 'generals': list(GENERALS),
            'object_families': [family_ids[row[0]] for row in identities],
            'object_base_factions': [base_ids[row[1]] for row in identities],
            'object_generals': [general_ids[row[2]] for row in identities],
            'type_objects': [object_ids[name] for name in types],
            'template_objects': [object_ids[name] for name in templates],
            'player_factions': {name: [base_ids[base], general_ids[general]]
                                for name, (base, general) in PLAYER_FACTIONS.items()}}


class IdentityHierarchy:
    """Validate and cache the mappings stored alongside the policy weights."""
    def __init__(self, config):
        self.config = config['identity_hierarchy']
        for key in ('objects', 'families', 'base_factions', 'generals'):
            names = self.config[key]
            if not names or names[0] != '<unknown>' or len(set(names)) != len(names):
                raise ValueError('Invalid identity hierarchy vocabulary: ' + key)
        self.objects = {name: i for i, name in enumerate(self.config['objects'])}
        count = len(self.objects)
        def indices(key, size, length):
            values = self.config[key]
            if len(values) != length or any(type(i) is not int or not 0 <= i < size for i in values):
                raise ValueError('Invalid identity hierarchy indices: ' + key)
            return np.asarray(values, dtype=int)
        self.families = indices('object_families', len(self.config['families']), count)
        self.base_factions = indices('object_base_factions', len(self.config['base_factions']), count)
        self.generals = indices('object_generals', len(self.config['generals']), count)
        self.type_objects = indices('type_objects', count, len(config['types']))
        self.template_objects = indices('template_objects', count, len(config['templates']))
        for names, mapped in ((config['types'], self.type_objects),
                              (config['templates'], self.template_objects)):
            if any(self.config['objects'][i] != name for name, i in zip(names, mapped)):
                raise ValueError('Identity hierarchy does not match exact template vocabulary')
        for lineage in self.config['player_factions'].values():
            if (len(lineage) != 2 or any(type(i) is not int for i in lineage)
                    or not 0 <= lineage[0] < len(self.config['base_factions'])
                    or not 0 <= lineage[1] < len(self.config['generals'])):
                raise ValueError('Invalid player faction hierarchy')

    def player_identity(self, faction):
        return tuple(self.config['player_factions'].get(faction, (0, 0)))
