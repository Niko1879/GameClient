"""The policy network's body for live play in few, larger GPU calls: TorchPolicyV3.encode_inputs and the core, the same equations.

A pass over a few looks is not limited by the GPU's arithmetic but by how many calls it takes (1,163 in the training code, 31 Dec 2026:
about 11 of a pass's 14 ms on the RX 6750 XT). The training code runs each unit group, and each pair of groups, on its own, padded to its
own size; here the groups are one more batch dimension. Only the attention is padded to the largest group; the matrix products run over
each group's real units, packed over the whole batch. Training keeps its code. test_torch_inference holds the two equal."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from generals_policy import ATTENTION_LAYERS, GROUPS, UNIT_GROUPS, group_sources
from network_alphastar import CORE_BLOCKS


def packing(values):
    """For merged inputs in NumPy, before they are staged: where each group's units are among its padded places, (groups, most units), and
    where each padded place's unit is among the packed ones, (groups, batch*width) flat over the groups. Unused entries are 0: never read."""
    valid = [values[f'group{g}_valid'][0] for g in range(UNIT_GROUPS)]
    width = max(present.shape[1] for present in valid)
    places = [(rows*width+slots) for rows, slots in (np.nonzero(present) for present in valid)]
    most = max(1, max(len(place) for place in places))
    packed, unpacked = np.zeros((UNIT_GROUPS, most), np.int64), np.zeros((UNIT_GROUPS, len(valid[0])*width), np.int64)
    for g, place in enumerate(places):
        packed[g, :len(place)] = place
        unpacked[g, place] = g*most+np.arange(len(place))
    return {'packed': (packed, 'int64'), 'unpacked': (unpacked, 'int64')}


def groups_offset(rows, step):
    """(n, 1, ...): step times each first index, to flatten the first two dimensions of what rows index."""
    return (torch.arange(len(rows), device=rows.device)*step).reshape(-1, *[1]*(rows.dim()-1))


class InferenceBody:
    def __init__(self, model, half=False):
        """half: the transformer and the core in half precision (31 Dec 2026: the odds of each order move by 0.04% on average)."""
        if len(model.groups) != UNIT_GROUPS or model.config['network'] != 'deep':
            raise ValueError("The inference body is the 'deep' network's, with effects on the map")
        self.model = model
        p, names, G = model.weights, model.groups, range(UNIT_GROUPS)
        size = model.widths['heads']*model.widths['head_width']
        # Every group's own weights stacked: (groups, inputs, outputs), biases and norms (groups, 1, outputs).
        matrix = lambda name: torch.stack([p[name.format(group)].detach() for group in names])
        vector = lambda name: matrix(name)[:, None]
        norm = lambda name: (vector(name+'_g'), vector(name+'_b'))
        self.layers = []
        for layer in range(ATTENTION_LAYERS):
            pair = lambda g, s, kind: p[f'attn{layer}_{names[g]}_{names[s]}_{kind}'].detach()
            attention, ffn = f'attn{layer}_{{}}', f'ffn{layer}_{{}}'
            # The training code joins a group's attention blocks itself first, then the others; here in source order.
            out = [p[f'attn{layer}_{name}_out_w'].detach().split(size) for name in names]
            entry = {'norm': norm(attention+'_ln'), 'ffn_norm': norm(ffn+'_ln'),
                     'project': torch.stack([torch.cat([pair(g, s, 'q') for s in G]+[pair(q, g, kind) for kind in ('k', 'v') for q in G], dim=1)
                                             for g in G]),
                     'out_w': torch.stack([torch.cat([out[g][group_sources(g, UNIT_GROUPS).index(s)] for s in G]) for g in G]),
                     'out_b': vector(attention+'_out_b'), 'in_w': matrix(ffn+'_in_w'), 'in_b': vector(ffn+'_in_b'),
                     'back_w': matrix(ffn+'_out_w'), 'back_b': vector(ffn+'_out_b')}
            if f'attn{layer}_ground_bias' in p:  # one row per (ground, line) bucket pair
                entry['bias'] = (p[f'attn{layer}_ground_bias'].detach()[:, None]+p[f'attn{layer}_line_bias'].detach()[None]).flatten(0, 1)
            self.layers.append(entry)
        self.final = norm('final_{}_ln')
        # What each unit gives the heads, the map and the pools: one matrix, split after.
        self.reads_w = torch.cat([matrix('key_{}_w'), matrix('scatter_{}_w'), matrix('pool_{}_k'), matrix('pool_{}_v')], dim=2)
        self.reads_b = torch.cat([vector('key_{}_b'), vector('scatter_{}_b')], dim=2)
        self.key, self.scatter = p[f'key_{names[0]}_w'].shape[1], p[f'scatter_{names[0]}_w'].shape[1]
        self.query = matrix('pool_{}_query')
        self.dtype = torch.float16 if half else model.dtype
        cast = lambda v: tuple(map(cast, v)) if isinstance(v, tuple) else v.to(self.dtype)
        self.layers = [{name: cast(value) for name, value in layer.items()} for layer in self.layers]
        self.final = cast(self.final)
        self.core_weights = {name: cast(value.detach()) for name, value in p.items() if name.startswith('core_')}

    def layer_norm(self, value, weights):
        return torch.addcmul(weights[1], F.layer_norm(value, value.shape[-1:], eps=1e-5), weights[0])

    def transform(self, x, index, valid, inputs):
        """TorchPolicyV3.group_transformer: x (groups, packed units, d), index and valid (groups, batch, width)."""
        groups, batch, width = index.shape
        heads, size = self.model.widths['heads'], self.model.widths['head_width']
        spread, gather = inputs['unpacked'].flatten(), (inputs['packed']+groups_offset(inputs['packed'], batch*width)).flatten()
        some = valid.any(dim=2)
        # Scores of a source's padding: -inf, unless the source group is empty (its attention is then zeroed).
        closed = torch.zeros((), dtype=x.dtype, device=x.device).expand_as(valid).masked_fill(~valid & some[:, :, None], -torch.inf)
        closed = closed[None, :, :, None, None].expand(groups, -1, -1, 1, 1, -1).flatten(0, 2)
        some = some[None, :, :, None, None, None].to(x.dtype)
        pairs = None
        if 'ground_buckets' in inputs:
            from relative_positions import LINE_BUCKETS
            buckets = inputs['ground_buckets'].int()*LINE_BUCKETS+inputs['line_buckets'].int()
            rows = torch.arange(batch, device=x.device)[None, None, :, None, None]
            pairs = buckets[rows, index[:, None, :, :, None], index[None, :, :, None, :]].flatten(0, 2)  # (groups*sources*batch, width, width)
        for layer in self.layers:
            out = torch.bmm(self.layer_norm(x, layer['norm']), layer['project']).flatten(0, 1).index_select(0, spread)
            out = out.reshape(groups, batch, width, 3, groups, heads, size)
            query = out[:, :, :, 0].permute(0, 3, 1, 4, 2, 5).flatten(0, 2)       # own group, source, batch
            key, value = (out[:, :, :, k].permute(3, 0, 1, 4, 2, 5).flatten(0, 2) for k in (1, 2))
            mask = closed if pairs is None else F.embedding(pairs, layer['bias']).permute(0, 3, 1, 2)+closed
            seen = F.scaled_dot_product_attention(query, key, value, attn_mask=mask).reshape(groups, groups, batch, heads, width, size)*some
            seen = seen.permute(0, 2, 4, 1, 3, 5).reshape(groups*batch*width, groups*heads*size)
            seen = seen.index_select(0, gather).reshape(groups, -1, groups*heads*size)
            x = x+torch.baddbmm(layer['out_b'], seen, layer['out_w'])
            hidden = F.relu(torch.baddbmm(layer['in_b'], self.layer_norm(x, layer['ffn_norm']), layer['in_w']))
            x = x+torch.baddbmm(layer['back_b'], hidden, layer['back_w'])
        return self.layer_norm(x, self.final)

    def core(self, x):
        """AlphaStarTorchPolicy.core for the 'deep' network."""
        p = self.core_weights
        x = F.relu(x.to(self.dtype) @ p['core_in_w']+p['core_in_b'])
        for block in range(CORE_BLOCKS):
            h = F.layer_norm(x, x.shape[-1:], p[f'core_res{block}_norm_g'], p[f'core_res{block}_norm_b'], eps=1e-5)
            x = x+F.relu(h @ p[f'core_res{block}_a']+p[f'core_res{block}_a_b']) @ p[f'core_res{block}_b']+p[f'core_res{block}_b_b']
        return self.model.normalize(x.to(self.model.dtype))

    def __call__(self, inputs):
        """(core output (rows, core), features, keys, 1x1 map): encode_inputs, then the core."""
        model, W = self.model, self.model.widths
        entity, tokens = model.entity_inputs(inputs)
        batch, count, d = entity.shape
        width = max(inputs[f'group{g}_index'].shape[1] for g in range(UNIT_GROUPS))
        index, valid = (torch.stack([F.pad(inputs[f'group{g}_{name}'], (0, width-inputs[f'group{g}_{name}'].shape[1]))
                                     for g in range(UNIT_GROUPS)]) for name in ('index', 'valid'))
        # Each group's packed units among all the batch's entities.
        rows = (index+groups_offset(index.transpose(0, 1), count).transpose(0, 1)).reshape(UNIT_GROUPS, -1)
        x = entity.flatten(0, 1).index_select(0, rows.gather(1, inputs['packed']).flatten()).reshape(UNIT_GROUPS, -1, d)
        x = self.transform(x.to(self.dtype), index, valid, inputs).to(model.dtype)
        reads = torch.bmm(x, self.reads_w)
        given, asked = reads.split([self.key+self.scatter, reads.shape[2]-self.key-self.scatter], dim=2)
        given = given+self.reads_b
        given = torch.cat([x, given[:, :, :self.key], F.relu(given[:, :, self.key:])], dim=2).flatten(0, 1)
        spread = inputs['unpacked'].flatten()
        # Back in entity order (entity_order); padding stays zero.
        given = given.index_select(0, spread)*valid.reshape(-1, 1)
        ordered = given.new_zeros((batch*count, given.shape[1])).index_add(0, rows.flatten(), given).reshape(batch, count, -1)
        features, keys, scattered = ordered.split([d, self.key, self.scatter], dim=2)
        spatial, map_embedding = model.encode_map(inputs, scattered, model.effect_image(inputs, tokens))
        features, keys = model.cell_context(inputs, spatial, features, keys)
        # TorchPolicyV3.pool of the three groups at once.
        heads, size, queries = W['heads'], W['head_width'], W['pool_queries']
        k, v = asked.flatten(0, 1).index_select(0, spread).reshape(UNIT_GROUPS, batch, width, 2, heads, size).permute(3, 0, 1, 4, 2, 5)
        q = self.query.reshape(UNIT_GROUPS, queries, heads, size).transpose(1, 2)[:, None]
        scores = q @ k.transpose(-1, -2)/math.sqrt(size)  # (groups, batch, heads, queries, width)
        seen = valid[:, :, None, None]
        weights = scores.masked_fill(~seen, torch.finfo(scores.dtype).min).softmax(dim=-1)*seen
        pools = (weights @ v).permute(1, 0, 3, 2, 4).reshape(batch, UNIT_GROUPS*queries*heads*size)
        effects = model.pool(tokens, inputs['effect_valid'], GROUPS[-1])
        core = self.core(torch.cat([model.scalars(inputs), pools, effects, map_embedding], dim=1))
        return core, features, keys, spatial
