import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.npenv import (DIVISION_FEATURES, EDGE_FEATURES, GLOBAL_FEATURES, MOVE0,
                       NODE_FEATURES, GraphEnv)
from src.nppolicies import greedy_attack

# --------------------------------------------------------------------------
# Dummy observation and reference action
#
# A real starting position (seed 0, West's point of view) as tensors, so the
# shapes, masks and division locations are consistent. The reference action
# is what the scripted greedy_attack policy does in that position.
# --------------------------------------------------------------------------

_env = GraphEnv()
_obs, _ = _env.reset(seed=0)

# static graph, the same for every observation
graph = {k: torch.from_numpy(np.array(v)) for k, v in _env.graph.items()}
# edge_index      (2, E)   int64     E = 1926 directed borders
# static_node     (N, 13)  float32   N = 384 provinces
# static_edge     (E, 5)   float32
# neighbor_table  (N, 9)   int64     move 3+k from province i -> neighbor_table[i, k], -1 = none
# neighbor_edge   (N, 9)   int64

# one side's observation
obs = {k: torch.from_numpy(v) for k, v in _obs["west"].items()}
# node            (N, 21)  float32
# edge            (E, 5)   float32
# division        (D, 22)  float32   D = 100 slots, column 0 = slot in use
# division_loc    (D,)     int64     -1 = empty slot
# division_target (D,)     int64     -1 = not moving
# action_mask     (D, 12)  bool
# global          (7,)     float32

# reference action: one int per division slot, 0..11 (0 NOOP, 1 HOLD, 2 AUTO, 3+k move)
action = torch.from_numpy(greedy_attack(_obs["west"], _env.graph))   # (D,) int64


# --------------------------------------------------------------------------
# Model: GNN over provinces + transformer over divisions
#
#   provinces --GNN--> node embeddings (each layer also mixes in a global summary,
#                      since the map is 24 hops across and a few layers see only locally)
#   division token = MLP(division features) + node embedding at its location
#                    (+ at its move target), with one extra global token in front
#   transformer over [global token, divisions], empty slots masked out
#   logits: NOOP/HOLD/AUTO from a small head; move k scored by comparing the
#           division with the neighbour province k and the border it crosses
#   value: from the global token
#
# All inputs are batched: obs tensors have a leading B; graph tensors do not.
# --------------------------------------------------------------------------


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


def gather_rows(x, idx):
    """x (B, N, d), idx (B, ...) with -1 allowed -> (B, ..., d); -1 rows come out as garbage, mask them."""
    B = x.shape[0]
    flat = idx.clamp(min=0).reshape(B, -1)
    out = x[torch.arange(B, device=x.device)[:, None], flat]
    return out.reshape(*idx.shape, x.shape[-1])


class GNNLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.msg = mlp(3 * d, d, d)
        self.upd = mlp(3 * d, d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, e, src, dst, inv_deg, g):
        # h (B, N, d), e (B, E, d), g (B, d)
        m = self.msg(torch.cat([h[:, src], h[:, dst], e], -1))          # (B, E, d)
        agg = torch.zeros_like(h).index_add_(1, dst, m) * inv_deg       # mean over incoming
        g = g[:, None].expand_as(h)
        return self.norm(h + self.upd(torch.cat([h, agg, g], -1)))


class Policy(nn.Module):
    def __init__(self, graph, n_actions, node_f=len(NODE_FEATURES), edge_f=len(EDGE_FEATURES),
                 div_f=len(DIVISION_FEATURES), glob_f=len(GLOBAL_FEATURES),
                 d=64, gnn_layers=4, tf_layers=2, heads=4):
        super().__init__()
        for k in ("edge_index", "static_node", "static_edge", "neighbor_table", "neighbor_edge"):
            self.register_buffer(k, graph[k].clone(), persistent=False)
        N = self.static_node.shape[0]
        deg = torch.zeros(N).index_add_(0, self.edge_index[1], torch.ones(self.edge_index.shape[1]))
        self.register_buffer("inv_deg", (1.0 / deg.clamp(min=1))[:, None], persistent=False)
        self.n_fixed = MOVE0
        assert n_actions == MOVE0 + self.neighbor_table.shape[1]

        self.node_in = mlp(self.static_node.shape[1] + node_f, d, d)
        self.edge_in = mlp(self.static_edge.shape[1] + edge_f, d, d)
        self.glob_in = mlp(glob_f, d, d)
        self.gnn = nn.ModuleList(GNNLayer(d) for _ in range(gnn_layers))
        self.glob_upd = nn.ModuleList(mlp(2 * d, d, d) for _ in range(gnn_layers))

        self.div_in = mlp(div_f, d, d)
        self.target_in = nn.Linear(d, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, tf_layers, enable_nested_tensor=False)

        self.fixed_head = mlp(d, d, self.n_fixed)
        self.q = nn.Linear(d, d)
        self.k = mlp(2 * d, d, d)
        self.value_head = mlp(d, d, 1)
        self.scale = d ** -0.5

    def forward(self, obs):
        B = obs["node"].shape[0]
        src, dst = self.edge_index
        h = self.node_in(torch.cat([self.static_node.expand(B, -1, -1), obs["node"]], -1))
        e = self.edge_in(torch.cat([self.static_edge.expand(B, -1, -1), obs["edge"]], -1))
        g = self.glob_in(obs["global"])
        for layer, gu in zip(self.gnn, self.glob_upd):
            h = layer(h, e, src, dst, self.inv_deg, g)
            g = g + gu(torch.cat([g, h.mean(1)], -1))

        # division tokens
        valid = obs["division"][..., 0] > 0.5                               # (B, D)
        loc, tgt = obs["division_loc"], obs["division_target"]
        tok = self.div_in(obs["division"]) + gather_rows(h, loc)
        tok = tok + self.target_in(gather_rows(h, tgt)) * (tgt >= 0)[..., None]
        x = torch.cat([g[:, None], tok], 1)                                  # (B, 1 + D, d)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~valid], 1)
        x = self.tf(x, src_key_padding_mask=pad)
        g, tok = x[:, 0], x[:, 1:]

        # logits
        fixed = self.fixed_head(tok)                                         # (B, D, 3)
        nb = self.neighbor_table[loc.clamp(min=0)]                           # (B, D, K)
        nbe = self.neighbor_edge[loc.clamp(min=0)]
        key = self.k(torch.cat([gather_rows(h, nb), gather_rows(e, nbe)], -1))   # (B, D, K, d)
        move = (self.q(tok)[:, :, None] * key).sum(-1) * self.scale          # (B, D, K)
        logits = torch.cat([fixed, move], -1)
        logits = logits.masked_fill(~obs["action_mask"], torch.finfo(logits.dtype).min)
        return logits, self.value_head(g).squeeze(-1)

    def dist(self, obs):
        logits, value = self(obs)
        return Categorical(logits=logits), value

    def act(self, obs, per_division=False, greedy=False):
        """Sample one action per division slot (most likely one if greedy).
        Returns action (B, D), log_prob, value (B,). log_prob is the joint (B,), or per slot (B, D)
        with empty slots zeroed if per_division."""
        d, value = self.dist(obs)
        a = d.probs.argmax(-1) if greedy else d.sample()
        return a, self._per(d.log_prob(a), obs, per_division), value

    def evaluate(self, obs, action, per_division=False):
        """For PPO: log_prob, entropy and value (B,) of given actions (B, D).
        log_prob and entropy are joint sums (B,), or per slot (B, D) with empty slots zeroed."""
        d, value = self.dist(obs)
        return self._per(d.log_prob(action), obs, per_division), self._per(d.entropy(), obs, per_division), value

    @staticmethod
    def valid(obs):
        """(B, D) bool: slots holding a division."""
        return obs["division"][..., 0] > 0.5

    @classmethod
    def _per(cls, x, obs, per_division):
        # empty slots only allow NOOP and contribute 0 anyway
        x = x * cls.valid(obs)
        return x if per_division else x.sum(-1)


def batch(o, device="cpu"):
    """numpy observation (unbatched from GraphEnv or batched from VecGraphEnv) -> batched tensors."""
    t = {k: torch.as_tensor(np.asarray(v), device=device) for k, v in o.items()}
    if t["node"].dim() == 2:
        t = {k: v[None] for k, v in t.items()}
    return t


if __name__ == "__main__":
    for name, d in (("graph", graph), ("obs", obs)):
        for k, v in d.items():
            print(f"{name}[{k!r}]".ljust(28), tuple(v.shape), v.dtype)
    print("action".ljust(28), tuple(action.shape), action.dtype, "->", action.tolist())
    assert obs["action_mask"].gather(1, action[:, None]).all(), "reference action must be valid"

    torch.manual_seed(0)
    net = Policy(graph, _env.n_actions)
    print(f"\nPolicy: {sum(p.numel() for p in net.parameters()):,} parameters")

    # one observation
    ob = {k: v[None] for k, v in obs.items()}
    logits, value = net(ob)
    a, logp, v = net.act(ob)
    print("logits", tuple(logits.shape), "value", tuple(value.shape), "sampled", tuple(a.shape))
    assert ob["action_mask"].gather(2, a[..., None]).all(), "sampled action must be valid"

    # sanity check: imitate the reference action for a few steps
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for i in range(30):
        logp, ent, _ = net.evaluate(ob, action[None])
        loss = -logp.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 10 == 0 or i == 29:
            print(f"  imitation step {i:2d}: -log p(reference) = {loss.item():.3f}")

    # a batch from the vectorised env
    from src.npenv import VecGraphEnv
    venv = VecGraphEnv(4)
    vob = batch(venv.reset(seed=0)["west"])
    with torch.no_grad():
        a, logp, v = net.act(vob)
    print("batch of 4: action", tuple(a.shape), "log_prob", tuple(logp.shape), "value", tuple(v.shape))
    venv.step({"west": a.numpy(), "east": np.zeros_like(a.numpy())})
