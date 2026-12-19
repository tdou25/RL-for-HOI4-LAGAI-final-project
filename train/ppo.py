"""PPO for the HOI4 micro simulator.

Adapted from CleanRL-style PPO with invalid-action masking (ppo_gridnet.py from
Farama-Foundation/MicroRTS-Py, MIT licence; a copy is in train/ppo_reference.py).
The model is train/gradient.py's Policy (GNN over provinces + transformer over
divisions). One side learns; the other is a scripted opponent.

    venv/bin/python train/ppo.py                          # defaults
    venv/bin/python train/ppo.py --num-envs 16 --opponent hold --total-steps 2000000
    venv/bin/python train/ppo.py --help

    # continue a stopped run (same folder, same settings; extra flags override)
    venv/bin/python train/ppo.py --resume runs/<name>
    venv/bin/python train/ppo.py --resume runs/<name> --total-steps 2000000
    # start a new run from a trained model's weights (e.g. against a new opponent)
    venv/bin/python train/ppo.py --init-from runs/<name> --opponent hold

A "step" is one decision for every game in the batch; with --hours-per-step 6
a default 548-day game is 2192 steps. --total-steps counts steps summed over games.

Logs go to runs/<name>/ (TensorBoard if installed, plus progress.csv). The
checkpoint runs/<name>/agent.pt (model, optimiser, step count, settings) is saved
every --save-every updates, at the end, and on Ctrl+C. Games in progress are not
saved: a resumed run starts new games.

The PPO ratio is per division by default (--ratio division): each division's
action is clipped on its own, all sharing the step's advantage. With ~100
divisions one joint ratio (--ratio joint, the first version) clips most samples.

Every --eval-every updates (and after the first) the model plays --eval-games
full games from fixed seeds, taking its most likely action, against the
training opponent. Those games are the same each time, so eval/return and
eval/territory change only when the model does; plot them with
    venv/bin/python train/plot_returns.py --metric eval/territory
"""

import argparse
import csv
import os
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.npenv import AGENTS, GraphEnvConfig, RewardConfig, VecGraphEnv
from src.npsim import SimConfig
from src.nppolicies import greedy_attack, greedy_attack_naive, hold_the_line, random_policy
from train.gradient import Policy, batch


ARCH = ("d_model", "gnn_layers", "tf_layers")       # must match the checkpoint's


def build_parser(suppress=False):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    B = argparse.BooleanOptionalAction
    # experiment
    p.add_argument("--resume", help="run folder or agent.pt to continue (same folder and settings)")
    p.add_argument("--init-from", help="run folder or agent.pt whose model weights start a new run")
    p.add_argument("--exp-name", default="ppo")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="auto", help="auto (cuda, then mps, then cpu), cpu, mps or cuda")
    p.add_argument("--total-steps", type=int, default=500_000)
    p.add_argument("--save-every", type=int, default=10, help="updates between checkpoints")
    p.add_argument("--eval-every", type=int, default=50,
                   help="updates between evaluations (0 = never): fixed-seed games with the most likely actions")
    p.add_argument("--eval-games", type=int, default=4)
    p.add_argument("--eval-seed", type=int, default=777_000, help="the same games are replayed at every evaluation")
    # environment
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--learner", choices=AGENTS, default="west")
    p.add_argument("--opponent", choices=["greedy", "greedy-naive", "hold", "random"], default="greedy")
    p.add_argument("--hours-per-step", type=int, default=6)
    p.add_argument("--max-days", type=int, default=548, help="game length in days (548 = 1.5 years)")
    p.add_argument("--reinforcements", action=B, default=True, help="new divisions every 45 days (--no-reinforcements to turn off)")
    p.add_argument("--fog-of-war", action=B, default=True)
    p.add_argument("--reward-scale", type=float, default=0.01,
                   help="rewards are multiplied by this (capitulation is 300 unscaled)")
    # PPO
    p.add_argument("--num-steps", type=int, default=128, help="rollout length per game")
    p.add_argument("--minibatch-size", type=int, default=64)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=2.5e-4)
    p.add_argument("--anneal-lr", action=B, default=True)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--norm-adv", action=B, default=True)
    p.add_argument("--clip-coef", type=float, default=0.1)
    p.add_argument("--ratio", choices=["division", "joint"], default="division",
                   help="division: PPO ratio and clipping per division, averaged over a sample's divisions; "
                        "joint: one ratio for all of a sample's divisions together (the first version)")
    p.add_argument("--clip-vloss", action=B, default=False)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None, help="stop an update's epochs early above this KL")
    # model
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--gnn-layers", type=int, default=4)
    p.add_argument("--tf-layers", type=int, default=2)
    if suppress:                             # parse only what was typed
        for a in p._actions:
            a.default = argparse.SUPPRESS
    return p


def ckpt_path(path):
    path = os.path.join(path, "agent.pt") if os.path.isdir(path) else path
    if not os.path.isfile(path):
        raise SystemExit(f"no checkpoint at {path}")
    return path


def parse_args(argv=None):
    """Returns (args, checkpoint or None, run folder or None)."""
    args = build_parser().parse_args(argv)
    given = vars(build_parser(suppress=True).parse_args(argv))   # only flags typed on the command line
    if args.resume and args.init_from:
        raise SystemExit("use --resume or --init-from, not both")
    ckpt, run_dir = None, None
    src = args.resume or args.init_from
    if src:
        path = ckpt_path(src)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        saved = ckpt["args"]
        for k in ARCH:
            if k in given and given[k] != saved[k]:
                raise SystemExit(f"--{k.replace('_', '-')} {given[k]} doesn't match the checkpoint ({saved[k]})")
        if args.resume:
            if "ratio" not in saved and "ratio" not in given:
                given["ratio"] = "joint"         # saved before --ratio existed: keep the loss it was trained with
            merged = {**vars(args), **{k: v for k, v in saved.items() if k in vars(args)}, **given}
            args = argparse.Namespace(**merged)
            run_dir = os.path.dirname(os.path.abspath(path))
        else:
            for k in ARCH:
                setattr(args, k, saved[k])
    args.batch_size = args.num_envs * args.num_steps
    args.num_updates = max(1, -(-args.total_steps // args.batch_size))   # rounded up
    return args, ckpt, run_dir


class Opponent:
    """Scripted policy for the other side, applied game by game."""

    def __init__(self, kind, graph, seed):
        self.kind, self.graph = kind, graph
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):                     # obs: batched numpy dict -> (B, D) int64
        out = []
        for b in range(obs["node"].shape[0]):
            o = {k: v[b] for k, v in obs.items()}
            if self.kind == "greedy":
                out.append(greedy_attack(o, self.graph))
            elif self.kind == "greedy-naive":            # the first version, for comparison
                out.append(greedy_attack_naive(o, self.graph))
            elif self.kind == "hold":
                out.append(hold_the_line(o))
            else:
                out.append(random_policy(o, self.rng, 0.1))
        return np.stack(out)


GAME_COLS = ["games/return", "games/win_rate", "games/loss_rate", "games/territory", "games/finished"]
EVAL_COLS = ["eval/return", "eval/win_rate", "eval/loss_rate", "eval/territory"]


class Logger:
    def __init__(self, path, args):
        os.makedirs(path, exist_ok=True)
        self.path = path
        self.csv = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(path)
            self.tb.add_text("hyperparameters", "|param|value|\n|-|-|\n" +
                             "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        except ImportError:
            self.tb = None

    def log(self, step, row):
        if self.tb:
            for k, v in row.items():
                self.tb.add_scalar(k, v, step)
        if self.csv is None:
            path = os.path.join(self.path, "progress.csv")
            if os.path.exists(path) and os.path.getsize(path) > 0:      # resumed run: append
                with open(path) as f:
                    old = list(csv.DictReader(f))
                    f.seek(0)
                    cols = next(csv.reader(f))
                missing = [c for c in GAME_COLS + EVAL_COLS if c not in cols]
                if missing:                      # written by an older ppo.py: rewrite with the new columns
                    cols += missing
                    with open(path, "w", newline="") as f:
                        w = csv.DictWriter(f, cols, restval="")
                        w.writeheader()
                        w.writerows(old)
                f = open(path, "a", newline="")
                self.csv = (f, csv.DictWriter(f, cols, restval="", extrasaction="ignore"))
            else:
                f = open(path, "w", newline="")
                cols = ["step"] + list(row) + [c for c in GAME_COLS + EVAL_COLS if c not in row]
                self.csv = (f, csv.DictWriter(f, cols, restval=""))
                self.csv[1].writeheader()
        self.csv[1].writerow({"step": step, **row})
        self.csv[0].flush()

    def close(self):
        if self.tb:
            self.tb.close()
        if self.csv:
            self.csv[0].close()


def main(argv=None):
    args, ckpt, run_dir = parse_args(argv)
    resuming = run_dir is not None
    if not resuming:
        name = f"{args.exp_name}__{args.learner}_vs_{args.opponent}__{args.seed}__{int(time.time())}"
        run_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", name)
    logger = Logger(run_dir, args)
    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)
    update, global_step = 0, 0
    if resuming:
        global_step = ckpt["step"]
        update = ckpt.get("update", global_step // args.batch_size)   # older checkpoints lack it
    torch.manual_seed(args.seed + update)                 # a resumed run doesn't replay the same randomness
    np.random.seed(args.seed + update)

    cfg = GraphEnvConfig(
        hours_per_step=args.hours_per_step,
        sim=SimConfig(max_hours=24 * args.max_days, fog_of_war=args.fog_of_war,
                      reinforcements=args.reinforcements),
        rewards=RewardConfig(),
    )
    envs = VecGraphEnv(args.num_envs, cfg)
    me, them = args.learner, AGENTS[1 - AGENTS.index(args.learner)]
    opponent = Opponent(args.opponent, envs.graph, args.seed + update)

    graph = {k: torch.from_numpy(np.array(v)) for k, v in envs.graph.items()}
    agent = Policy(graph, envs.n_actions, d=args.d_model, gnn_layers=args.gnn_layers,
                   tf_layers=args.tf_layers).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    if ckpt is not None:
        agent.load_state_dict(ckpt["model"])
        if resuming and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        elif resuming:
            print("note: this checkpoint has no optimiser state (saved by an older ppo.py); starting Adam fresh")
    print(f"run: {run_dir}")
    if resuming:
        print(f"resuming at step {global_step} (update {update})")
    elif args.init_from:
        print(f"model weights from {ckpt_path(args.init_from)}")
    print(f"model: {sum(p.numel() for p in agent.parameters()):,} parameters, device {device}")
    print(f"{args.num_updates} updates of {args.num_envs} games x {args.num_steps} steps "
          f"({args.total_steps} steps in all)")

    print(f"PPO ratio: {args.ratio}")
    eval_envs = VecGraphEnv(args.eval_games, cfg) if args.eval_every > 0 else None

    def run_eval():
        """Play args.eval_games fixed-seed games to the end, most likely action each step."""
        G = args.eval_games
        opp = Opponent(args.opponent, eval_envs.graph, args.eval_seed)
        raw = eval_envs.reset(seed=args.eval_seed)
        ret, out = np.zeros(G), [None] * G
        agent.eval()
        while any(o is None for o in out):
            with torch.no_grad():
                a, _, _ = agent.act(batch(raw[me], device), greedy=True)
            raw, rew, term, trunc, infos = eval_envs.step({me: a.cpu().numpy(), them: opp(raw[them])})
            for b in range(G):
                if out[b] is not None:
                    continue
                ret[b] += rew[me][b]
                if term[b] or trunc[b]:
                    cap = [e for e in infos[b]["events"] if e[0] == "capitulation"]
                    result = ("win" if cap[0][1] == AGENTS.index(me) else "loss") if cap else "draw"
                    out[b] = (ret[b], result, float(infos[b]["final_observation"][me]["global"][5]))
        res = [o[1] for o in out]
        return {"eval/return": float(np.mean([o[0] for o in out])), "eval/win_rate": res.count("win") / G,
                "eval/loss_rate": res.count("loss") / G, "eval/territory": float(np.mean([o[2] for o in out]))}

    # rollout storage; obs keys are allocated on the first step
    T, N = args.num_steps, args.num_envs
    obs_buf: dict[str, torch.Tensor] = {}
    actions = torch.zeros((T, N, cfg.max_divisions), dtype=torch.long, device=device)
    per_div = args.ratio == "division"
    logprobs = torch.zeros((T, N, cfg.max_divisions) if per_div else (T, N), device=device)
    rewards = torch.zeros((T, N), device=device)
    dones = torch.zeros((T, N), device=device)
    values = torch.zeros((T, N), device=device)

    raw = envs.reset(seed=args.seed * 100_000 + global_step)
    next_obs = batch(raw[me], device)
    next_done = torch.zeros(N, device=device)
    ep_return = np.zeros(N)
    # (return, result, my territory share) of finished games
    recent = deque(ckpt.get("recent", []) if resuming else [], maxlen=100)
    start, start_step = time.time(), global_step

    def save():
        torch.save({"model": agent.state_dict(), "optimizer": optimizer.state_dict(), "args": vars(args),
                    "step": global_step, "update": update, "recent": list(recent)},
                   os.path.join(run_dir, "agent.pt"))

    done = [global_step, update]               # step and update count at the end of the last finished update
    try:
        while global_step < args.total_steps:
            update += 1
            if args.anneal_lr:
                optimizer.param_groups[0]["lr"] = args.learning_rate * max(0.0, 1.0 - global_step / args.total_steps)

            # ---------------------------------------------------------- rollout
            agent.eval()
            for step in range(T):
                global_step += N
                for k, v in next_obs.items():
                    if k not in obs_buf:
                        obs_buf[k] = torch.zeros((T,) + tuple(v.shape), dtype=v.dtype, device=device)
                    obs_buf[k][step] = v
                dones[step] = next_done
                with torch.no_grad():
                    action, logp, value = agent.act(next_obs, per_division=per_div)
                actions[step], logprobs[step], values[step] = action, logp, value

                raw, rew, term, trunc, infos = envs.step({me: action.cpu().numpy(), them: opponent(raw[them])})
                r = rew[me] * args.reward_scale
                ep_return += rew[me]

                # a truncated game didn't end: bootstrap from the value of its last observation
                if trunc.any():
                    idx = np.flatnonzero(trunc)
                    final = {k: np.stack([infos[b]["final_observation"][me][k] for b in idx]) for k in raw[me]}
                    with torch.no_grad():
                        _, v_final = agent(batch(final, device))
                    r = r.copy()
                    r[idx] += args.gamma * v_final.cpu().numpy()

                for b in np.flatnonzero(term | trunc):
                    cap = [e for e in infos[b]["events"] if e[0] == "capitulation"]
                    result = ("win" if cap[0][1] == AGENTS.index(me) else "loss") if cap else "draw"
                    share = float(infos[b]["final_observation"][me]["global"][5])
                    recent.append((ep_return[b], result, share))
                    ep_return[b] = 0.0

                rewards[step] = torch.as_tensor(r, device=device)
                next_obs = batch(raw[me], device)
                next_done = torch.as_tensor(term | trunc, dtype=torch.float32, device=device)

            # ---------------------------------------------------------- GAE
            with torch.no_grad():
                _, next_value = agent(next_obs)
                advantages = torch.zeros_like(rewards)
                lastgaelam = 0
                for t in reversed(range(T)):
                    if t == T - 1:
                        nonterminal, nextvalues = 1.0 - next_done, next_value
                    else:
                        nonterminal, nextvalues = 1.0 - dones[t + 1], values[t + 1]
                    delta = rewards[t] + args.gamma * nextvalues * nonterminal - values[t]
                    advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nonterminal * lastgaelam
                returns = advantages + values

            b_obs = {k: v.reshape((-1,) + v.shape[2:]) for k, v in obs_buf.items()}
            b_actions = actions.reshape(-1, cfg.max_divisions)
            b_logprobs, b_adv = logprobs.reshape((args.batch_size,) + logprobs.shape[2:]), advantages.reshape(-1)
            b_returns, b_values = returns.reshape(-1), values.reshape(-1)

            # ---------------------------------------------------------- update
            agent.train()
            inds = np.arange(args.batch_size)
            clipfracs, approx_kl = [], torch.tensor(0.0)
            for epoch in range(args.update_epochs):
                np.random.shuffle(inds)
                for s in range(0, args.batch_size, args.minibatch_size):
                    mb = torch.as_tensor(inds[s:s + args.minibatch_size], device=device)
                    mb_obs = {k: v[mb] for k, v in b_obs.items()}
                    newlogp, entropy, newvalue = agent.evaluate(mb_obs, b_actions[mb], per_division=per_div)
                    logratio = newlogp - b_logprobs[mb]
                    ratio = logratio.exp()
                    adv = b_adv[mb]
                    if args.norm_adv and len(mb) > 1:
                        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    pg = torch.max(-adv[(...,) + (None,) * (ratio.dim() - 1)] * ratio,
                                   -adv[(...,) + (None,) * (ratio.dim() - 1)]
                                   * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef))
                    clipped = ((ratio - 1.0).abs() > args.clip_coef).float()
                    kl = (ratio - 1) - logratio
                    if per_div:
                        # each division is its own PPO sample sharing the step's advantage;
                        # a step's loss is the mean over its divisions so crowded steps don't dominate
                        valid = Policy.valid(mb_obs).float()
                        n = valid.sum(1).clamp(min=1)
                        pg_loss = ((pg * valid).sum(1) / n).mean()
                        entropy = entropy.sum(1) / n
                        with torch.no_grad():
                            tot = valid.sum().clamp(min=1)
                            approx_kl = (kl * valid).sum() / tot
                            clipfracs.append(((clipped * valid).sum() / tot).item())
                    else:
                        pg_loss = pg.mean()
                        with torch.no_grad():
                            approx_kl = kl.mean()
                            clipfracs.append(clipped.mean().item())

                    if args.clip_vloss:
                        v_clipped = b_values[mb] + torch.clamp(newvalue - b_values[mb], -args.clip_coef, args.clip_coef)
                        v_loss = 0.5 * torch.max((newvalue - b_returns[mb]) ** 2, (v_clipped - b_returns[mb]) ** 2).mean()
                    else:
                        v_loss = 0.5 * ((newvalue - b_returns[mb]) ** 2).mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()
                if args.target_kl is not None and approx_kl > args.target_kl:
                    break

            # ---------------------------------------------------------- logging
            y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
            var_y = np.var(y_true)
            row = {
                "charts/learning_rate": optimizer.param_groups[0]["lr"],
                "charts/sps": int((global_step - start_step) / (time.time() - start)),
                "losses/policy_loss": pg_loss.item(),
                "losses/value_loss": v_loss.item(),
                "losses/entropy": entropy_loss.item(),
                "losses/approx_kl": approx_kl.item(),
                "losses/clipfrac": float(np.mean(clipfracs)),
                "losses/explained_variance": float("nan") if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y),
            }
            if recent:
                res = [x[1] for x in recent]
                row.update({
                    "games/return": float(np.mean([x[0] for x in recent])),
                    "games/win_rate": res.count("win") / len(res),
                    "games/loss_rate": res.count("loss") / len(res),
                    "games/territory": float(np.mean([x[2] for x in recent])),
                    "games/finished": len(recent),
                })
            if eval_envs is not None and (update == 1 or update % args.eval_every == 0
                                          or global_step >= args.total_steps):
                t0 = time.time()
                row.update(run_eval())
                print(f"eval ({args.eval_games} fixed games, {time.time() - t0:.0f}s): "
                      f"return {row['eval/return']:.1f}  win {row['eval/win_rate']:.2f}  "
                      f"loss {row['eval/loss_rate']:.2f}  territory {row['eval/territory']:.3f}", flush=True)
            logger.log(global_step, row)
            msg = f"update {update}/{args.num_updates}  step {global_step}  sps {row['charts/sps']}"
            if recent:
                msg += (f"  return {row['games/return']:.1f}  win {row['games/win_rate']:.2f}"
                        f"  loss {row['games/loss_rate']:.2f}  territory {row['games/territory']:.3f}")
            msg += f"  kl {row['losses/approx_kl']:.4f}  clip {row['losses/clipfrac']:.2f}  ev {row['losses/explained_variance']:.2f}"
            print(msg, flush=True)

            done[:] = [global_step, update]
            if update % args.save_every == 0 or global_step >= args.total_steps:
                save()
    except KeyboardInterrupt:
        global_step, update = done             # the interrupted update doesn't count
        save()
        print(f"\nstopped: saved at step {global_step} to {os.path.join(run_dir, 'agent.pt')}")
        print(f"continue with: venv/bin/python train/ppo.py --resume {os.path.relpath(run_dir)}")
    logger.close()
    return agent


if __name__ == "__main__":
    main()
