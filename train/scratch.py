from src.npenv import GraphEnv
from src.nppolicies import greedy_attack, hold_the_line

env = GraphEnv()
g = env.graph                            # static graph: the same every step and every game
obs, infos = env.reset(seed=0)

while env.agents:                        # empty once the game ends
    actions = {
        "west": greedy_attack(obs["west"], g),
        "east": greedy_attack(obs["east"], g),
    }
    obs, rewards, terminated, truncated, infos = env.step(actions)

    print(obs["east"].keys())

print(env.world.hour // 24, "days, capitulated:", env.world.capitulated)
env.render("end.png")                    # picture of the final state