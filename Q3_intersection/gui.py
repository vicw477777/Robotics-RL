import os
import numpy as np
import torch

import gymnasium as gym
from gymnasium.envs.registration import register

from sumo_env import Sumo4M20Env
from ppo_agent import PPOAgent


def make_env_with_gui(
    controller="RL",
    road_network="intersection",
    speed_goal=3.1,
    fixed_speed=3.1,
    random_seed=0,
    max_episode_steps=300,
):
    
    register(
        id="Sumo4M20Env-GUI-v0",
        entry_point="sumo_env:Sumo4M20Env",
        max_episode_steps=max_episode_steps,
    )

    env = gym.make(
        "Sumo4M20Env-GUI-v0",
        controller=controller,
        road_network=road_network,
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        random_seed=random_seed,
    )

    
    sumo_env = env.unwrapped

    sumo_env.GUI = True
    sumo_env.close()
    obs, info = env.reset()   

    return env, sumo_env, obs, info


def load_agent_from_pth(pth_path, env):
    
    if not os.path.exists(pth_path):
        raise FileNotFoundError(f"can't find: {pth_path}")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=1e-4,
        gamma=0.95,
        K_epochs=5,
        eps_clip=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        max_grad_norm=0.5,
        action_std_init=0.3,
    )

    state_dict = torch.load(pth_path, map_location=torch.device("cpu"))
    agent.policy.load_state_dict(state_dict)

    return agent


if __name__ == "__main__":
    controller = "RL"               
    road_network = "intersection"   
    fixed_speed = 3.1
    speed_goal = 3.1
    random_seed = 1                 
    max_episode_steps = 300

    model_path = "ppo_best.pth"

    num_episodes_to_watch = 3

    env, sumo_env, obs, info = make_env_with_gui(
        controller=controller,
        road_network=road_network,
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        random_seed=random_seed,
        max_episode_steps=max_episode_steps,
    )

    agent = load_agent_from_pth(model_path, env)
    print(f"Loaded policy from {model_path}")

    action_dim = env.action_space.shape[0]

    for ep in range(num_episodes_to_watch):
        if ep > 0:
            obs, info = env.reset()
        done = False
        step_in_ep = 0
        ep_return = 0.0

        print(f"\n========== GUI Episode {ep + 1}/{num_episodes_to_watch} ==========")

        while not done and step_in_ep < max_episode_steps:
            action = agent.select_action(obs, memory=None)

            if isinstance(action, np.ndarray):
                clipped_action = np.clip(
                    action, env.action_space.low, env.action_space.high
                )
                if action_dim == 1:
                    env_action = float(clipped_action[0])
                else:
                    env_action = clipped_action.astype(float)
            else:
                env_action = float(
                    np.clip(
                        action,
                        env.action_space.low[0],
                        env.action_space.high[0],
                    )
                )

            obs, reward, terminated, truncated, info = env.step(env_action)
            done = terminated or truncated

            ep_return += reward
            step_in_ep += 1

            if step_in_ep % 50 == 0:
                mean_speed = info.get("mean_speed", None)
                N_t = info.get("N_t", None)
                print(
                    f"step {step_in_ep:3d} | reward={reward:7.3f} | "
                    f"mean_speed={mean_speed} | N_t={N_t}"
                )

        print(
            f"[GUI] Episode {ep + 1}/{num_episodes_to_watch} finished, "
            f"steps={step_in_ep}, return={ep_return:.3f}"
        )

    env.close()
    print("Done.")
