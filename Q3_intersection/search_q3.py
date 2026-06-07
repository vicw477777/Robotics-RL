import numpy as np
import random
import torch
import gymnasium as gym
from gymnasium.envs.registration import register
import pandas as pd
import matplotlib.pyplot as plt

from sumo_env import Sumo4M20Env
from ppo_agent import PPOAgent, RolloutBuffer


def train_once(
    hparams,
    num_episodes=400,
    max_episode_steps=500,
    road_network="intersection",
    speed_goal=3.1,
    fixed_speed=3.1,
    seed=0,
    trial_id=0,
    n_trials=1,
):
    # 注册 env
    register(
        id="Sumo4M20Env-v0",
        entry_point="sumo_env:Sumo4M20Env",
        max_episode_steps=max_episode_steps,
    )

    controller = "RL"

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make(
        "Sumo4M20Env-v0",
        controller=controller,
        road_network=road_network,
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        random_seed=seed,
    )
    sumo_env = env.unwrapped

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=hparams["lr"],
        gamma=hparams["gamma"],
        K_epochs=hparams["K_epochs"],
        eps_clip=hparams["eps_clip"],
        vf_coef=hparams["vf_coef"],
        ent_coef=hparams["ent_coef"],
        max_grad_norm=hparams["max_grad_norm"],
        action_std_init=hparams["action_std_init"],
    )

    returns = []
    mean_speeds = []
    flows = []

    print(
        f"[Trial {trial_id+1}/{n_trials}] Start training for {num_episodes} episodes",
        flush=True,
    )

    for ep in range(num_episodes):
        memory = RolloutBuffer()
        obs, info = env.reset()
        obs = np.array(obs, dtype=np.float32)

        done = False        
        step = 0
        ep_ret = 0.0
        speed_sum = 0.0
        vehNum_sum = 0.0

        while not done and step < max_episode_steps:
            action = agent.select_action(obs, memory)
            clipped_action = np.clip(
                action, env.action_space.low, env.action_space.high
            )
            env_action = float(clipped_action[0])

            obs, reward, terminated, truncated, info = env.step(env_action)
            obs = np.array(obs, dtype=np.float32)

            done = terminated or truncated
            ep_ret += reward
            step += 1

            mean_speed_step = float(info.get("mean_speed", 0.0))
            vehNum_interval = float(info.get("vehNum_interval", 0.0))
            speed_sum += mean_speed_step
            vehNum_sum += vehNum_interval

            memory.rewards.append(reward)
            memory.is_terminals.append(done)

        agent.update(memory)
        returns.append(ep_ret)

        if step > 0:
            ep_mean_speed = speed_sum / step
            ep_flow = (
                3600.0
                * vehNum_sum
                / (step * sumo_env.step_length)
            )
        else:
            ep_mean_speed = 0.0
            ep_flow = 0.0

        mean_speeds.append(ep_mean_speed)
        flows.append(ep_flow)

        if (ep + 1) % 1 == 0 or (ep + 1) == num_episodes:
            print(
                f"[Trial {trial_id+1}/{n_trials}] "
                f"Episode {ep+1}/{num_episodes} | "
                f"return={ep_ret:.2f} | "
                f"mean_speed={ep_mean_speed:.3f} m/s | "
                f"flow={ep_flow:.1f} veh/h",
                flush=True,
            )

    env.close()

    K = min(20, num_episodes)
    score_return = float(np.mean(returns[-K:]))
    score_speed = float(np.mean(mean_speeds[-K:]))
    score_flow = float(np.mean(flows[-K:]))

    metrics = {
        "score_return": score_return,
        "score_speed": score_speed,
        "score_flow": score_flow,
    }
    return metrics


def random_hparams():
    return {
        "lr": 10 ** np.random.uniform(-4, -3),
        "gamma": float(np.random.uniform(0.95, 0.995)),
        "K_epochs": int(np.random.randint(5, 15)),
        "eps_clip": float(np.random.uniform(0.1, 0.3)),
        "vf_coef": float(np.random.uniform(0.4, 0.8)),
        "ent_coef": float(np.random.uniform(0.0, 0.02)),
        "max_grad_norm": float(np.random.uniform(0.3, 1.0)),
        "action_std_init": float(np.random.uniform(0.1, 0.5)),
    }


if __name__ == "__main__":
    n_trials = 15
    num_episodes = 400

    records = []

    for trial in range(n_trials):
        hparams = random_hparams()
        print(f"\n=== Trial {trial+1}/{n_trials} ===")
        print(hparams)

        metrics = train_once(
            hparams,
            num_episodes=num_episodes,
            seed=trial,
            trial_id=trial,
            n_trials=n_trials,
        )
        print("Summary metrics:", metrics)

        row = {**hparams, **metrics}
        records.append(row)

    df = pd.DataFrame(records)
    df.to_csv("search_q3_results.csv", index=False)
    print("\nSaved search results to search_q3_results.csv")

    plt.figure(figsize=(7, 5))
    plt.scatter(np.log10(df["lr"]), df["gamma"], c=df["score_flow"])
    plt.colorbar(label="mean flow (last K episodes)")
    plt.xlabel("log10(lr)")
    plt.ylabel("gamma")
    plt.title("Q3 hyperparameter search: flow")
    plt.tight_layout()
    plt.savefig("search_q3_flow_scatter.png", dpi=300)
    plt.close()
