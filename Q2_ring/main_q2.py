import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium.envs.registration import register

from sumo_env import Sumo4M20Env
from ppo_agent import PPOAgent, RolloutBuffer


def make_env(
    controller="RL",
    road_network="ring",
    speed_goal=10,
    fixed_speed=3.1,
    random_seed=0,
):
    
    env_id = "Sumo4M20Env-v0"
    try:
        register(
            id=env_id,
            entry_point="sumo_env:Sumo4M20Env",
        )
    except Exception:
        pass

    env = gym.make(
        env_id,
        controller=controller,
        road_network=road_network,
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        random_seed=random_seed,
    )
    return env



# ===================== helpers =====================

def _get_base_env(env):
    return env.unwrapped if hasattr(env, "unwrapped") else env


def reset_episode_logs(env):
    base_env = _get_base_env(env)
    n = int(getattr(base_env, "num_vehicles", 0)) or 0
    base_env.speed_all_steps = np.empty((0, n))
    base_env.distance_all_steps = np.empty((0, n))
    base_env.fuel_all_steps = np.empty((0, n))
    base_env.vehNum_all_steps = np.empty((0, 1))


def clip_action(env, action_scalar: float) -> float:
    try:
        low = float(np.asarray(env.action_space.low).reshape(-1)[0])
        high = float(np.asarray(env.action_space.high).reshape(-1)[0])
    except Exception:
        base_env = _get_base_env(env)
        low = float(getattr(base_env, "min_action", -np.inf))
        high = float(getattr(base_env, "max_action", np.inf))
    return float(np.clip(action_scalar, low, high))


def flow_from_mean_speed(env, mean_speed: float) -> float:
    base_env = _get_base_env(env)
    n = float(getattr(base_env, "num_vehicles", 0.0))
    L = float(getattr(base_env, "total_length", 0.0))
    if L <= 0.0:
        return 0.0
    rho = n / L
    return float(rho * float(mean_speed) * 3600.0)

def compute_env_stats(env):
    base_env = _get_base_env(env)

    speeds = base_env.speed_all_steps  # (T, num_vehicles)
    num_steps = int(speeds.shape[0]) if hasattr(speeds, "shape") else 0

    if num_steps == 0:
        return dict(
            num_steps=0,
            mean_speed=0.0,
            speed_std=0.0,
            nVehEntered=0.0,
            flow=0.0,
            fuel_per_distance=0.0,
        )

    mean_speed = float(np.mean(speeds))
    speed_std = float(np.mean(np.std(speeds, axis=0)))

    # Closed ring: compute flow from density and mean speed (veh/h).
    flow = flow_from_mean_speed(env, mean_speed)

    # Ring is a closed system, so "vehicles entered" isn't meaningful here.
    nVehEntered = 0.0

    fuel = base_env.fuel_all_steps  # (T, N)
    dist = base_env.distance_all_steps  # (T, N)
    fuel_total = fuel.sum(axis=0)
    dist_total = dist[-1, :]
    dist_safe = np.maximum(dist_total, 1e-6)
    fuel_per_distance = float(np.mean(fuel_total / dist_safe))

    return dict(
        num_steps=num_steps,
        mean_speed=mean_speed,
        speed_std=speed_std,
        nVehEntered=nVehEntered,
        flow=flow,
        fuel_per_distance=fuel_per_distance,
    )



# train

def train_ppo(
    num_episodes=500,
    max_episode_steps=500,
    road_network="ring",
    speed_goal=3.1,
    fixed_speed=3.1,
    seed=0,
    
    lr=3e-4,
    gamma=0.99,
    eps_clip=0.2,
    K_epochs=10,
    vf_coef=0.5,
    ent_coef=0.0,
    action_std_init=0.2,  
    max_grad_norm=0.5,
    plot_training=True,
    save_training_log_csv=True,
    training_log_csv_path="training_ring_log.csv",
):
    
    np.random.seed(seed)

    env = make_env(
        controller="RL",
        road_network=road_network,
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        random_seed=seed,
    )

    obs, info = env.reset()
    obs = np.array(obs, dtype=np.float32)

    reset_episode_logs(env)
    state_dim = obs.shape[0]
    action_dim = 1  

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=lr,
        gamma=gamma,
        K_epochs=K_epochs,
        eps_clip=eps_clip,
        vf_coef=vf_coef,
        ent_coef=ent_coef,
        max_grad_norm=max_grad_norm,
        action_std_init=action_std_init,
    )
    memory = RolloutBuffer()

    episode_rewards = []
    episode_mean_speeds = []
    episode_flows = []

    if save_training_log_csv and os.path.isfile(training_log_csv_path):
        os.remove(training_log_csv_path)

    for ep in range(1, num_episodes + 1):
        obs, info = env.reset()
        obs = np.array(obs, dtype=np.float32)

        reset_episode_logs(env)

        ep_reward = 0.0
        step_speeds = []

        for t in range(max_episode_steps):
            
            action = agent.select_action(obs, memory, deterministic=False)
            action_scalar = clip_action(env, float(action[0]))  

            next_obs, reward, terminated, truncated, info = env.step(action_scalar)
            next_obs = np.array(next_obs, dtype=np.float32)

            done = terminated or truncated  

            memory.rewards.append(reward)
            memory.is_terminals.append(done)

            ep_reward += reward
            
            step_speeds.append(float(np.mean(next_obs)))

            obs = next_obs

            if done:
                break

        # PPO update
        agent.update(memory)

        mean_speed_ep = float(np.mean(step_speeds)) if step_speeds else 0.0
        flow_ep = flow_from_mean_speed(env, mean_speed_ep)

        episode_rewards.append(ep_reward)
        episode_mean_speeds.append(mean_speed_ep)
        episode_flows.append(flow_ep)

        if save_training_log_csv:
            file_exists = os.path.isfile(training_log_csv_path)
            with open(training_log_csv_path, "a", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["episode", "reward", "mean_speed", "flow"],
                )
                if not file_exists:
                    writer.writeheader()
                writer.writerow(
                    {
                        "episode": ep,
                        "reward": float(ep_reward),
                        "mean_speed": float(mean_speed_ep),
                        "flow": float(flow_ep),
                    }
                )

        if ep % 10 == 0 or ep == 1:
            print(
                f"Ep {ep:4d}/{num_episodes} | "
                f"Reward: {ep_reward:8.2f} | "
                f"Mean speed: {mean_speed_ep:6.3f} m/s"
            )

    train_stats = compute_env_stats(env)

    if plot_training:
        fig, axes = plt.subplots(1, 3, figsize=(18, 4))
        axes[0].plot(episode_rewards)
        axes[0].set_title("PPO Training: Episode Reward")
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("Total Reward")

        axes[1].plot(episode_mean_speeds)
        axes[1].set_title("PPO Training: Mean Speed")
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("Mean Speed (m/s)")

        axes[2].plot(episode_flows)
        axes[2].set_title("PPO Training: Traffic Flow")
        axes[2].set_xlabel("Episode")
        axes[2].set_ylabel("Flow (veh/h)")

        plt.tight_layout()
        plt.savefig("ppo_training_curves.png", dpi=200)
        plt.close(fig)
        print("Training curves saved as ppo_training_curves.png")

        fig2, axes2 = plt.subplots(1, 2, figsize=(14, 4))
        axes2[0].plot(episode_mean_speeds)
        axes2[0].set_title("Mean Speed vs Episode")
        axes2[0].set_xlabel("Episode")
        axes2[0].set_ylabel("Mean Speed (m/s)")
        axes2[1].plot(episode_flows)
        axes2[1].set_title("Traffic Flow vs Episode")
        axes2[1].set_xlabel("Episode")
        axes2[1].set_ylabel("Flow (veh/h)")
        plt.tight_layout()
        plt.savefig("ppo_training_speed_flow.png", dpi=200)
        plt.close(fig2)
        print("Speed/flow curves saved as ppo_training_speed_flow.png")

    env.close()

    return (
        np.array(episode_rewards),
        np.array(episode_mean_speeds),
        train_stats,
        agent,
    )


# baseline

def run_baseline_controller(
    controller: str,
    num_episodes=5,
    max_episode_steps=500,
    road_network="ring",
    speed_goal=3.1,
    fixed_speed=3.1,
    seed=42,
):
    
    stats_list = []

    for ep in range(num_episodes):
        env = make_env(
            controller=controller,
            road_network=road_network,
            speed_goal=speed_goal,
            fixed_speed=fixed_speed,
            random_seed=seed + ep,
        )

        obs, info = env.reset()
        obs = np.array(obs, dtype=np.float32)

        reset_episode_logs(env)

        for t in range(max_episode_steps):
            next_obs, reward, terminated, truncated, info = env.step(None)
            next_obs = np.array(next_obs, dtype=np.float32)
            obs = next_obs

            if terminated or truncated:
                break

        stats = compute_env_stats(env)
        stats_list.append(stats)
        env.close()

    keys = stats_list[0].keys()
    mean_stats = {k: float(np.mean([s[k] for s in stats_list])) for k in keys}
    mean_stats["num_eval_episodes"] = num_episodes
    return mean_stats


# eval

def evaluate_policy(
    agent: PPOAgent,
    num_episodes=5,
    max_episode_steps=500,
    road_network="ring",
    speed_goal=3.1,
    fixed_speed=3.1,
    seed=100,
):
    
    all_stats = []

    for ep in range(num_episodes):
        env = make_env(
            controller="RL",
            road_network=road_network,
            speed_goal=speed_goal,
            fixed_speed=fixed_speed,
            random_seed=seed + ep,
        )

        obs, info = env.reset()
        obs = np.array(obs, dtype=np.float32)

        reset_episode_logs(env)

        for t in range(max_episode_steps):
            action = agent.select_action(obs, memory=None, deterministic=True)
            action_scalar = clip_action(env, float(action[0]))

            next_obs, reward, terminated, truncated, info = env.step(action_scalar)
            next_obs = np.array(next_obs, dtype=np.float32)
            obs = next_obs

            if terminated or truncated:
                break

        stats = compute_env_stats(env)
        all_stats.append(stats)
        env.close()

    keys = all_stats[0].keys()
    mean_stats = {k: float(np.mean([s[k] for s in all_stats])) for k in keys}
    mean_stats["num_eval_episodes"] = num_episodes
    return mean_stats


def save_results_csv(
    filename,
    train_stats,
    eval_stats,
    ppo_hparams,
):
    
    file_exists = os.path.isfile(filename)
    fieldnames = [
        "controller",
        "lr",
        "gamma",
        "eps_clip",
        "K_epochs",
        "vf_coef",
        "ent_coef",
        "num_train_steps",
        "train_mean_speed",
        "train_speed_std",
        "train_flow",
        "train_fuel_per_distance",
        "eval_num_steps",
        "eval_mean_speed",
        "eval_speed_std",
        "eval_flow",
        "eval_fuel_per_distance",
        "num_eval_episodes",
    ]

    with open(filename, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        row = {
            "controller": "PPO",
            "lr": ppo_hparams["lr"],
            "gamma": ppo_hparams["gamma"],
            "eps_clip": ppo_hparams["eps_clip"],
            "K_epochs": ppo_hparams["K_epochs"],
            "vf_coef": ppo_hparams["vf_coef"],
            "ent_coef": ppo_hparams["ent_coef"],
            "num_train_steps": train_stats["num_steps"],
            "train_mean_speed": train_stats["mean_speed"],
            "train_speed_std": train_stats["speed_std"],
            "train_flow": train_stats["flow"],
            "train_fuel_per_distance": train_stats["fuel_per_distance"],
            "eval_num_steps": eval_stats["num_steps"],
            "eval_mean_speed": eval_stats["mean_speed"],
            "eval_speed_std": eval_stats["speed_std"],
            "eval_flow": eval_stats["flow"],
            "eval_fuel_per_distance": eval_stats["fuel_per_distance"],
            "num_eval_episodes": eval_stats["num_eval_episodes"],
        }
        writer.writerow(row)


# main

if __name__ == "__main__":
    road_network = "ring"
    speed_goal = 10
    fixed_speed = 3.1
    seed = 0

    num_episodes = 500
    max_episode_steps = 500

    # ======  baseline ======
    print("=== Baseline: no_control (human drivers only) ===")
    baseline_nc = run_baseline_controller(
        controller="no_control",
        num_episodes=5,
        max_episode_steps=max_episode_steps,
        road_network=road_network,
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        seed=seed + 1000,
    )
    for k, v in baseline_nc.items():
        if k == "num_eval_episodes":
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {v:.4f}")

    print("\n=== Baseline: fixed speed (auto_car at fixed_speed) ===")
    baseline_fixed = run_baseline_controller(
        controller="fixed",
        num_episodes=5,
        max_episode_steps=max_episode_steps,
        road_network=road_network,
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        seed=seed + 2000,
    )
    for k, v in baseline_fixed.items():
        if k == "num_eval_episodes":
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {v:.4f}")

    rng = np.random.RandomState(seed)

    lr = 10 ** rng.uniform(-4.5, -3)
    gamma = rng.uniform(0.95, 0.995)
    eps_clip = rng.uniform(0.1, 0.3)
    K_epochs = rng.randint(5, 15)
    vf_coef = 0.5
    
    ent_coef = rng.uniform(0.0, 0.005)
    action_std_init = 0.2
    max_grad_norm = 0.5

    print("\nRandomly sampled PPO hyperparameters:")
    print(f"  lr        = {lr:.3e}")
    print(f"  gamma     = {gamma:.4f}")
    print(f"  eps_clip  = {eps_clip:.3f}")
    print(f"  K_epochs  = {K_epochs}")
    print(f"  ent_coef  = {ent_coef:.4f}")
    print(f"  action_std_init = {action_std_init:.3f}")

    ppo_hparams = dict(
        lr=lr,
        gamma=gamma,
        eps_clip=eps_clip,
        K_epochs=K_epochs,
        vf_coef=vf_coef,
        ent_coef=ent_coef,
    )

    # train
    rewards, speeds, train_stats, agent = train_ppo(
        num_episodes=num_episodes,
        max_episode_steps=max_episode_steps,
        road_network=road_network,
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        seed=seed,
        lr=lr,
        gamma=gamma,
        eps_clip=eps_clip,
        K_epochs=K_epochs,
        vf_coef=vf_coef,
        ent_coef=ent_coef,
        action_std_init=action_std_init,
        max_grad_norm=max_grad_norm,
        plot_training=True,
    )

    print("\nTrain stats:")
    for k, v in train_stats.items():
        print(f"  {k}: {v:.4f}")

    # eval
    eval_stats = evaluate_policy(
        agent,
        num_episodes=5,
        max_episode_steps=max_episode_steps,
        road_network=road_network,
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        seed=seed + 100,
    )

    print("\nEval stats (averaged over episodes, deterministic policy):")
    for k, v in eval_stats.items():
        if k == "num_eval_episodes":
            print(f"  {k}: {v}")
        else:
            print(f"  {k}: {v:.4f}")

    save_results_csv(
        filename="results_ppo.csv",
        train_stats=train_stats,
        eval_stats=eval_stats,
        ppo_hparams=ppo_hparams,
    )
    print("Results appended to results_ppo.csv")
