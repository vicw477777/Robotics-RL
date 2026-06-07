import os
import csv
import numpy as np
import random

import gymnasium as gym
from gymnasium.envs.registration import register

from sumo_env import Sumo4M20Env
from ppo_agent import PPOAgent, RolloutBuffer

import torch
import matplotlib.pyplot as plt


if __name__ == "__main__":
    controller = "RL"          # "RL" / "fixed" / "no_control"
    fixed_speed = 3.1          

    road_network = "intersection"  

    random_seed = 0
    np.random.seed(random_seed)
    random.seed(random_seed)
    torch.manual_seed(random_seed)

    max_episode_steps = 500          
    num_episode = 2000               
    train_num_step = num_episode * max_episode_steps

    predict_num_step = 500           
    speed_goal = 3.1                 

    register(
        id="Sumo4M20Env-v0",
        entry_point="sumo_env:Sumo4M20Env",
        max_episode_steps=max_episode_steps,
    )

    env = gym.make(
        "Sumo4M20Env-v0",
        controller=controller,
        road_network=road_network,
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        random_seed=random_seed,
    )
    sumo_env = env.unwrapped

    # random
    '''lr = 10 ** np.random.uniform(-4, -3)          # [1e-4, 1e-3]
    gamma = float(np.random.uniform(0.95, 0.995))
    K_epochs = int(np.random.randint(5, 15))      # [5, 14]
    eps_clip = float(np.random.uniform(0.1, 0.3))
    vf_coef = float(np.random.uniform(0.4, 0.8))
    ent_coef = float(np.random.uniform(0.0, 0.02))
    max_grad_norm = float(np.random.uniform(0.3, 1.0))
    action_std_init = float(np.random.uniform(0.1, 0.5))

    print("===== Randomly sampled PPO hyperparameters (for report) =====")
    print(f"lr           = {lr:.5e}")
    print(f"gamma        = {gamma:.3f}")
    print(f"K_epochs     = {K_epochs}")
    print(f"eps_clip     = {eps_clip:.3f}")
    print(f"vf_coef      = {vf_coef:.3f}")
    print(f"ent_coef     = {ent_coef:.4f}")
    print(f"max_grad_norm= {max_grad_norm:.3f}")
    print(f"action_std   = {action_std_init:.3f}")
    print("=============================================================")'''

    # best after search
    lr = 5.99e-4
    gamma = 0.9607
    K_epochs = 11
    eps_clip = 0.279
    vf_coef = 0.472
    ent_coef = 0.0152
    max_grad_norm = 0.826
    action_std_init = 0.343

    print("===== PPO hyperparameters chosen from Q3 search =====")
    print(f"lr           = {lr:.5e}")
    print(f"gamma        = {gamma:.4f}")
    print(f"K_epochs     = {K_epochs}")
    print(f"eps_clip     = {eps_clip:.3f}")
    print(f"vf_coef      = {vf_coef:.3f}")
    print(f"ent_coef     = {ent_coef:.4f}")
    print(f"max_grad_norm= {max_grad_norm:.3f}")
    print(f"action_std   = {action_std_init:.3f}")
    print("=====================================================")


    # init PPOAgent
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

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

    # training
    if controller == "RL":
        all_returns = []           
        ep_mean_speeds = []        
        ep_flows = []              

        log_window = 100           

        best_mean_100 = -np.inf    
        best_model_path = "ppo_best.pth"

        for episode in range(num_episode):
            memory = RolloutBuffer()
            obs, info = env.reset()
            done = False
            step_in_ep = 0
            ep_return = 0.0

            ep_speed_sum = 0.0
            ep_vehNum_sum = 0.0

            while not done and step_in_ep < max_episode_steps:
                action = agent.select_action(obs, memory)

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

                memory.rewards.append(reward)
                memory.is_terminals.append(done)

                mean_speed_step = float(info.get("mean_speed", 0.0))
                vehNum_interval = float(info.get("vehNum_interval", 0.0))

                ep_speed_sum += mean_speed_step
                ep_vehNum_sum += vehNum_interval

                ep_return += reward
                step_in_ep += 1

            agent.update(memory)
            all_returns.append(ep_return)

            if step_in_ep > 0:
                ep_mean_speed = ep_speed_sum / step_in_ep
                ep_flow = (
                    3600.0 * ep_vehNum_sum / (step_in_ep * sumo_env.step_length)
                )
            else:
                ep_mean_speed = 0.0
                ep_flow = 0.0

            ep_mean_speeds.append(ep_mean_speed)
            ep_flows.append(ep_flow)

            if len(all_returns) >= log_window:
                recent_mean = float(np.mean(all_returns[-log_window:]))
            else:
                recent_mean = float(np.mean(all_returns))

            print(
                f"Episode {episode + 1}/{num_episode} | "
                f"steps: {step_in_ep} | "
                f"return: {ep_return:.3f} | "
                f"mean({log_window}) = {recent_mean:.3f} | "
                f"ep_mean_speed = {ep_mean_speed:.3f} m/s | "
                f"ep_flow = {ep_flow:.1f} veh/h"
            )
            # update best model
            if recent_mean > best_mean_100:
                best_mean_100 = recent_mean
                torch.save(agent.policy.state_dict(), best_model_path)
                print(
                    f"New best model at episode {episode + 1}, "
                    f"mean({log_window}) = {best_mean_100:.3f}. "
                    f"Saved to {best_model_path}"
                )

            if (episode + 1) % 100 == 0:
                ep_id = episode + 1
                ckpt_path = f"ppo_ep_{ep_id:04d}.pth"
                torch.save(agent.policy.state_dict(), ckpt_path)
                print(f"Checkpoint saved at {ckpt_path}")

        torch.save(agent.policy.state_dict(), "ppo_final.pth")
        print("Final model saved to ppo_final.pth")
        print(
            f"Best mean({log_window}) during training = {best_mean_100:.3f}, "
            f"best model at {best_model_path}"
        )

        if os.path.exists(best_model_path):
            best_state = torch.load(best_model_path, map_location=torch.device("cpu"))
            agent.policy.load_state_dict(best_state)
        else:
            print("Warning: best model file not found, using final model instead.")

        train_speed = sumo_env.speed_all_steps       # (T, 1)
        train_distance = sumo_env.distance_all_steps
        train_fuel = sumo_env.fuel_all_steps
        train_vehNum = sumo_env.vehNum_all_steps     # (T,1)
        step_length = sumo_env.step_length

        T_train = train_vehNum.shape[0] if train_vehNum.size > 0 else 1

        train_mean_speed = float(np.mean(train_speed)) if train_speed.size > 0 else 0.0
        train_speed_std = float(np.std(train_speed)) if train_speed.size > 0 else 0.0
        train_nVehEntered = float(np.sum(train_vehNum))
        train_flow = 3600.0 * train_nVehEntered / (T_train * step_length)
        train_fuel_dis = (
            float(np.sum(train_fuel) / (train_distance[-1, 0] + 1e-6))
            if train_distance.size > 0
            else 0.0
        )

        # plot
        episodes = np.arange(1, len(all_returns) + 1)

        plt.figure()
        plt.plot(episodes, all_returns)
        plt.xlabel("Episode")
        plt.ylabel("Return")
        plt.title("Intersection (RL): return vs episode")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("training_intersection_return.png", dpi=150)
        plt.close()

        plt.figure()
        plt.plot(episodes, ep_mean_speeds)
        plt.xlabel("Episode")
        plt.ylabel("Mean speed (m/s)")
        plt.title("Intersection (RL): mean speed vs episode")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("training_intersection_mean_speed.png", dpi=150)
        plt.close()

        plt.figure()
        plt.plot(episodes, ep_flows)
        plt.xlabel("Episode")
        plt.ylabel("Flow (veh/h)")
        plt.title("Intersection (RL): traffic flow vs episode")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("training_intersection_flow.png", dpi=150)
        plt.close()

        log_path = "training_intersection_log.csv"
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "return", "ep_mean_speed", "ep_flow"])
            for ep_id, (ret, ms, fl) in enumerate(
                zip(all_returns, ep_mean_speeds, ep_flows), start=1
            ):
                writer.writerow([ep_id, ret, ms, fl])
        print(f"Per-episode training log saved to {log_path}")

    else:
        train_mean_speed = None
        train_speed_std = None
        train_nVehEntered = None
        train_flow = None
        train_fuel_dis = None
        step_length = sumo_env.step_length  

    env.close()

    # eval
    n_eval_runs = 5 

    eval_mean_speeds = []
    eval_speed_stds = []
    eval_flows = []
    eval_fuel_dis = []
    eval_nVehEntered = []

    for eval_id in range(n_eval_runs):
        env_eval = gym.make(
            "Sumo4M20Env-v0",
            controller=controller,
            road_network=road_network,
            speed_goal=speed_goal,
            fixed_speed=fixed_speed,
            random_seed=random_seed + 1 + eval_id,  
        )
        sumo_env_eval = env_eval.unwrapped

        obs, info = env_eval.reset()

        if road_network == "ring":
            predict_speed = np.zeros((predict_num_step, sumo_env_eval.num_vehicles))
            predict_fuel = np.zeros((predict_num_step, sumo_env_eval.num_vehicles))
            predict_distance = np.zeros((predict_num_step, sumo_env_eval.num_vehicles))
        else:
            predict_speed = np.zeros((predict_num_step,))
            predict_fuel = np.zeros((predict_num_step,))
            predict_distance = np.zeros((predict_num_step,))

        for i in range(predict_num_step):
            if controller == "RL":
                action = agent.select_action_deterministic(obs)

                if isinstance(action, np.ndarray):
                    clipped_action = np.clip(
                        action, env_eval.action_space.low, env_eval.action_space.high
                    )
                    if action_dim == 1:
                        env_action = float(clipped_action[0])
                    else:
                        env_action = clipped_action.astype(float)
                else:
                    env_action = float(
                        np.clip(
                            action,
                            env_eval.action_space.low[0],
                            env_eval.action_space.high[0],
                        )
                    )
            elif controller == "fixed":
                env_action = fixed_speed
            else:  # "no_control"
                env_action = None

            obs, reward, terminated, truncated, info = env_eval.step(env_action)

            if road_network == "ring":
                predict_speed[i, :] = obs
                predict_fuel[i, :] = info["fuel"]
                predict_distance[i, :] = info["distance"]
            else:
                mean_speed = info.get("mean_speed", 0.0)
                fuel_step = info.get("fuel", np.array([]))
                dist_step = info.get("distance", np.array([]))

                if isinstance(fuel_step, np.ndarray):
                    mean_fuel = float(fuel_step.mean()) if fuel_step.size > 0 else 0.0
                else:
                    mean_fuel = float(fuel_step)

                if isinstance(dist_step, np.ndarray):
                    mean_distance = float(dist_step.mean()) if dist_step.size > 0 else 0.0
                else:
                    mean_distance = float(dist_step)

                predict_speed[i] = mean_speed
                predict_fuel[i] = mean_fuel
                predict_distance[i] = mean_distance

            if terminated or truncated:
                obs, info = env_eval.reset()

        predict_vehNum = sumo_env_eval.vehNum_all_steps
        step_length_eval = sumo_env_eval.step_length
        T_predict = predict_vehNum.shape[0] if predict_vehNum.size > 0 else 1

        if road_network == "ring":
            mean_speed_run = float(np.mean(predict_speed))
            speed_std_run = float(np.mean(np.std(predict_speed, axis=0)))
            nVeh_run = float(np.sum(predict_vehNum))
            flow_run = 3600.0 * nVeh_run / (T_predict * step_length_eval)
            fuel_dis_run = float(
                np.mean(
                    np.sum(predict_fuel, axis=0) / (predict_distance[-1, :] + 1e-6)
                )
            )
        else:
            mean_speed_run = float(np.mean(predict_speed)) if predict_speed.size > 0 else 0.0
            speed_std_run = float(np.std(predict_speed)) if predict_speed.size > 0 else 0.0
            nVeh_run = float(np.sum(predict_vehNum))
            flow_run = 3600.0 * nVeh_run / (T_predict * step_length_eval)
            fuel_dis_run = (
                float(np.sum(predict_fuel) / (predict_distance[-1] + 1e-6))
                if predict_distance.size > 0
                else 0.0
            )

        eval_mean_speeds.append(mean_speed_run)
        eval_speed_stds.append(speed_std_run)
        eval_flows.append(flow_run)
        eval_fuel_dis.append(fuel_dis_run)
        eval_nVehEntered.append(nVeh_run)

        env_eval.close()

    predict_mean_speed = float(np.mean(eval_mean_speeds))
    predict_speed_std = float(np.mean(eval_speed_stds))
    predict_nVehEntered = float(np.mean(eval_nVehEntered))
    predict_flow = float(np.mean(eval_flows))
    predict_fuel_dis = float(np.mean(eval_fuel_dis))


    # output
    file_path = "results.csv"
    row_header = [
        "controller",
        "train_num_step",
        "train_mean_speed",
        "train_speed_std",
        "train_nVehEntered",
        "train_flow",
        "train_fuel_dis",
        "predict_mean_speed",
        "predict_speed_std",
        "predict_nVehEntered",
        "predict_flow",
        "predict_fuel_dis",
    ]
    row_data = [
        controller,
        train_num_step,
        train_mean_speed,
        train_speed_std,
        train_nVehEntered,
        train_flow,
        train_fuel_dis,
        predict_mean_speed,
        predict_speed_std,
        predict_nVehEntered,
        predict_flow,
        predict_fuel_dis,
    ]

    file_exists = os.path.exists(file_path)

    try:
        with open(file_path, "a", newline="") as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(row_header)
            writer.writerow(row_data)
        print(f"Results appended to {file_path}")
    except PermissionError:
        backup_path = "results_backup.csv"
        backup_exists = os.path.exists(backup_path)
        with open(backup_path, "a", newline="") as file:
            writer = csv.writer(file)
            if not backup_exists:
                writer.writerow(row_header)
            writer.writerow(row_data)
        print(
            f"Warning: could not write to {file_path} (PermissionError). "
            f"Results have been written to {backup_path} instead."
        )
