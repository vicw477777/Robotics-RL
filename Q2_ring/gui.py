import numpy as np
import torch

from sumo_env import Sumo4M20Env
from ppo_agent import PPOAgent


def run_gui_episode(
    model_path="ppo_q2_best.pth",
    road_network="ring",
    speed_goal=10.0,
    fixed_speed=3.1,
    seed=0,
    max_steps=500,
):

    # sumo_env.py  self.GUI = True
    env = Sumo4M20Env(
        road_network=road_network,
        controller="RL",      
        speed_goal=speed_goal,
        fixed_speed=fixed_speed,
        random_seed=seed,
    )

    
    obs, info = env.reset()
    obs = np.array(obs, dtype=np.float32)
    state_dim = obs.shape[0]
    action_dim = 1  

    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=3e-4,
        gamma=0.99,
        K_epochs=10,
        eps_clip=0.2,
        vf_coef=0.5,
        ent_coef=0.0,
        max_grad_norm=0.5,
        action_std_init=0.2,  
        device=device,
    )

    state_dict = torch.load(model_path, map_location=device)
    agent.policy.load_state_dict(state_dict)
    agent.policy.eval()

    print(f"Loaded policy weights from '{model_path}'")
    print("Starting GUI rollout...")

    
    for t in range(max_steps):
        
        action = agent.select_action(obs, memory=None, deterministic=True)
        action_scalar = float(action[0])

        next_obs, reward, terminated, truncated, info = env.step(action_scalar)
        next_obs = np.array(next_obs, dtype=np.float32)
        obs = next_obs

        
        mean_speed = float(np.mean(obs))
        if (t + 1) % 50 == 0:
            print(
                f"Step {t+1}/{max_steps} | "
                f"mean speed: {mean_speed:.3f} m/s | reward: {reward:.2f}"
            )

        
        if terminated or truncated:
            break

    print("Rollout finished, closing SUMO.")
    env.close()


if __name__ == "__main__":
    
    run_gui_episode(
        model_path="ppo_q2_best.pth",
        road_network="ring",
        speed_goal=3.1,   
        fixed_speed=3.1,
        seed=0,
        max_steps=50,     
    )
