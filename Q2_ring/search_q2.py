import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from main_q2 import train_ppo 


def random_search(
    n_trials=20,
    num_episodes=200,
    max_episode_steps=500,
    road_network="ring",
    speed_goal=3.1,
    fixed_speed=3.1,
    seed=0,
):
    rng = np.random.RandomState(seed)

    records = []

    for i in range(n_trials):
        lr = 10 ** rng.uniform(-4.5, -3)
        gamma = rng.uniform(0.95, 0.995)
        eps_clip = rng.uniform(0.1, 0.3)
        K_epochs = rng.randint(5, 15)
        vf_coef = 0.5
        ent_coef = rng.uniform(0.0, 0.005)

        print(
            f"\n=== Trial {i+1}/{n_trials} ===\n"
            f"  lr={lr:.3e}, gamma={gamma:.4f}, eps_clip={eps_clip:.3f}, "
            f"K_epochs={K_epochs}, ent_coef={ent_coef:.4f}"
        )

        rewards, speeds, train_stats, agent = train_ppo(
            num_episodes=num_episodes,
            max_episode_steps=max_episode_steps,
            road_network=road_network,
            speed_goal=speed_goal,
            fixed_speed=fixed_speed,
            seed=seed + i,
            lr=lr,
            gamma=gamma,
            eps_clip=eps_clip,
            K_epochs=K_epochs,
            vf_coef=vf_coef,
            ent_coef=ent_coef,
            action_std_init=0.2,
            max_grad_norm=0.5,
            plot_training=False,  
        )

        last_k = min(20, len(rewards))
        mean_last_reward = float(np.mean(rewards[-last_k:]))
        mean_last_speed = float(np.mean(speeds[-last_k:]))

        print(f"  Mean reward (last {last_k} eps): {mean_last_reward:.3f}")
        print(f"  Mean speed  (last {last_k} eps): {mean_last_speed:.3f} m/s")

        records.append(
            dict(
                lr=lr,
                gamma=gamma,
                eps_clip=eps_clip,
                K_epochs=K_epochs,
                vf_coef=vf_coef,
                ent_coef=ent_coef,
                mean_last_reward=mean_last_reward,
                mean_last_speed=mean_last_speed,
            )
        )

    df = pd.DataFrame(records)
    df.to_csv("hyperparam_search_results.csv", index=False)
    print("\nSearch results saved to hyperparam_search_results.csv")

    return df


def plot_search_results(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    sc1 = axes[0].scatter(
        np.log10(df["lr"]), df["gamma"], c=df["mean_last_reward"]
    )
    axes[0].set_xlabel("log10(lr)")
    axes[0].set_ylabel("gamma")
    axes[0].set_title("Reward vs (lr, gamma)")
    fig.colorbar(sc1, ax=axes[0], label="mean_last_reward")

    sc2 = axes[1].scatter(
        np.log10(df["lr"]), df["eps_clip"], c=df["mean_last_speed"]
    )
    axes[1].set_xlabel("log10(lr)")
    axes[1].set_ylabel("eps_clip")
    axes[1].set_title("Speed vs (lr, eps_clip)")
    fig.colorbar(sc2, ax=axes[1], label="mean_last_speed (m/s)")

    plt.tight_layout()
    plt.savefig("search_scatter_plots.png", dpi=200)
    plt.close(fig)
    print("Saved scatter plots: search_scatter_plots.png")

    n_bins_lr = 8
    n_bins_gamma = 8

    lr_bins = np.linspace(df["lr"].min(), df["lr"].max(), n_bins_lr + 1)
    gamma_bins = np.linspace(df["gamma"].min(), df["gamma"].max(), n_bins_gamma + 1)

    heat_reward = np.zeros((n_bins_gamma, n_bins_lr))
    count = np.zeros_like(heat_reward)

    for _, row in df.iterrows():
        i = np.searchsorted(lr_bins, row["lr"]) - 1
        j = np.searchsorted(gamma_bins, row["gamma"]) - 1
        i = np.clip(i, 0, n_bins_lr - 1)
        j = np.clip(j, 0, n_bins_gamma - 1)
        heat_reward[j, i] += row["mean_last_reward"]
        count[j, i] += 1

    heat_reward = np.where(count > 0, heat_reward / count, np.nan)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(
        heat_reward,
        origin="lower",
        aspect="auto",
        extent=[
            np.log10(lr_bins[0]),
            np.log10(lr_bins[-1]),
            gamma_bins[0],
            gamma_bins[-1],
        ],
    )
    ax.set_xlabel("log10(lr)")
    ax.set_ylabel("gamma")
    ax.set_title("Hyperparam search heatmap (reward)")
    fig.colorbar(im, ax=ax, label="mean_last_reward")
    plt.tight_layout()
    plt.savefig("search_heatmap_reward.png", dpi=200)
    plt.close(fig)
    print("Saved heatmap: search_heatmap_reward.png")


if __name__ == "__main__":
    df = random_search(
        n_trials=20,
        num_episodes=200,
        max_episode_steps=500,
        road_network="ring",
        speed_goal=10,
        fixed_speed=3.1,
        seed=0,
    )
    print("\nBest hyperparameters found (by mean_last_reward):\n")
    best_idx = df["mean_last_reward"].idxmax()
    print(df.loc[best_idx])

    plot_search_results(df)
