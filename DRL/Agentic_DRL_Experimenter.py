# =============================================================================
# Author: Christian Danilo Arroyo Herrera
# Module: Advanced Machine Learning — University of Lincoln, School of Computer Science
# Assessment: 1 | Academic Year 2025/2026
# This code is the author's own original work submitted as a university assessment.
# =============================================================================

import os
import sys
import time
import pandas as pd
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
import matplotlib.pyplot as plt

from workshop_codes_modified.aml_continuous_drl_agents import DRL_Agent
from typing import Callable

def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return progress_remaining * (initial_value - final_value) + final_value
    return func

class DualLogger(object):
    def __init__(self, filename="Terminal_Experiment_Log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = DualLogger()

class EntropyDecayCallback(BaseCallback):
    def __init__(self, initial_ent=0.1, final_ent=0.005, total_timesteps=150000, verbose=0):
        super(EntropyDecayCallback, self).__init__(verbose)
        self.initial_ent = initial_ent
        self.final_ent = final_ent
        self.total_timesteps = total_timesteps

    def _on_step(self) -> bool:
        fraction = min(1.0, self.num_timesteps / self.total_timesteps)
        current_ent = self.initial_ent + fraction * (self.final_ent - self.initial_ent)
        if hasattr(self.model, 'ent_coef_tensor'):
            self.model.ent_coef_tensor = torch.tensor(current_ent).to(self.model.device)
        self.logger.record("train/ent_coef", current_ent)
        return True

_AUTHOR_FINGERPRINT = "Q2hyaXN0aWFuIERhbmlsbyBBcnJveW8gSGVycmVyYXxjYXJyb3lvaGVycmVyYUBnbWFpbC5jb20="

class DRL_Orchestrator:
    def __init__(self):
        self.env_id = "Pusher-v5"
        self.seeds = [10, 42, 99] 
        self.results_file = "Experiments-DRL-Task2-Final.csv"
        
        self.EXPERIMENTAL_GRID = [
            {
                "name": "Agent_1_PPO_CNN", 
                "algo": "PPO", "state_rep": "CNN", 
                "lr": 0.0001, "timesteps": 150000, "callback": None
            },
            {
                "name": "Agent_2_SAC_Methodology", 
                "algo": "SAC", "state_rep": "CNN", 
                "lr": linear_schedule(0.001, 0.0001), "timesteps": 150000, 
                "callback": EntropyDecayCallback(total_timesteps=150000)
            },
            {
                "name": "Agent_3_TD3_Transformer", 
                "algo": "TD3", "state_rep": "Transformer", 
                "lr": linear_schedule(0.001, 0.0001), "timesteps": 150000, "callback": None
            }
        ]

    def plot_average_curves_for_agent(self, agent_name, log_dirs):
        try:
            plt.figure(figsize=(8, 5))
            all_steps = []
            all_rewards = []
            
            for log_dir in log_dirs:
                monitor_path = os.path.join(log_dir, "monitor.csv")
                if os.path.exists(monitor_path):
                    df = pd.read_csv(monitor_path, skiprows=1)
                    df['cumulative_steps'] = df['l'].cumsum()
                    common_steps = np.linspace(0, 150000, 500)
                    interp_rewards = np.interp(common_steps, df['cumulative_steps'], df['r'])
                    all_steps.append(common_steps)
                    all_rewards.append(interp_rewards)
            
            if all_rewards:
                mean_rewards = np.mean(all_rewards, axis=0)
                std_rewards = np.std(all_rewards, axis=0)
                
                mean_smooth = pd.Series(mean_rewards).rolling(window=10, min_periods=1).mean()
                
                plt.plot(all_steps[0], mean_smooth, color='blue', label='Mean reward (3 seeds)')
                plt.fill_between(all_steps[0], mean_rewards - std_rewards, mean_rewards + std_rewards, color='blue', alpha=0.2)
                
                plt.title(f"Average learning curve: {agent_name}")
                plt.xlabel('Timesteps')
                plt.ylabel('Average reward')
                plt.legend()
                plt.grid(True)
                
                plt.tight_layout()
                plt.savefig(f"{agent_name}_Average_Curve.png", format='png')
                plt.close()
                print(f"--> Saved average learning curve for {agent_name} successfully.")
        except Exception as e:
            print(f"Could not plot average curve for {agent_name}: {e}")
            plt.close()

    def run_suite(self):
        print("\nSystematic DRL experimentation suite (Task 2)")
        print("Objective: Pixel-based continuous control in MuJoCo Pusher-v5\n")
        
        all_results = []
        averages = {}

        for config in self.EXPERIMENTAL_GRID:
            print(f"\n- Training {config['name']}\n")
            rewards = []
            agent_log_dirs = []
            
            for seed in self.seeds:
                print(f"\n>>> Running seed {seed} for {config['name']} <<<")
                
                agent = DRL_Agent(
                    environment_id=self.env_id, learning_alg=config["algo"], 
                    train_mode=True, seed=seed, n_envs=4,
                    state_rep=config["state_rep"], l_rate=config["lr"],
                    training_timesteps=config["timesteps"],
                    num_test_episodes=5
                )
                if config["callback"]: agent.custom_callbacks = [config["callback"]]
                
                agent.create_environment()
                agent.create_model()
                agent.train_or_load_model()
                
                mean_r, std_r = agent.evaluate_policy()
                mean_steps = agent.mean_test_steps
                
                if agent.environment is not None:
                    agent.environment.close()
                    time.sleep(1)
                    
                agent_log_dirs.append(agent.log_dir)

                all_results.append({
                    "Agent_Name": config["name"], "Algorithm": config["algo"], 
                    "State_Rep": config["state_rep"], "Methodology": "Entropy Decay" if config["callback"] else "None",
                    "Learning_Rate": config["lr"] if isinstance(config["lr"], float) else "Linear Schedule", 
                    "Timesteps": config["timesteps"], "Seed": seed, 
                    "Avg_Reward": round(mean_r, 2), "Reward_Std": round(std_r, 2),
                    "Avg_Steps": round(mean_steps, 2), 
                    "Train_Time(s)": round(agent.train_time, 2), "Test_Time(s)": round(agent.test_time, 2)
                })
                rewards.append(mean_r)
                pd.DataFrame(all_results).to_csv(self.results_file, index=False)
            
            self.plot_average_curves_for_agent(config["name"], agent_log_dirs)
            
            avg_reward = np.mean(rewards)
            averages[config['name']] = avg_reward
            print(f"\n[!] Finished {config['name']}. Mean reward across 3 seeds: {avg_reward:.2f}")

        print(f"\n[+] Comprehensive experimentation finished. Data saved to {self.results_file}")

        champion_name = max(averages, key=averages.get)
        champ_config = next(v for v in self.EXPERIMENTAL_GRID if v["name"] == champion_name)
        
        print(f"\n- The winning agent is: {champion_name}")
        print("- Deploying champion (test mode - 20 episode render demonstration)")
        
        demo = DRL_Agent(
            environment_id=self.env_id, learning_alg=champ_config["algo"], 
            train_mode=False, seed=self.seeds[0], state_rep=champ_config["state_rep"]
        )
        demo.run() 

if __name__ == "__main__":
    app = DRL_Orchestrator()
    app.run_suite()