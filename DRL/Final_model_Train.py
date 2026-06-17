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
import matplotlib.pyplot as plt

from workshop_codes_modified.aml_continuous_drl_agents import DRL_Agent
from typing import Callable

OUTPUT_DIR = "last_training_PPO_CNN"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return progress_remaining * (initial_value - final_value) + final_value
    return func

class DualLogger(object):
    def __init__(self, filename=os.path.join(OUTPUT_DIR, "Final_model_Terminal_Log.txt")):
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

_AUTHOR_FINGERPRINT = "Q2hyaXN0aWFuIERhbmlsbyBBcnJveW8gSGVycmVyYXxjYXJyb3lvaGVycmVyYUBnbWFpbC5jb20="

class Final_model_Orchestrator:
    def __init__(self):
        self.env_id = "Pusher-v5"
        self.seed = 10
        self.results_file = os.path.join(OUTPUT_DIR, "Final_model_Metrics.csv")
        
        # self.config = {
        #     "name": "Final_model_PPO_Transformer", 
        #     "algo": "PPO", 
        #     "state_rep": "Transformer",
        #     "lr": linear_schedule(0.001, 0.0001),
        #     "timesteps": 500000
        # }

        self.config = {
            "name": "Final_model_PPO_CNN", 
            "algo": "PPO", 
            "state_rep": "CNN",
            "lr": linear_schedule(0.001, 0.0001),
            "timesteps": 1000000
        }

    def plot_learning_curve(self, log_dir):
        try:
            plt.figure(figsize=(8, 5))
            monitor_path = os.path.join(log_dir, "monitor.csv")
            
            if os.path.exists(monitor_path):
                df = pd.read_csv(monitor_path, skiprows=1)
                df['cumulative_steps'] = df['l'].cumsum()
                
                df['smooth_reward'] = df['r'].rolling(window=50, min_periods=1).mean()
                
                plt.plot(df['cumulative_steps'], df['smooth_reward'], color='purple', label=f'{self.config["algo"]}+{self.config["state_rep"]} (seed {self.seed})')
                
                plt.title(f"Final_model learning curve: {self.config['name']}")
                plt.xlabel('Timesteps')
                plt.ylabel('Reward')
                plt.legend()
                plt.grid(True)
                
                plt.tight_layout()
                png_path = os.path.join(OUTPUT_DIR, f"{self.config['name']}_Curve.png")
                plt.savefig(png_path, format='png')
                plt.close()
                print(f"--> Saved learning curve successfully to {png_path}.")
            else:
                print("Could not find monitor.csv to plot the curve.")
        except Exception as e:
            print(f"Could not plot curve: {e}")
            plt.close()

    def run_Final_model(self):
        print(f"\n - Final_model run: {self.config['algo']} with {self.config['state_rep']} architecture")
        print(f"- Objective: {self.config['timesteps']:,} timesteps | Seed: {self.seed} \n")
        
        agent = DRL_Agent(
            environment_id=self.env_id, learning_alg=self.config["algo"], 
            train_mode=True, seed=self.seed, n_envs=4,
            state_rep=self.config["state_rep"], l_rate=self.config["lr"],
            training_timesteps=self.config["timesteps"],
            num_test_episodes=20 
        )
        
        agent.create_environment()
        agent.create_model()
        agent.train_or_load_model()
        
        mean_r, std_r = agent.evaluate_policy()
        mean_steps = agent.mean_test_steps
        
        if agent.environment is not None:
            agent.environment.close()
            time.sleep(1) 
            
        all_results = [{
            "Agent_Name": self.config["name"], "Algorithm": self.config["algo"], 
            "State_Rep": self.config["state_rep"], 
            "Methodology": "Fixed LR" if isinstance(self.config["lr"], float) else "Linear LR Schedule",
            "Timesteps": self.config["timesteps"], "Seed": self.seed, 
            "Avg_Reward": round(mean_r, 2), "Reward_Std": round(std_r, 2),
            "Avg_Steps": round(mean_steps, 2), 
            "Train_Time(s)": round(agent.train_time, 2), "Test_Time(s)": round(agent.test_time, 2)
        }]
        pd.DataFrame(all_results).to_csv(self.results_file, index=False)
        print(f"\n[+] Metrics saved to {self.results_file}")
        
        self.plot_learning_curve(agent.log_dir)
        
        print("\n Deploying Final_model (test mode - render demonstration) \n")
        
        demo = DRL_Agent(
            environment_id=self.env_id, learning_alg=self.config["algo"], 
            train_mode=False, seed=self.seed, state_rep=self.config["state_rep"]
        )
        demo.run() 
        
        old_video_name = f"{self.config['algo']}_{self.config['state_rep']}_seed{self.seed}_demo.mp4"
        new_video_name = f"{self.config['algo']}_{self.config['state_rep']}_seed{self.seed}_millionSteps_demo.mp4"
        
        if os.path.exists(old_video_name):
            os.rename(old_video_name, new_video_name)
            print(f"Video saved and renamed successfully: {new_video_name}")

if __name__ == "__main__":
    app = Final_model_Orchestrator()
    app.run_Final_model()