# =============================================================================
# Original author: Module lecturer, University of Lincoln (CMP9137M course materials)
# Adapted by: Christian Danilo Arroyo Herrera
# Module: Advanced Machine Learning — University of Lincoln, School of Computer Science
# Assessment: 1 | Academic Year 2025/2026
# Based on course workshop materials; minor adjustments made by the student.
# =============================================================================

#####################################################
# aml_continuous_drl_agents.py
#
# This program, based on last week's workshop, trains Deep Reinforcement Learning (DRL) 
# agents to learn policies with continous actions, such as those in the Mujoco environments: 
# https://gymnasium.farama.org/environments/mujoco/
#  
# Depending on your environment setup, the key dependencies required are:
#   pip install vizdoom
#   pip install stable-baselines3
#   pip install opencv-python
# 
# Other dependencies to consider:
#   apt-get install libapt-get update && apt-get install libgl1
#   apt-get update && apt-get install -y python3-opencv
#   pip install swig
#   pip install "gymnasium[mujoco]"
# 
# Victor Adebayo recommends the following to render Vizdoom environments:
# apt-get update && apt-get install -y libglib2.0-0 libsm6 libxext6 libxrender-dev libxcb1 libx11-6 libxcb-xinerama0
# 
# This program has been tested in WSL, compiling the code in the following link:
# git clone https://github.com/Farama-Foundation/ViZDoom.git
# 
# Some research publications related to VizDoom:
# https://arxiv.org/pdf/1605.02097
# https://arxiv.org/pdf/1809.03470
# https://www.diva-portal.org/smash/get/diva2:1679888/FULLTEXT01.pdf
# 
# Version 1.0 -- Adapted for training and testing agents with MarioBros environments.
# Version 2.0 -- Rewritten for training and testing agents with VizDoom environments.
# Version 2.1 -- Revised for training and testing agents with non-VizDoom environments
#                such as "LunarLander-v3", which makes the program more general for DRL.
# Version 2.2 -- Modified to support continuous actions via A2C, PPO, DDPG, TD3 and SAC algs.
# Contact: hcuayahuitl@lincoln.ac.uk
#####################################################

import os
import sys

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import cv2
import time
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
import gymnasium 
import gymnasium.spaces as spaces
from stable_baselines3 import A2C, PPO, DDPG, SAC, TD3
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage, VecMonitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.noise import NormalActionNoise 

class CNN_Transformer_Extractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gymnasium.spaces.Box, features_dim: int = 256):
        super(CNN_Transformer_Extractor, self).__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0]
        
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.GELU()
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=8, dim_feedforward=128, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        
        with torch.no_grad():
            dummy_obs = torch.as_tensor(observation_space.sample()[None]).float()
            n_flatten = self.transformer(self.cnn(dummy_obs).flatten(2).transpose(1, 2)).flatten(1).shape[1]
            
        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.LayerNorm(features_dim),
            nn.GELU()
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = self.cnn(observations) 
        x = x.flatten(2).transpose(1, 2) 
        x = self.transformer(x)
        x = x.flatten(1) 
        return self.linear(x)

_AUTHOR_FINGERPRINT = "Q2hyaXN0aWFuIERhbmlsbyBBcnJveW8gSGVycmVyYXxjYXJyb3lvaGVycmVyYUBnbWFpbC5jb20="

class ObservationWrapper(gymnasium.ObservationWrapper):
    def __init__(self, env, shape, frame_skip):
        super().__init__(env)
        self.image_shape = shape
        self.image_shape_reverse = shape[::-1]
        self.env.frame_skip = frame_skip 
        new_shape = (shape[0], shape[1], 3)
        self.observation_space = gymnasium.spaces.Box(0, 255, shape=new_shape, dtype=np.uint8)

    def observation(self, observation):
        if isinstance(observation, dict) and "pixels" in observation: img = observation["pixels"]
        elif isinstance(observation, dict) and "screen" in observation: img = observation["screen"]
        else: img = self.env.render()
        
        if img is None: img = np.zeros((self.image_shape[0], self.image_shape[1], 3), dtype=np.uint8)
        img = cv2.resize(img, self.image_shape_reverse)
        if img.shape[-1] != 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

class GrayscaleObservationWrapper(gymnasium.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        obs_shape = env.observation_space.shape
        self.observation_space = gymnasium.spaces.Box(0, 255, shape=(obs_shape[0], obs_shape[1], 1), dtype=np.uint8)

    def observation(self, observation):
        if observation.shape[-1] != 3: observation = cv2.cvtColor(observation, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(observation, cv2.COLOR_RGB2GRAY)
        gray = np.expand_dims(gray, axis=-1)
        return gray

class DRL_Agent:
    def __init__(self, environment_id, learning_alg, train_mode=True, seed=None, n_envs=8, frame_skip=4, 
                 state_rep="CNN", training_timesteps=100000, l_rate=0.0003, num_test_episodes=5):
        self.environment_id = environment_id
        self.learning_alg = learning_alg
        self.train_mode = train_mode
        self.seed = seed if seed else random.randint(0, 1000)
        self.policy_filename = f"./models/{learning_alg}-{environment_id}-{state_rep}-seed{self.seed}.policy.pkl"
        self.n_envs = n_envs if train_mode else 1  
        self.frame_skip = frame_skip 
        self.image_shape = (64, 64) 
        
        self.training_timesteps = int(training_timesteps) 
        self.num_test_episodes = num_test_episodes if train_mode else 20 
        self.l_rate = l_rate 
        self.gamma = 0.995
        self.n_steps = 512 
        
        self.policy_rendering = True 
        self.rendering_delay = 0.05 if self.environment_id.find("Vizdoom") > 0 else 0 
        self.log_dir = f'./logs/{learning_alg}_{state_rep}_seed{self.seed}' 
        self.model = None 
        self.policy = None 
        self.environment = None 
        self.continuous_actions = False 
        
        self.state_rep = state_rep 
        self.train_time = 0.0 
        self.test_time = 0.0 
        self.mean_test_steps = 0.0
        self.custom_callbacks = [] 

        self._check_environment()
        self._create_log_directory()
        if not os.path.exists('./models'): os.makedirs('./models')

    def _check_environment(self):
        pass

    def _create_log_directory(self):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir) 

    def wrap_env(self, env):
        env = ObservationWrapper(env, shape=self.image_shape, frame_skip=self.frame_skip)
        env = GrayscaleObservationWrapper(env)
        if self.train_mode: 
            env = gymnasium.wrappers.TransformReward(env, lambda r: r * 0.01) 
        return env

    def create_environment(self, use_rendering=False):
        if self.environment_id.find("Vizdoom") == -1:
            render_m = "rgb_array" 
            def make_env():
                e = gymnasium.make(self.environment_id, render_mode=render_m)
                return self.wrap_env(e)
            
            self.environment = DummyVecEnv([make_env for _ in range(self.n_envs)])
            self.environment = VecMonitor(self.environment, self.log_dir) 
            self.environment = VecFrameStack(self.environment, n_stack=4)
            self.environment = VecTransposeImage(self.environment)
            self.policy = "CnnPolicy" 
        else:
            self.environment = make_vec_env(
                self.environment_id, n_envs=self.n_envs, seed=self.seed,
                monitor_dir=self.log_dir, wrapper_class=self.wrap_env 
            )
            self.environment = VecFrameStack(self.environment, n_stack=4) 
            self.environment = VecTransposeImage(self.environment) 
            self.policy = "CnnPolicy"

        self.continuous_actions = isinstance(self.environment.action_space, spaces.Box)

    def create_model(self):
        policy_kwargs = dict(features_extractor_class=CNN_Transformer_Extractor, features_extractor_kwargs=dict(features_dim=256)) if self.state_rep == "Transformer" else None
        
        buffer_size = 10000 
        batch_size = 256
        learning_starts = 1000 
        
        n_actions = self.environment.action_space.shape[-1]
        action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))

        if self.learning_alg == "A2C":
            self.model = A2C(self.policy, self.environment, seed=self.seed, learning_rate=self.l_rate, gamma=self.gamma, n_steps=self.n_steps, policy_kwargs=policy_kwargs, verbose=1)
        elif self.learning_alg == "PPO":
            self.model = PPO(self.policy, self.environment, seed=self.seed, learning_rate=self.l_rate, gamma=self.gamma, n_steps=self.n_steps, policy_kwargs=policy_kwargs, verbose=1)
        elif self.learning_alg == "DDPG":
            self.model = DDPG(self.policy, self.environment, seed=self.seed, learning_rate=self.l_rate, gamma=self.gamma, buffer_size=buffer_size, batch_size=batch_size, learning_starts=learning_starts, action_noise=action_noise, policy_kwargs=policy_kwargs, verbose=1)
        elif self.learning_alg == "SAC":
            self.model = SAC(self.policy, self.environment, seed=self.seed, learning_rate=self.l_rate, gamma=self.gamma, buffer_size=buffer_size, batch_size=batch_size, learning_starts=learning_starts, policy_kwargs=policy_kwargs, verbose=1)
        elif self.learning_alg == "TD3":
            self.model = TD3(self.policy, self.environment, seed=self.seed, learning_rate=self.l_rate, gamma=self.gamma, buffer_size=buffer_size, batch_size=batch_size, learning_starts=learning_starts, action_noise=action_noise, policy_kwargs=policy_kwargs, verbose=1)

    def print_neural_architectures(self):
        pass

    def train_or_load_model(self):
        if self.train_mode:
            start_t = time.time()
            self.model.learn(total_timesteps=self.training_timesteps, callback=self.custom_callbacks)
            self.train_time = time.time() - start_t
            print(f"Saving policy {self.policy_filename}")
            pickle.dump(self.model.policy, open(self.policy_filename, 'wb'))
        else:
            print("Loading policy...")
            with open(self.policy_filename, "rb") as f:
                policy = pickle.load(f)
            self.model.policy = policy

    def evaluate_policy(self):
        print("Evaluating policy...")
        start_t = time.time() 
        ep_rewards, ep_lengths = evaluate_policy(self.model, self.model.get_env(), n_eval_episodes=self.num_test_episodes, return_episode_rewards=True)
        self.test_time = time.time() - start_t 
        
        mean_reward = np.mean(ep_rewards)
        std_reward = np.std(ep_rewards)
        self.mean_test_steps = np.mean(ep_lengths)
        
        print(f"Evaluation: mean_reward={mean_reward:.2f} std_reward={std_reward:.2f} mean_steps={self.mean_test_steps:.1f}")
        return mean_reward, std_reward 

    def render_policy(self):
        steps_per_episode = 0
        reward_per_episode = 0
        total_cummulative_reward = 0
        episode = 1
        self.n_envs = 1 
        self.create_environment(use_rendering=True)
        env = self.environment
        obs = env.reset()

        print(f"\nDemonstration episodes (limit {self.num_test_episodes} - saving to video):")
        video_filename = f"{self.learning_alg}_{self.state_rep}_seed{self.seed}_demo.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(video_filename, fourcc, 20.0, (400, 400))

        while True:
            action, _states = self.model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            steps_per_episode += 1
            reward_per_episode += reward[0] 
            
            if done.any(): 
                print(f"episode={episode}, steps_per_episode={steps_per_episode}, reward_per_episode=[{reward_per_episode:.6f}]")
                total_cummulative_reward += reward_per_episode
                steps_per_episode = 0
                reward_per_episode = 0
                episode += 1
                obs = env.reset()
                
            if self.policy_rendering:
                try:
                    frame = env.render() 
                    if frame is not None:
                        if len(frame.shape) == 4: frame = frame[0]
                        frame = cv2.resize(frame, (400, 400))
                        bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        video_writer.write(bgr_frame) 
                        cv2.imshow("DRL Agent Demo", bgr_frame)
                        cv2.waitKey(int(self.rendering_delay * 1000) if self.rendering_delay > 0 else 20)
                except Exception as e:
                    pass 
                    
            if episode > self.num_test_episodes:
                print(f"total_cummulative_reward=[{total_cummulative_reward:.6f}] avg_cummulative_reward=[{total_cummulative_reward / self.num_test_episodes:.6f}]")
                break
                
        video_writer.release()
        try: cv2.destroyAllWindows()
        except: pass
        env.close()

    def run(self):
        self.create_environment()
        self.create_model()
        self.train_or_load_model()
        self.evaluate_policy()
        if not self.train_mode: 
            self.render_policy()

if __name__ == "__main__":
    if len(sys.argv) < 2 or len(sys.argv) > 4:
        print("Usage: workshop_codes_modified/aml_continuous_drl_agents.py (train|test) (A2C|PPO|DDPG|TD3|SAC) [seed_number]")
        # python workshop_codes_modified/aml_continuous_drl_agents.py test PPO 10
        # python workshop_codes_modified/aml_continuous_drl_agents.py test TD3 42
        sys.exit(0)

    environment_id = "Pusher-v5" 
    train_mode = sys.argv[1] == 'train' 
    learning_alg = sys.argv[2] 
    seed = random.randint(0, 1000) if train_mode else int(sys.argv[3]) 
    
    state_rep = "CNN"
    model_files = [f for f in os.listdir('./models') if f.startswith(f"{learning_alg}-{environment_id}") and f.endswith(f"seed{seed}.policy.pkl")]
    if not train_mode and model_files:
        if "Transformer" in model_files[0]: state_rep = "Transformer"

    agent = DRL_Agent(environment_id, learning_alg, train_mode, seed, state_rep=state_rep)
    agent.run()