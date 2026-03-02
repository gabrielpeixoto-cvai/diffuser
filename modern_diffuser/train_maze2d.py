import os
import torch
import numpy as np
import minari
from torch.utils.data import DataLoader, TensorDataset

import sys
import gymnasium as gym
import gymnasium_robotics

gym.register_envs(gymnasium_robotics)

from core.temporal import TemporalUnet
from core.diffusion import GaussianDiffusion
from core.training import Trainer
from core.sequence import GoalDataset
from core.rendering import Maze2dRenderer
from core.arrays import batchify, report_parameters

ENV_NAME = "PointMaze_Large-v3"
DATASET_NAME = "D4RL/pointmaze/large-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

dataset = GoalDataset(
    env=DATASET_NAME,
    horizon=256,
    normalizer="LimitsNormalizer",
    preprocess_fns=["maze2d_set_terminals"],
    use_padding=False,
    max_path_length=4000,
)

renderer = Maze2dRenderer(env=DATASET_NAME)

observation_dim = dataset.observation_dim
action_dim = dataset.action_dim

model = TemporalUnet(
    horizon=256,
    transition_dim=observation_dim + action_dim,
    cond_dim=observation_dim,
    dim_mults=(1, 4, 8),
).to(DEVICE)

diffusion = GaussianDiffusion(
    model=model,
    horizon=256,
    observation_dim=observation_dim,
    action_dim=action_dim,
    n_timesteps=256,
    loss_type="l2",
    clip_denoised=True,
    predict_epsilon=False,
    action_weight=1,
    loss_discount=1,
    loss_weights=None,
).to(DEVICE)

n_train_steps = 2e6
n_steps_per_epoch = 10000
n_saves = 50

trainer = Trainer(
    diffusion_model=diffusion,
    dataset=dataset,
    renderer=renderer,
    train_batch_size=32,
    train_lr=2e-4,
    gradient_accumulate_every=2,
    ema_decay=0.995,
    sample_freq=1000,
    save_freq=1000,
    label_freq=int(n_train_steps // n_saves),
    save_parallel=False,
    results_folder="checkpoints",
    bucket=None,
    n_reference=50,
)

# -----------------------------------------------------------------------------#
# ------------------------ test forward & backward pass -----------------------#
# -----------------------------------------------------------------------------#

report_parameters(model)

print("Testing forward...", end=" ", flush=True)
batch = batchify(dataset[0])
loss, _ = diffusion.loss(*batch)
loss.backward()
print("✓")


# -----------------------------------------------------------------------------#
# --------------------------------- main loop ---------------------------------#
# -----------------------------------------------------------------------------#

n_epochs = int(n_train_steps // n_steps_per_epoch)

for i in range(n_epochs):
    print(f"Epoch {i} / {n_epochs}")
    trainer.train(n_train_steps=n_steps_per_epoch)
