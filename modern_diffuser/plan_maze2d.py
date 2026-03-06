import os
import torch
import json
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
from core.policies import Policy
from core.d4rl import load_environment

ENV_NAME = "PointMaze_Large-v3"
DATASET_NAME = "D4RL/pointmaze/large-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVEPATH = "checkpoints"
CONDITIONAL = False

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

env = load_environment(DATASET_NAME)

# ---------------------------------- loading ----------------------------------#

epoch = 80000
trainer.load(epoch)

# ema model is more stable trained.
policy = Policy(trainer.ema_model, dataset.normalizer)

# ---------------------------------- main loop ----------------------------------#
"""
observation, _ = env.reset()

if CONDITIONAL:
    print("Resetting target")
    env.set_target()

## set conditioning xy position to be the goal
# target = env._target
target_id = env.unwrapped.target_site_id
target = env.unwrapped.model.site_pos[target_id][:2]


cond = {
    diffusion.horizon - 1: np.array([*target, 0, 0]),
}

## observations for rendering
rollout = [observation.copy()]

total_reward = 0
for t in range(env.max_episode_steps):

    state = env.state_vector().copy()

    ## can replan if desired, but the open-loop plans are good enough for maze2d
    ## that we really only need to plan once
    if t == 0:
        cond[0] = observation

        action, samples = policy(cond, batch_size=args.batch_size)
        actions = samples.actions[0]
        sequence = samples.observations[0]
    # pdb.set_trace()

    # ####
    if t < len(sequence) - 1:
        next_waypoint = sequence[t + 1]
    else:
        next_waypoint = sequence[-1].copy()
        next_waypoint[2:] = 0
        # pdb.set_trace()

    ## can use actions or define a simple controller based on state predictions
    action = next_waypoint[:2] - state[:2] + (next_waypoint[2:] - state[2:])
    # pdb.set_trace()
    ####

    # else:
    #     actions = actions[1:]
    #     if len(actions) > 1:
    #         action = actions[0]
    #     else:
    #         # action = np.zeros(2)
    #         action = -state[2:]
    #         pdb.set_trace()

    next_observation, reward, terminal, _ = env.step(action)
    total_reward += reward
    score = env.get_normalized_score(total_reward)
    print(
        f"t: {t} | r: {reward:.2f} |  R: {total_reward:.2f} | score: {score:.4f} | "
        f"{action}"
    )

    if "maze2d" in args.dataset:
        xy = next_observation[:2]
        goal = env.unwrapped._target
        print(f"maze | pos: {xy} | goal: {goal}")

    ## update rollout observations
    rollout.append(next_observation.copy())

    # logger.log(score=score, step=t)

    if t % args.vis_freq == 0 or terminal:
        fullpath = join(args.savepath, f"{t}.png")

        if t == 0:
            renderer.composite(fullpath, samples.observations, ncol=1)

        # renderer.render_plan(join(args.savepath, f'{t}_plan.mp4'), samples.actions, samples.observations, state)

        ## save rollout thus far
        renderer.composite(
            join(SAVEPATH, "rollout.png"), np.array(rollout)[None], ncol=1
        )

        # renderer.render_rollout(join(args.savepath, f'rollout.mp4'), rollout, fps=80)

        # logger.video(rollout=join(args.savepath, f'rollout.mp4'), plan=join(args.savepath, f'{t}_plan.mp4'), step=t)

    if terminal:
        break

    observation = next_observation
# ---------------------------------- main loop ----------------------------------#

# FIXED: Unpack the 2-tuple returned by Gymnasium's reset
observation, _ = env.reset()

if CONDITIONAL:
    print("Resetting target")
    env.set_target()

target_id = env.unwrapped.target_site_id
target = env.unwrapped.model.site_pos[target_id][:2]

cond = {
    diffusion.horizon - 1: np.array([*target, 0, 0]),
}

rollout = [observation.copy()]
total_reward = 0

# Add a missing visual frequency parameter (since args.vis_freq is gone)
vis_freq = 100

for t in range(env.spec.max_episode_steps):  # Gymnasium uses spec.max_episode_steps

    # Use unwrapped to access internal states safely
    if hasattr(env.unwrapped, "state_vector"):
        state = env.unwrapped.state_vector().copy()
    else:
        # Modern MuJoCo: model and data are separate attributes on the env
        qpos = env.unwrapped.data.qpos.copy()
        qvel = env.unwrapped.data.qvel.copy()
        state = np.concatenate([qpos, qvel])

    if t == 0:
        cond[0] = observation
        # FIXED: Replaced args.batch_size with 1 (or whatever batch size you prefer)
        action, samples = policy(cond, batch_size=1)
        actions = samples.actions[0]
        sequence = samples.observations[0]

    if t < len(sequence) - 1:
        next_waypoint = sequence[t + 1]
    else:
        next_waypoint = sequence[-1].copy()
        next_waypoint[2:] = 0

    action = next_waypoint[:2] - state[:2] + (next_waypoint[2:] - state[2:])

    # FIXED: Gymnasium step() returns 5 variables
    next_observation, reward, terminated, truncated, info = env.step(action)
    terminal = terminated or truncated

    total_reward += reward

    # Note: env.get_normalized_score is a D4RL specific method.
    # If it fails, you may need to implement a custom normalizer.
    try:
        score = env.get_normalized_score(total_reward)
    except AttributeError:
        score = total_reward  # Fallback if modern env lacks this method

    print(
        f"t: {t} | r: {reward:.2f} |  R: {total_reward:.2f} | score: {score:.4f} | "
        f"{action}"
    )

    # FIXED: Replaced args.dataset with DATASET_NAME
    if "maze2d" in DATASET_NAME.lower() or "pointmaze" in DATASET_NAME.lower():
        xy = next_observation[:2]
        # In modern API, target is retrieved via site_pos as we did above
        print(f"maze | pos: {xy} | goal: {target}")

    rollout.append(next_observation.copy())

    # FIXED: Replaced args.vis_freq and args.savepath
    if t % vis_freq == 0 or terminal:
        fullpath = os.path.join(SAVEPATH, f"{t}.png")

        if t == 0:
            renderer.composite(fullpath, samples.observations, ncol=1)

        renderer.composite(
            os.path.join(SAVEPATH, "rollout.png"), np.array(rollout)[None], ncol=1
        )

    if terminal:
        break

    observation = next_observation
    """
# ---------------------------------- main loop ----------------------------------#

observation, _ = env.reset()

# FIXED: Extract the raw numpy array if the environment returns a dictionary
if isinstance(observation, dict):
    observation = observation["observation"]

if CONDITIONAL:
    print("Resetting target")
    env.set_target()

target_id = env.unwrapped.target_site_id
target = env.unwrapped.model.site_pos[target_id][:2]

cond = {
    diffusion.horizon - 1: np.array([*target, 0, 0]),
}

rollout = [observation.copy()]
total_reward = 0
vis_freq = 100

for t in range(env.spec.max_episode_steps):

    if hasattr(env.unwrapped, "state_vector"):
        state = env.unwrapped.state_vector().copy()
    else:
        qpos = env.unwrapped.data.qpos.copy()
        qvel = env.unwrapped.data.qvel.copy()
        state = np.concatenate([qpos, qvel])

    if t == 0:
        cond[0] = observation

        action, samples = policy(cond, batch_size=1)
        actions = samples.actions[0]
        sequence = samples.observations[0]

    if t < len(sequence) - 1:
        next_waypoint = sequence[t + 1]
    else:
        next_waypoint = sequence[-1].copy()
        next_waypoint[2:] = 0

    action = next_waypoint[:2] - state[:2] + (next_waypoint[2:] - state[2:])

    next_observation, reward, terminated, truncated, info = env.step(action)
    terminal = terminated or truncated

    # FIXED: Extract the raw numpy array from the step output as well
    if isinstance(next_observation, dict):
        next_observation = next_observation["observation"]

    total_reward += reward

    try:
        score = env.get_normalized_score(total_reward)
    except AttributeError:
        score = total_reward

    print(
        f"t: {t} | r: {reward:.2f} |  R: {total_reward:.2f} | score: {score:.4f} | "
        f"{action}"
    )

    if "maze2d" in DATASET_NAME.lower() or "pointmaze" in DATASET_NAME.lower():
        xy = next_observation[:2]
        print(f"maze | pos: {xy} | goal: {target}")

        distance = np.linalg.norm(xy - target)
        if distance < 0.5:
            print(f"Goal reached at step {t}!")
            terminal = True

    rollout.append(next_observation.copy())

    if t % vis_freq == 0 or terminal:
        fullpath = os.path.join(SAVEPATH, f"{t}.png")

        if t == 0:
            renderer.composite(fullpath, samples.observations, ncol=1)

        renderer.composite(
            os.path.join(SAVEPATH, "rollout.png"), np.array(rollout)[None], ncol=1
        )

    if terminal:
        break

    observation = next_observation

# logger.finish(t, env.max_episode_steps, score=score, value=0)

## save result as a json file
json_path = os.path.join(SAVEPATH, "rollout.json")
json_data = {
    "score": score,
    "step": t,
    "return": total_reward,
    "term": terminal,
    "epoch_diffusion": epoch,
}
json.dump(json_data, open(json_path, "w"), indent=2, sort_keys=True)
