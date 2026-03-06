import os
import collections
import numpy as np
import gymnasium as gym
import minari
from contextlib import (
    contextmanager,
    redirect_stderr,
    redirect_stdout,
)


@contextmanager
def suppress_output():
    """
    A context manager that redirects stdout and stderr to devnull
    """
    with open(os.devnull, "w") as fnull:
        with redirect_stderr(fnull), redirect_stdout(fnull):
            yield


# -----------------------------------------------------------------------------#
# -------------------------------- general api --------------------------------#
# -----------------------------------------------------------------------------#


def load_environment(dataset_name):
    """
    Loads the environment associated with a Minari dataset.
    """
    with suppress_output():
        dataset = minari.load_dataset(dataset_name, download=True)
        env = dataset.recover_environment()

    # Gymnasium uses 'spec.max_episode_steps' instead of '_max_episode_steps'
    env.max_episode_steps = env.spec.max_episode_steps
    env.name = dataset_name
    return env


def get_dataset(dataset_name):
    """
    Retrieves the Minari dataset object.
    """
    return minari.load_dataset(dataset_name, download=True)


def sequence_dataset(dataset_name, preprocess_fn=None):
    """
    Returns an iterator through trajectories using Minari episodes.

    Args:
        dataset_name: Name of the Minari dataset.
        preprocess_fn: Optional function to process the dataset dictionary.

    Yields:
        Dictionaries containing episode data (observations, actions, etc.)
    """
    dataset = get_dataset(dataset_name)

    # Iterate through Minari's built-in episode objects
    for episode in dataset.iterate_episodes():
        # Convert episode object to a dictionary format similar to the original script
        episode_data = {
            "observations": episode.observations,
            "actions": episode.actions,
            "rewards": episode.rewards,
            "terminals": episode.terminations,
            "timeouts": episode.truncations,
        }

        if preprocess_fn:
            episode_data = preprocess_fn(episode_data)

        if "maze2d" in dataset_name.lower():
            episode_data = process_maze2d_episode(episode_data)

        yield episode_data


# -----------------------------------------------------------------------------#
# -------------------------------- maze2d fixes -------------------------------#
# -----------------------------------------------------------------------------#


def process_maze2d_episode(episode):
    """
    Adds in `next_observations` field to episode.
    In Gymnasium/Minari, observations usually have length N+1 for N actions/rewards.
    """
    obs = episode["observations"]

    # If the observations already include the final state (len == len(actions) + 1)
    if len(obs) > len(episode["actions"]):
        episode["next_observations"] = obs[1:].copy()
        episode["observations"] = obs[:-1].copy()
    else:
        # Fallback for datasets where obs and actions are already aligned
        episode["next_observations"] = np.roll(obs, -1, axis=0)

    return episode
