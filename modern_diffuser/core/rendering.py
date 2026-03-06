import os
import numpy as np
import einops
import imageio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import gymnasium as gym
import mujoco
import warnings
import pdb

from .arrays import to_np
from .video import save_video, save_videos

from .d4rl import load_environment

# -----------------------------------------------------------------------------#
# ------------------------------- helper structs ------------------------------#
# -----------------------------------------------------------------------------#


def env_map(env_name):
    """
    map D4RL dataset names to custom fully-observed
    variants for rendering
    """
    if "halfcheetah" in env_name:
        return "HalfCheetahFullObs-v2"
    elif "hopper" in env_name:
        return "HopperFullObs-v2"
    elif "walker2d" in env_name:
        return "Walker2dFullObs-v2"
    else:
        return env_name


# -----------------------------------------------------------------------------#
# ------------------------------ helper functions -----------------------------#
# -----------------------------------------------------------------------------#


def atmost_2d(x):
    while x.ndim > 2:
        x = x.squeeze(0)
    return x


def zipsafe(*args):
    length = len(args[0])
    assert all([len(a) == length for a in args])
    return zip(*args)


def zipkw(*args, **kwargs):
    nargs = len(args)
    keys = kwargs.keys()
    vals = [kwargs[k] for k in keys]
    zipped = zipsafe(*args, *vals)
    for items in zipped:
        zipped_args = items[:nargs]
        zipped_kwargs = {k: v for k, v in zipsafe(keys, items[nargs:])}
        yield zipped_args, zipped_kwargs


def get_image_mask(img):
    background = (img == 255).all(axis=-1, keepdims=True)
    mask = ~background.repeat(3, axis=-1)
    return mask


def plot2img(fig, remove_margins=True):
    # https://stackoverflow.com/a/35362787/2912349
    # https://stackoverflow.com/a/54334430/2912349

    from matplotlib.backends.backend_agg import FigureCanvasAgg

    if remove_margins:
        fig.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0, hspace=0)

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    img_as_string, (width, height) = canvas.print_to_buffer()
    return np.frombuffer(img_as_string, dtype="uint8").reshape((height, width, 4))


# -----------------------------------------------------------------------------#
# ---------------------------------- renderers --------------------------------#
# -----------------------------------------------------------------------------#


class MuJoCoRenderer:
    """
    default mujoco renderer using the official bindings
    """

    def __init__(self, env):
        if type(env) is str:
            env = env_map(env)
            self.env = gym.make(env, render_mode="rgb_array")
        else:
            self.env = env
        ## - 1 because the envs in renderer are fully-observed
        self.observation_dim = np.prod(self.env.observation_space.shape) - 1
        self.action_dim = np.prod(self.env.action_space.shape)

        self.model = self.env.unwrapped.model
        self.data = self.env.unwrapped.data
        self.renderer = None
        self._render_dim = None

    def pad_observation(self, observation):
        state = np.concatenate(
            [
                np.zeros(1),
                observation,
            ]
        )
        return state

    def pad_observations(self, observations):
        qpos_dim = self.model.nq
        ## xpos is hidden
        xvel_dim = qpos_dim - 1
        xvel = observations[:, xvel_dim]
        xpos = np.cumsum(xvel) * self.env.unwrapped.dt
        states = np.concatenate(
            [
                xpos[:, None],
                observations,
            ],
            axis=-1,
        )
        return states

    def render(
        self,
        observation,
        dim=256,
        partial=False,
        qvel=True,
        render_kwargs=None,
        conditions=None,
    ):

        if type(dim) == int:
            dim = (dim, dim)
        width, height = dim

        if self.renderer is None or self._render_dim != dim:
            if self.renderer is not None:
                self.renderer.close()
            try:
                self.renderer = mujoco.Renderer(self.model, height=height, width=width)
                self._render_dim = dim
            except Exception as e:
                print(
                    f"[ utils/rendering ] Warning: could not initialize renderer: {e}"
                )
                return np.zeros((*dim, 3), np.uint8)

        if render_kwargs is None:
            xpos = observation[0] if not partial else 0
            render_kwargs = {
                "trackbodyid": 2,
                "distance": 3,
                "lookat": [xpos, -0.5, 1],
                "elevation": -20,
            }

        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, cam)

        for key, val in render_kwargs.items():
            if key == "lookat":
                cam.lookat[:] = val[:]
            elif key == "trackbodyid":
                cam.trackbodyid = val
                cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            else:
                setattr(cam, key, val)

        if partial:
            state = self.pad_observation(observation)
        else:
            state = observation

        qpos_dim = self.model.nq
        if not qvel or state.shape[-1] == qpos_dim:
            qvel_dim = self.model.nv
            state = np.concatenate([state, np.zeros(qvel_dim)])

        set_state(self.env, state)
        mujoco.mj_forward(self.model, self.data)

        self.renderer.update_scene(self.data, camera=cam)
        data = self.renderer.render()

        return data

    def _renders(self, observations, **kwargs):
        images = []
        for observation in observations:
            img = self.render(observation, **kwargs)
            images.append(img)
        return np.stack(images, axis=0)

    def renders(self, samples, partial=False, **kwargs):
        if partial:
            samples = self.pad_observations(samples)
            partial = False

        sample_images = self._renders(samples, partial=partial, **kwargs)

        composite = np.ones_like(sample_images[0]) * 255

        for img in sample_images:
            mask = get_image_mask(img)
            composite[mask] = img[mask]

        return composite

    def composite(self, savepath, paths, dim=(1024, 256), **kwargs):

        render_kwargs = {
            "trackbodyid": 2,
            "distance": 10,
            "lookat": [5, 2, 0.5],
            "elevation": 0,
        }
        images = []
        for path in paths:
            ## [ H x obs_dim ]
            path = atmost_2d(path)
            img = self.renders(
                to_np(path),
                dim=dim,
                partial=True,
                qvel=True,
                render_kwargs=render_kwargs,
                **kwargs,
            )
            images.append(img)
        images = np.concatenate(images, axis=0)

        if savepath is not None:
            imageio.imsave(savepath, images)
            print(f"Saved {len(paths)} samples to: {savepath}")

        return images

    def render_rollout(self, savepath, states, **video_kwargs):
        if type(states) is list:
            states = np.array(states)
        images = self._renders(states, partial=True)
        save_video(savepath, images, **video_kwargs)

    def render_plan(self, savepath, actions, observations_pred, state, fps=30):
        ## [ batch_size x horizon x observation_dim ]
        observations_real = rollouts_from_state(self.env, state, actions)

        observations_real = observations_real[:, :-1]

        images_pred = np.stack(
            [self._renders(obs_pred, partial=True) for obs_pred in observations_pred]
        )

        images_real = np.stack(
            [self._renders(obs_real, partial=False) for obs_real in observations_real]
        )

        ## [ batch_size x horizon x H x W x C ]
        images = np.concatenate([images_pred, images_real], axis=-2)
        save_videos(savepath, *images)

    def render_diffusion(self, savepath, diffusion_path, **video_kwargs):
        """
        diffusion_path : [ n_diffusion_steps x batch_size x 1 x horizon x joined_dim ]
        """
        render_kwargs = {
            "trackbodyid": 2,
            "distance": 10,
            "lookat": [10, 2, 0.5],
            "elevation": 0,
        }

        diffusion_path = to_np(diffusion_path)

        n_diffusion_steps, batch_size, _, horizon, joined_dim = diffusion_path.shape

        frames = []
        for t in reversed(range(n_diffusion_steps)):
            print(f"[ utils/renderer ] Diffusion: {t} / {n_diffusion_steps}")

            ## [ batch_size x horizon x observation_dim ]
            states_l = diffusion_path[t].reshape(batch_size, horizon, joined_dim)[
                :, :, : self.observation_dim
            ]

            frame = []
            for states in states_l:
                img = self.composite(
                    None,
                    states,
                    dim=(1024, 256),
                    partial=True,
                    qvel=True,
                    render_kwargs=render_kwargs,
                )
                frame.append(img)
            frame = np.concatenate(frame, axis=0)

            frames.append(frame)

        save_video(savepath, frames, **video_kwargs)

    def __call__(self, *args, **kwargs):
        return self.renders(*args, **kwargs)


# -----------------------------------------------------------------------------#
# ----------------------------------- maze2d ----------------------------------#
# -----------------------------------------------------------------------------#

MAZE_BOUNDS = {
    "maze2d-umaze-v1": (0, 5, 0, 5),
    "maze2d-medium-v1": (0, 8, 0, 8),
    "maze2d-large-v1": (0, 9, 0, 12),
}


class MazeRendererOld:

    def __init__(self, env):
        if type(env) is str:
            env = load_environment(env)

        # Use getattr to prevent an AttributeError if _config doesn't exist
        self._config = getattr(env.unwrapped, "_config", None)

        if self._config is not None:
            self._background = self._config != " "
        else:
            # We will rely on subclasses like Maze2dRenderer to set this
            self._background = None

        self._remove_margins = False
        self._extent = (0, 1, 1, 0)

    def renders(self, observations, conditions=None, title=None):
        plt.clf()
        fig = plt.gcf()
        fig.set_size_inches(5, 5)

        # Only draw the background if it was successfully found
        if self._background is not None:
            plt.imshow(
                self._background * 0.5,
                extent=self._extent,
                cmap=plt.cm.binary,
                vmin=0,
                vmax=1,
            )

        path_length = len(observations)
        colors = plt.cm.jet(np.linspace(0, 1, path_length))
        plt.plot(observations[:, 1], observations[:, 0], c="black", zorder=10)
        plt.scatter(observations[:, 1], observations[:, 0], c=colors, zorder=20)
        plt.axis("off")
        plt.title(title)
        img = plot2img(fig, remove_margins=self._remove_margins)
        return img

    def composite(self, savepath, paths, ncol=5, **kwargs):
        """
        savepath : str
        observations : [ n_paths x horizon x 2 ]
        """
        assert (
            len(paths) % ncol == 0
        ), "Number of paths must be divisible by number of columns"

        images = []
        for path, kw in zipkw(paths, **kwargs):
            img = self.renders(*path, **kw)
            images.append(img)
        images = np.stack(images, axis=0)

        nrow = len(images) // ncol
        images = einops.rearrange(
            images, "(nrow ncol) H W C -> (nrow H) (ncol W) C", nrow=nrow, ncol=ncol
        )
        imageio.imsave(savepath, images)
        print(f"Saved {len(paths)} samples to: {savepath}")


class Maze2dRendererOld(MazeRendererOld):

    def __init__(self, env, observation_dim=None):
        self.env_name = env
        self.env = load_environment(env)
        self.observation_dim = np.prod(self.env.observation_space.shape)
        self.action_dim = np.prod(self.env.action_space.shape)
        self.goal = None

        # In Gymnasium-Robotics, the maze map is stored under env.unwrapped.maze.maze_map
        if hasattr(self.env.unwrapped, "maze"):
            maze_arr = np.array(self.env.unwrapped.maze.maze_map)
            # Walls are typically 1 in the modern gymnasium-robotics API
            self._background = maze_arr == 1
        else:
            # Fallback for the older D4RL API
            maze_arr = (
                self.env.unwrapped.maze_arr
                if hasattr(self.env, "unwrapped")
                else self.env.maze_arr
            )
            # Walls were 10 in the old API
            self._background = maze_arr == 10

        self._remove_margins = False
        self._extent = (0, 1, 1, 0)

    def renders(self, observations, conditions=None, **kwargs):
        bounds = MAZE_BOUNDS.get(
            self.env_name, MAZE_BOUNDS["maze2d-large-v1"]
        )  # Added fallback

        observations = observations + 0.5
        if len(bounds) == 2:
            _, scale = bounds
            observations /= scale
        elif len(bounds) == 4:
            _, iscale, _, jscale = bounds
            observations[:, 0] /= iscale
            observations[:, 1] /= jscale
        else:
            raise RuntimeError(f"Unrecognized bounds for {self.env_name}: {bounds}")

        if conditions is not None:
            conditions /= scale
        return super().renders(observations, conditions, **kwargs)


class MazeRenderer:

    def __init__(self, env):
        if type(env) is str:
            env = load_environment(env)

        self._config = getattr(env.unwrapped, "_config", None)

        if self._config is not None:
            self._background = self._config != " "
        else:
            self._background = None

        self._remove_margins = False
        self._extent = (0, 1, 1, 0)

    def renders(self, observations, conditions=None, title=None):
        plt.clf()
        fig = plt.gcf()
        fig.set_size_inches(5, 5)

        if self._background is not None:
            plt.imshow(
                self._background * 0.5,
                extent=self._extent,
                cmap=plt.cm.binary,
                vmin=0,
                vmax=1,
            )

        path_length = len(observations)
        colors = plt.cm.jet(np.linspace(0, 1, path_length))

        # We have normalized everything in Maze2dRenderer, so X is always 0 and Y is always 1
        plt.plot(observations[:, 0], observations[:, 1], c="black", zorder=10)
        plt.scatter(observations[:, 0], observations[:, 1], c=colors, zorder=20)

        # Keep strict axis limits to prevent Matplotlib from jittering
        plt.xlim(0, 1)
        plt.ylim(1, 0)

        plt.axis("off")
        plt.title(title)
        img = plot2img(fig, remove_margins=self._remove_margins)
        return img

    def composite(self, savepath, paths, ncol=5, **kwargs):
        assert (
            len(paths) % ncol == 0
        ), "Number of paths must be divisible by number of columns"

        images = []
        for path, kw in zipkw(paths, **kwargs):
            img = self.renders(*path, **kw)
            images.append(img)
        images = np.stack(images, axis=0)

        nrow = len(images) // ncol
        images = einops.rearrange(
            images, "(nrow ncol) H W C -> (nrow H) (ncol W) C", nrow=nrow, ncol=ncol
        )
        imageio.imsave(savepath, images)
        print(f"Saved {len(paths)} samples to: {savepath}")


class Maze2dRenderer(MazeRenderer):

    def __init__(self, env, observation_dim=None):
        self.env_name = env
        self.env = load_environment(env)
        self.observation_dim = np.prod(self.env.observation_space.shape)
        self.action_dim = np.prod(self.env.action_space.shape)
        self.goal = None

        # Check if we are using the modern API to handle coordinate math correctly
        self.is_minari = hasattr(self.env.unwrapped, "maze")

        if self.is_minari:
            self.maze_arr = np.array(self.env.unwrapped.maze.maze_map)
            self._background = self.maze_arr == 1
        else:
            self.maze_arr = (
                self.env.unwrapped.maze_arr
                if hasattr(self.env, "unwrapped")
                else self.env.maze_arr
            )
            self._background = self.maze_arr == 10

        self._remove_margins = False
        self._extent = (0, 1, 1, 0)

    def renders(self, observations, conditions=None, **kwargs):
        rows, cols = self.maze_arr.shape
        observations = observations.copy()

        if self.is_minari:
            # Minari: Centered at (0,0). Map [-cols/2, cols/2] into [0, 1]
            x_norm = (observations[:, 0] / cols) + 0.5
            y_norm = 0.5 - (observations[:, 1] / rows)  # Y is inverted in image space

            observations[:, 0] = x_norm
            observations[:, 1] = y_norm

            if conditions is not None:
                conditions = conditions.copy()
                c_x_norm = (conditions[:, 0] / cols) + 0.5
                c_y_norm = 0.5 - (conditions[:, 1] / rows)
                conditions[:, 0] = c_x_norm
                conditions[:, 1] = c_y_norm
        else:
            # Legacy D4RL: Origin at top-left.
            observations = observations + 0.5
            x_norm = observations[:, 1] / cols  # D4RL swapped X and Y
            y_norm = observations[:, 0] / rows

            observations[:, 0] = x_norm
            observations[:, 1] = y_norm

            if conditions is not None:
                conditions = conditions.copy() + 0.5
                c_x_norm = conditions[:, 1] / cols
                c_y_norm = conditions[:, 0] / rows
                conditions[:, 0] = c_x_norm
                conditions[:, 1] = c_y_norm

        return super().renders(observations, conditions, **kwargs)


# -----------------------------------------------------------------------------#
# ---------------------------------- rollouts ---------------------------------#
# -----------------------------------------------------------------------------#


def set_state(env, state):
    model = env.unwrapped.model
    qpos_dim = model.nq
    qvel_dim = model.nv
    if not state.size == qpos_dim + qvel_dim:
        warnings.warn(
            f"[ utils/rendering ] Expected state of size {qpos_dim + qvel_dim}, "
            f"but got state of size {state.size}"
        )
        state = state[: qpos_dim + qvel_dim]

    env.unwrapped.set_state(state[:qpos_dim], state[qpos_dim:])


def rollouts_from_state(env, state, actions_l):
    rollouts = np.stack(
        [rollout_from_state(env, state, actions) for actions in actions_l]
    )
    return rollouts


def rollout_from_state(env, state, actions):
    model = env.unwrapped.model
    qpos_dim = model.nq
    env.unwrapped.set_state(state[:qpos_dim], state[qpos_dim:])
    observations = [env.unwrapped._get_obs()]
    for act in actions:
        # Gymnasium step returns 5 variables
        obs, rew, term, trunc, _ = env.step(act)
        observations.append(obs)
        if term or trunc:
            break

    obs_size = observations[0].size
    for i in range(len(observations), len(actions) + 1):
        ## if terminated early, pad with zeros
        observations.append(np.zeros(obs_size))
    return np.stack(observations)
