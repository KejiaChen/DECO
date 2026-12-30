"""Dynamic fingertip-relative windows over exposure-aligned X3 trajectories."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


FRAME_FORMAT = "x3_tcp_frames_v1"
FRAME_FEATURES = {"tcp_position_m": [3], "tcp_quaternion_xyzw": [4],
                  "gripper_opening_normalized": [1]}


def validate_horizon(horizon):
    if type(horizon) is not int or horizon < 1:
        raise ValueError(f"Expected a positive integer chunk_size, got {horizon!r}")


def window_count(length, horizon, history_steps=2):
    return max(0, length - horizon - history_steps + 1)


def training_data_config(config, *, check_model=False):
    """Resolve the sole horizon setting in an X3 frame training YAML."""
    data = config["data"].copy()
    if data.get("reader", {}).get("frame_format") == FRAME_FORMAT:
        horizon = config["model"]["chunk_size"]
        validate_horizon(horizon)
        if "chunk_size" in data:
            raise ValueError("Set only model.chunk_size for X3 frame data")
        if check_model and config["model_name"] == "dp":
            levels = len(config["model"].get("dim_list", [512, 1024, 2048]))
            stride = 2 ** (levels - 1)
            if horizon % stride:
                raise ValueError(f"DP with {levels} levels requires chunk_size divisible by {stride}; got {horizon}")
        data["chunk_size"] = horizon
    return data


@dataclass
class FrameEpisode:
    position: np.ndarray
    rotation: np.ndarray
    width: np.ndarray
    tasks: np.ndarray
    timestamps: np.ndarray

    @classmethod
    def from_table(cls, table, episode, fps, tasks, timestamps):
        def column(name):
            return table[name].combine_chunks().to_numpy(zero_copy_only=False)

        for name in ("trial", "segment_index"):
            if not np.all(column(name) == episode[name]):
                raise ValueError(f"Inconsistent {name} in episode {episode['episode_index']}")
        captures = column("capture_time_s")
        if (not np.isfinite(captures).all() or np.any(np.abs(np.diff(captures) - 1 / fps) > 0.5 / fps)
                or np.any(np.diff(column("source_image_row")) != 1)):
            raise ValueError(f"Discontinuous exposure segment in episode {episode['episode_index']}")
        length = len(tasks)
        pos = np.asarray(table["tcp_position_m"].to_pylist(), dtype=np.float64)
        quat = np.asarray(table["tcp_quaternion_xyzw"].to_pylist(), dtype=np.float64)
        width = column("gripper_opening_normalized")
        if (pos.shape != (length, 3) or not np.isfinite(pos).all() or quat.shape != (length, 4)
                or not np.allclose(np.linalg.norm(quat, axis=1), 1, rtol=0, atol=1e-6)
                or width.shape != (length,) or not np.all((width >= 0) & (width <= 1))):
            raise ValueError(f"Invalid absolute TCP pose or width in episode {episode['episode_index']}")
        return cls(pos, Rotation.from_quat(quat).as_matrix(), width, tasks, timestamps)

    def windows(self, anchors, horizon, history_steps=2):
        """Accept a scalar or a batch of valid anchors. Return raw float32 labels."""
        anchors = np.asarray(anchors)
        rows = anchors[..., None] + np.arange(1 - history_steps, horizon + 1)
        inverse = self.rotation[anchors].swapaxes(-1, -2)[..., None, :, :]
        delta = self.position[rows] - self.position[anchors][..., None, :]
        position = (inverse @ delta[..., None])[..., 0]
        rotation = inverse @ self.rotation[rows]
        rot6d = rotation[..., :2, :].reshape(*rows.shape, 6)
        values = np.concatenate((position, rot6d, self.width[rows, None]), axis=-1).astype(np.float32)
        values[..., history_steps - 1, :9] = (0, 0, 0, 1, 0, 0, 0, 1, 0)
        return values[..., :history_steps, :], values[..., history_steps:, :]


def frame_split(episodes, horizon, history_steps=2):
    validate_horizon(horizon)
    trials = {}
    for ep in episodes:
        part = ep["split"]
        if part not in ("train", "val") or trials.setdefault(ep["trial"], part) != part:
            raise ValueError(f"Invalid or inconsistent split for trial {ep['trial']}")
    split = {"source": "meta/episodes.jsonl", "chunk_size": horizon, "history_steps": history_steps}
    for part in ("train", "val"):
        group = [ep for ep in episodes if ep["split"] == part]
        count = sum(window_count(ep["length"], horizon, history_steps) for ep in group)
        if not count:
            longest = max((ep["length"] for ep in group), default=0)
            raise ValueError(f"No complete windows in {part} for H={horizon}; longest segment has {longest} frames")
        split[f"{part}_episode_indices"] = [ep["episode_index"] for ep in group]
        split[f"{part}_frames"] = sum(ep["length"] for ep in group)
        split[f"{part}_windows"] = count
    return split


class _Moments:
    """Merge batches in float64 without materializing the full window dataset."""
    def __init__(self):
        self.count = 0
        self.mean = np.zeros(10)
        self.m2 = np.zeros(10)
        self.minimum = np.full(10, np.inf)
        self.maximum = np.full(10, -np.inf)

    def add(self, values):
        rows = values.reshape(-1, 10).astype(np.float64)
        mean = rows.mean(0)
        delta = mean - self.mean
        total = self.count + len(rows)
        self.m2 += ((rows - mean) ** 2).sum(0) + delta**2 * self.count * len(rows) / total
        self.mean += delta * len(rows) / total
        self.count = total
        self.minimum = np.minimum(self.minimum, rows.min(0))
        self.maximum = np.maximum(self.maximum, rows.max(0))


def frame_statistics(labels, split, horizon, config):
    observation, action = _Moments(), _Moments()
    steps = split.get("history_steps", 2)
    batch_size = max(1, 8192 // (horizon + steps))
    for index in split["train_episode_indices"]:
        ep = labels[index]
        stop = len(ep.tasks) - horizon
        for start in range(steps - 1, stop, batch_size):
            anchors = np.arange(start, min(start + batch_size, stop))
            states, actions = ep.windows(anchors, horizon, steps)
            observation.add(states)
            action.add(actions)
    stats = dict(source_fingerprint=split["source_fingerprint"], chunk_size=horizon,
                 training_episode_indices=split["train_episode_indices"], num_frames=split["train_frames"],
                 train_windows=split["train_windows"], std_ddof=config["std_ddof"], std_epsilon=config["std_epsilon"])
    for key, moments in (("observation", observation), ("action", action)):
        std = np.sqrt(moments.m2 / (moments.count - config["std_ddof"]))
        for suffix, value in (("mean", moments.mean), ("std", std), ("min", moments.minimum), ("max", moments.maximum)):
            stats[f"{key}_{suffix}"] = value.tolist()
    return stats
