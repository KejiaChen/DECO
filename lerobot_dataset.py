"""Local, single-camera LeRobot v2.1 reader for the repository training interface."""

from collections import OrderedDict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import av
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import yaml

from x3_tcp_frames import (FRAME_FEATURES, FRAME_FORMAT, FrameEpisode, frame_split,
                           frame_statistics, window_count)


DEFAULT_CACHE = Path(__file__).resolve().parent / ".cache/datasets/red_cup"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config/red_cup_data.yaml"


def load_reader_config(overrides=None):
    """Use the shared YAML settings, with optional per-dataset overrides."""
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())["data"]["reader"]
    config.update(overrides or {})
    steps = config.setdefault("history_steps", 2)
    if type(steps) is not int or steps < 1:
        raise ValueError("history_steps must be a positive integer")
    if "history_capture_hz" in config and steps != 2:
        raise ValueError("history_capture_hz requires two observations")
    return config


def _expect(actual, expected, name):
    if actual != expected:
        raise ValueError(f"{name}: expected {expected}, got {actual}")


def _validate_metadata(info, episodes, image_key, config):
    if "window_action_key" in config or "frame_format" in config:
        _expect(info.get("history_steps", 2), config["history_steps"], "history_steps")
    _expect(info["codebase_version"], config["codebase_version"], "codebase_version")
    for key in ("control_point", "action_representation", "source_speed", "acceptance"):
        if key in config:
            _expect(info.get(key), config[key], key)
    feature_shapes = {
        image_key: config["image_shape"],
        "observation.state": config["state_shape"],
        "action": config["action_shape"],
    }
    if config["state_shape"] == [0]:
        feature_shapes.pop("observation.state")
    if "frame_format" in config or "frame_format" in info:
        _expect(config.get("frame_format"), FRAME_FORMAT, "reader frame_format")
        _expect(info.get("frame_format"), FRAME_FORMAT, "dataset frame_format")
        _expect(info.get("pose_frame"), "reconstruction_world", "pose_frame")
        _expect(info.get("rotation_representation"), "quaternion_xyzw", "rotation_representation")
        feature_shapes = {image_key: config["image_shape"], **FRAME_FEATURES}
    for key, expected in feature_shapes.items():
        _expect(info["features"][key]["shape"], expected, f"{key} shape")
    _expect(len(episodes), info["total_episodes"], "Episode count")
    _expect(len({episode["episode_index"] for episode in episodes}), len(episodes), "Unique episode count")
    _expect(sum(episode["length"] for episode in episodes), info["total_frames"], "Total frame count")
    if info["fps"] <= 0 or info["chunks_size"] <= 0:
        raise ValueError("fps and chunks_size must be positive")
    if any(episode["length"] <= 0 for episode in episodes):
        raise ValueError("Empty episodes are unsupported")


def _write_json(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() == text:
        return
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(text)
    temporary.replace(path)


def source_checksums(paths, root):
    """Hash only source metadata, Parquet and videos; never write to the source."""
    checksums = {}
    for path in sorted(paths):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        checksums[str(path.relative_to(root))] = digest.hexdigest()
    return checksums


def _source(data_dir, image_key, config):
    root = Path(data_dir).resolve()
    info_path = root / "meta/info.json"
    episodes_path = root / "meta/episodes.jsonl"
    tasks_path = root / "meta/tasks.jsonl"
    info = json.loads(info_path.read_text())
    candidates = [key for key, feature in info["features"].items()
                  if feature["dtype"] == "video"]
    if image_key is None:
        image_key, = candidates
    if image_key not in candidates:
        raise ValueError(f"Unknown video feature: {image_key}")
    episodes = sorted((json.loads(line) for line in episodes_path.read_text().splitlines()
                       if line.strip()), key=lambda item: item["episode_index"])
    _validate_metadata(info, episodes, image_key, config)
    tasks = {json.loads(line)["task_index"] for line in tasks_path.read_text().splitlines()
             if line.strip()}
    paths = [info_path, episodes_path, tasks_path]
    for episode in episodes:
        values = dict(episode_index=episode["episode_index"],
                      episode_chunk=episode["episode_index"] // info["chunks_size"],
                      video_key=image_key)
        paths.extend(root / info[key].format(**values) for key in ("data_path", "video_path"))
    checksums = source_checksums(paths, root)
    fingerprint = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    return root, info, episodes, tasks, image_key, checksums, fingerprint


def episode_paths(root, info, episode_id, image_key):
    values = dict(episode_index=episode_id, episode_chunk=episode_id // info["chunks_size"],
                  video_key=image_key)
    return tuple(root / info[key].format(**values) for key in ("data_path", "video_path"))


def read_episode(root, info, episode, image_key, task_ids, config):
    path, _ = episode_paths(root, info, episode["episode_index"], image_key)
    table = pq.read_table(path)
    length = episode["length"]
    _expect(table.num_rows, length, f"Parquet length: {path}")
    for key, expected in (("frame_index", np.arange(length)),
                          ("episode_index", np.full(length, episode["episode_index"]))):
        if not np.array_equal(table[key].to_numpy(), expected):
            raise ValueError(f"Invalid {key}: {path}")
    if "video_stride" in info:
        stride = info["video_stride"]
        if type(stride) is not int or stride < 1 or "window_action_key" not in config:
            raise ValueError("Invalid fixed-window video stride")
        _expect(info["fps"] * stride, 30, "Source video frame rate")
        _expect(info["features"][image_key]["info"]["video.fps"], 30, "Video metadata")
        _expect((episode["video_frames"] + stride - 1) // stride,
                length + config["window_horizon"], "Sampled video length")
        if not np.array_equal(table["video_frame_index"].to_numpy(), np.arange(length) * stride):
            raise ValueError(f"Invalid video frame indices: {path}")
    times = table["timestamp"].to_numpy()
    if not np.allclose(times, np.arange(length) / info["fps"], **config["timestamp_tolerance"]):
        raise ValueError(f"Invalid frame timestamps: {path}")
    tasks = table["task_index"].to_numpy().astype(np.int64)
    if not set(tasks.tolist()).issubset(task_ids):
        raise ValueError(f"Unknown task_index: {path}")
    if info.get("frame_format") == FRAME_FORMAT:
        return FrameEpisode.from_table(table, episode, info["fps"], tasks, times)
    arrays = {}
    feature_shapes = {"observation.state": config["state_shape"], "action": config["action_shape"]}
    if config["state_shape"] == [0]:
        feature_shapes.pop("observation.state")
    for key, shape in feature_shapes.items():
        values = np.asarray(table[key].to_pylist(), dtype=np.float32)
        _expect(values.shape, (length, *shape), f"{key} shape: {path}")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values for {key}: {path}")
        arrays[key] = values
    actions = arrays["action"]
    if "window_action_key" in config:
        key = config["window_action_key"]
        column = table[key].combine_chunks()
        actions = column.values.values.to_numpy().reshape(length, column.type.list_size, -1)
        _expect(actions.shape, (length, config["window_horizon"], *config["action_shape"]), key)
        if not np.isfinite(actions).all() or not np.array_equal(actions[:, 0], arrays["action"]):
            raise ValueError(f"Invalid window actions: {path}")
    states = arrays.get("observation.state")
    if states is None:
        states = np.empty((length, 0), dtype=np.float32)
    if "window_state_key" in config:
        key = config["window_state_key"]
        column = table[key].combine_chunks()
        history = column.values.values.to_numpy().reshape(length, column.type.list_size, -1)
        _expect(history.shape, (length, config["history_steps"], *config["state_shape"]), key)
        if not np.isfinite(history).all() or not np.array_equal(history[:, -1], states):
            raise ValueError(f"Invalid window states: {path}")
        states = history
    return states, actions, tasks, times


def capture_history_pairs(capture_times, fps):
    """Return (history row, action row) pairs using the executor's camera clock rule."""
    times = np.asarray(capture_times, dtype=np.float64)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("Expected finite, nondecreasing camera capture times")
    if not len(times) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a nonempty episode and positive camera frequency")
    captures, first, groups = np.unique(times, return_index=True, return_inverse=True)
    period = 1 / fps
    target = captures - period
    # Search distinct earlier exposures only. On ties the executor takes the older frame.
    upper = np.minimum(np.searchsorted(captures, target), np.maximum(0, np.arange(len(captures)) - 1))
    lower = np.maximum(0, upper - 1)
    prior = np.where(np.abs(captures[lower] - target) <= np.abs(captures[upper] - target), lower, upper)
    gap = (captures - captures[prior])[groups]
    current = np.flatnonzero((gap >= period / 2) & (gap <= 1.5 * period))
    return np.column_stack((first[prior[groups[current]]], current))


def _valid_frame_cache(path, shape):
    if not path.is_file():
        return False
    try:
        frames = np.load(path, mmap_mode="r", allow_pickle=False)
        return frames.shape == shape and frames.dtype == np.uint8
    except (ValueError, OSError):
        return False


def _cache_video(video_path, output_path, shape, timestamps, config, *, stride=1, video_frames=None):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, filename = tempfile.mkstemp(dir=output_path.parent, suffix=".npy")
    os.close(descriptor)
    temporary = Path(filename)
    frames = None
    try:
        frames = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=shape)
        count = 0
        with av.open(str(video_path)) as container:
            decoded = 0
            for row, frame in enumerate(container.decode(video=0)):
                decoded += 1
                if video_frames is not None:
                    # MP4 retains the original 30 Hz cadence and the action-only tail.
                    if frame.time is None or not np.isclose(frame.time, row / 30, **config["timestamp_tolerance"]):
                        raise ValueError(f"Invalid source timestamps: {video_path}, frame {row}")
                    if row % stride or count == shape[0]:
                        continue
                if count >= shape[0]:
                    raise ValueError(f"Video has more frames than Parquet: {video_path}")
                if frame.time is None or not np.isclose(frame.time, timestamps[count], **config["timestamp_tolerance"]):
                    raise ValueError(f"Video/Parquet timestamp mismatch: {video_path}, frame {count}")
                rgb = frame.to_ndarray(format="rgb24")
                _expect(rgb.shape, tuple(config["image_shape"]), f"Video dimensions: {video_path}")
                frames[count] = rgb
                count += 1
            if video_frames is not None:
                _expect(decoded, video_frames, f"Source frame count: {video_path}")
        if count != shape[0]:
            raise ValueError(f"Video has fewer frames than Parquet: {video_path}")
        frames.flush()
        del frames
        frames = None
        temporary.replace(output_path)
    finally:
        del frames
        temporary.unlink(missing_ok=True)


def prepare_lerobot_v21(data_dir, cache_dir=DEFAULT_CACHE, *, image_key=None,
                       split_seed=42, train_ratio=0.9, show_progress=False, reader=None, chunk_size=None):
    """Prepare shared RGB caches, an episode split and unpadded training-only stats."""
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between zero and one")
    config = load_reader_config(reader)
    root, info, episodes, task_ids, image_key, checksums, fingerprint = _source(data_dir, image_key, config)
    cut = int(len(episodes) * train_ratio)
    dynamic = config.get("frame_format") == FRAME_FORMAT
    steps = config["history_steps"]
    if dynamic:
        split = frame_split(episodes, chunk_size, steps)
        split["source_fingerprint"] = fingerprint
    elif cut == 0 or cut == len(episodes):
        raise ValueError("Both training and validation must contain episodes")
    cache = Path(cache_dir).resolve()
    if cache == root or root in cache.parents:
        raise ValueError("Place the cache outside the read-only source dataset")
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest_path = cache / "manifest.json"
        previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        if previous and (previous["source_fingerprint"] != fingerprint or previous["image_key"] != image_key):
            raise ValueError("Cache belongs to different or modified source data; use a fresh cache_dir")
        labels = {}
        for episode in tqdm(episodes, desc="Prepare RGB episodes", disable=not show_progress):
            index = episode["episode_index"]
            labels[index] = read_episode(root, info, episode, image_key, task_ids, config)
            _, video = episode_paths(root, info, index, image_key)
            shape = (episode["length"], *config["image_shape"])
            output = cache / "frames" / f"episode_{index:06d}.npy"
            if not previous or not _valid_frame_cache(output, shape):
                times = labels[index].timestamps if dynamic else labels[index][3]
                _cache_video(video, output, shape, times, config, stride=info.get("video_stride", 1),
                             video_frames=episode["video_frames"] if "video_stride" in info else None)
        if source_checksums([root / name for name in checksums], root) != checksums:
            raise RuntimeError("Source data changed while preparing the cache")
        manifest = dict(schema_version=1, source_root=str(root), source_fingerprint=fingerprint,
                        source_checksums=checksums, image_key=image_key, fps=info["fps"],
                        image_shape=info["features"][image_key]["shape"],
                        total_episodes=len(episodes), total_frames=info["total_frames"])
        _write_json(manifest_path, manifest)
        if dynamic:
            partition = cache / "splits" / "source-episodes" / f"h-{chunk_size}"
            stats_file = partition / "stats.json"
            stats = json.loads(stats_file.read_text()) if stats_file.is_file() else {}
            if (stats.get("source_fingerprint") != fingerprint or stats.get("chunk_size") != chunk_size
                    or stats.get("std_ddof") != config["std_ddof"] or stats.get("std_epsilon") != config["std_epsilon"]):
                stats = frame_statistics(labels, split, chunk_size, config)
        else:
            ids = [episode["episode_index"] for episode in episodes]
            if "window_action_key" in config:
                train_ids, val_ids = ([e["episode_index"] for e in episodes if e["split"] == part]
                                      for part in ("train", "val"))
                if not train_ids or not val_ids or sorted(train_ids + val_ids) != ids:
                    raise ValueError("Incomplete source episode split")
            else:
                random.Random(split_seed).shuffle(ids)
                train_ids, val_ids = sorted(ids[:cut]), sorted(ids[cut:])
            split = dict(source_fingerprint=fingerprint, split_seed=split_seed, train_ratio=train_ratio,
                         train_episode_indices=train_ids, val_episode_indices=val_ids,
                         train_frames=sum(len(labels[index][0]) for index in train_ids),
                         val_frames=sum(len(labels[index][0]) for index in val_ids))
            stats = dict(source_fingerprint=fingerprint, training_episode_indices=train_ids,
                         num_frames=split["train_frames"], std_ddof=config["std_ddof"],
                         std_epsilon=config["std_epsilon"])
            for name, column in (("observation", 0), ("action", 1)):
                # Only rows with a complete observation history are training anchors.
                skip = steps - 1 if "window_action_key" in config else 0
                if name == "observation" and config["state_shape"] == [0]:
                    for suffix in ("mean", "std", "min", "max"):
                        stats[f"{name}_{suffix}"] = []
                    continue
                values = np.concatenate([labels[index][column][skip:] for index in train_ids]).astype(np.float64)
                values = values.reshape(-1, values.shape[-1])
                for suffix, result in (("mean", values.mean(0)), ("std", values.std(0, ddof=config["std_ddof"])),
                                       ("min", values.min(0)), ("max", values.max(0))):
                    stats[f"{name}_{suffix}"] = result.tolist()
            partition_name = f"seed-{split_seed}-train-{train_ratio:g}"
            if "window_action_key" in config:
                split.pop("split_seed")
                split.pop("train_ratio")
                split["source"] = "meta/episodes.jsonl"
                split["train_windows"] = split["train_frames"] - (steps - 1) * len(train_ids)
                split["val_windows"] = split["val_frames"] - (steps - 1) * len(val_ids)
                partition_name = "source-episodes"
            partition = cache / "splits" / partition_name
        _write_json(partition / "split.json", split)
        _write_json(partition / "stats.json", stats)
    return dict(manifest=manifest, split=split, stats=stats, cache_dir=str(cache),
                split_path=str(partition / "split.json"), stats_path=str(partition / "stats.json"))


class LeRobotV21Dataset(Dataset):
    """Return the existing eight-field tuple; unavailable modalities are empty tensors.

    With a transform, image preprocessing is delegated to the training entrypoint.
    Without one, images are CHW float32 in [0, 1] at their original resolution.
    The mask is True for real action steps and False for repeated tail padding.
    """

    def __init__(self, data_dir, train=True, transform=None, *, cache_dir=DEFAULT_CACHE,
                 image_key=None, split_seed=42, train_ratio=0.9, chunk_size=32,
                 norm_type="mean_std", reader=None):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if norm_type not in ("mean_std", "min_max"):
            raise ValueError("norm_type must be mean_std or min_max")
        self.reader = load_reader_config(reader)
        self.dynamic = self.reader.get("frame_format") == FRAME_FORMAT
        self.windowed = self.dynamic or "window_action_key" in self.reader
        self.steps = self.reader["history_steps"] if self.windowed else 1
        if "window_action_key" in self.reader and chunk_size != self.reader["window_horizon"]:
            raise ValueError("Prediction length must match the saved action chunks")
        self.prepared = prepare_lerobot_v21(data_dir, cache_dir, image_key=image_key,
                                           split_seed=split_seed, train_ratio=train_ratio, reader=self.reader, chunk_size=chunk_size)
        root, info, episodes, task_ids, image_key, _, _ = _source(data_dir, image_key, self.reader)
        self.episode_indices = self.prepared["split"]["train_episode_indices" if train else "val_episode_indices"]
        self.cache_dir = Path(self.prepared["cache_dir"])
        self.transform = transform
        self.chunksize = chunk_size
        self.labels = {}
        self.capture_pairs = {}
        self._ends = []
        total = 0
        episode_map = {episode["episode_index"]: episode for episode in episodes}
        for index in self.episode_indices:
            episode = episode_map[index]
            labels = read_episode(root, info, episode, image_key, task_ids, self.reader)
            self.labels[index] = labels if self.dynamic else labels[:3]
            count = window_count(episode["length"], chunk_size if self.dynamic else 0, self.steps)
            if "history_capture_hz" in self.reader:
                if not self.windowed:
                    raise ValueError("Camera history requires precomputed action windows")
                path, _ = episode_paths(root, info, index, image_key)
                captures = pq.read_table(path, columns=["capture_time_s"])["capture_time_s"].to_numpy()
                pairs = capture_history_pairs(captures, self.reader["history_capture_hz"])
                self.capture_pairs[index] = pairs
                count = len(pairs)
            total += count
            self._ends.append(total)
        self._ends = np.asarray(self._ends)
        stats = self.prepared["stats"]
        epsilon = self.reader["std_epsilon"]
        self.obs_mean = torch.tensor(stats["observation_mean"], dtype=torch.float32)
        self.obs_std = torch.tensor(stats["observation_std"], dtype=torch.float32).clamp_min(epsilon)
        self.action_mean = torch.tensor(stats["action_mean"], dtype=torch.float32)
        self.action_std = torch.tensor(stats["action_std"], dtype=torch.float32).clamp_min(epsilon)
        self.norm_type = norm_type
        if norm_type == "min_max":
            self.obs_mean = torch.tensor(stats["observation_min"], dtype=torch.float32)
            self.obs_std = (torch.tensor(stats["observation_max"], dtype=torch.float32) - self.obs_mean).clamp_min(epsilon)
            self.action_mean = torch.tensor(stats["action_min"], dtype=torch.float32)
            self.action_std = (torch.tensor(stats["action_max"], dtype=torch.float32) - self.action_mean).clamp_min(epsilon)
        self._frames = OrderedDict()
        self._pid = os.getpid()

    def __len__(self):
        return int(self._ends[-1])

    def locate(self, index):
        episode, _, frame = self.locate_pair(index)
        return episode, frame

    def locate_pair(self, index):
        """Map a dataset window to its episode, history row and action-start row."""
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        position = int(np.searchsorted(self._ends, index, side="right"))
        start = int(self._ends[position - 1]) if position else 0
        episode = self.episode_indices[position]
        offset = index - start
        if self.capture_pairs:
            history, frame = self.capture_pairs[episode][offset]
            return episode, int(history), int(frame)
        frame = offset + self.steps - 1
        return episode, offset, frame

    def _video(self, episode_id):
        if self._pid != os.getpid():
            self._frames = OrderedDict()
            self._pid = os.getpid()
        if episode_id not in self._frames:
            self._frames[episode_id] = np.load(self.cache_dir / "frames" / f"episode_{episode_id:06d}.npy",
                                              mmap_mode="r", allow_pickle=False)
            if len(self._frames) > self.reader["max_cached_episodes"]:
                self._frames.popitem(last=False)
        self._frames.move_to_end(episode_id)
        return self._frames[episode_id]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_frames"] = OrderedDict()
        return state

    def __getitem__(self, index):
        episode_id, history, frame = self.locate_pair(index)
        def image_at(row):
            rgb = np.array(self._video(episode_id)[row], copy=True)
            if self.transform is not None:
                return self.transform(Image.fromarray(rgb))
            return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)

        labels = self.labels[episode_id]
        empty = torch.empty(0, dtype=torch.float32)
        if self.windowed:
            # Replay the same random augmentation on all preceding exposures.
            prior = []
            rows = [history, frame] if self.capture_pairs else range(history, frame + 1)
            for row in rows[:-1]:
                with torch.random.fork_rng(devices=[]):
                    prior.append(image_at(row))
            image = image_at(frame)
            if self.dynamic:
                state_rows, action_rows = labels.windows(frame, self.chunksize, self.steps)
                tasks = labels.tasks
            else:
                states, actions, tasks = labels
                state_rows = states[frame].copy() if "window_state_key" in self.reader else states[list(rows)]
                action_rows = actions[frame].copy()
            state = (torch.from_numpy(state_rows) - self.obs_mean) / self.obs_std
            action = (torch.from_numpy(action_rows) - self.action_mean) / self.action_std
            mask = torch.ones(self.chunksize, dtype=torch.bool)
            if self.steps == 1:
                first, second = image, empty.clone()
            else:
                first, second = (prior[0] if self.steps == 2 else torch.stack(prior)), image
            return first, second, empty, empty.clone(), state.flatten(), action, mask, torch.tensor(tasks[frame])
        states, actions, tasks = labels
        image = image_at(frame)
        state = torch.from_numpy(states[frame].copy())
        valid = min(self.chunksize, len(actions) - frame)
        positions = np.minimum(np.arange(frame, frame + self.chunksize), len(actions) - 1)
        action = torch.from_numpy(actions[positions].copy())
        state = (state - self.obs_mean) / self.obs_std
        action = (action - self.action_mean) / self.action_std
        mask = torch.arange(self.chunksize) < valid
        return image, empty, empty.clone(), empty.clone(), state, action, mask, torch.tensor(tasks[frame], dtype=torch.long)
