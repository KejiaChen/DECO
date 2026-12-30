"""Export exposure-aligned absolute fingertip poses and wrist frames from X3 audio states."""
import argparse
import csv
import hashlib
import json
import tempfile
import tomllib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from scipy.spatial.transform import Rotation
from specialist_dataset import schema
from specialist_dataset.read import Recording

from export_fr3_datasets import (
    DATA, DEFAULT_DEPLOYMENT, SIZE, VIDEO, VIDEO_KEY, encode_video,
    read_tcp_transform, sample_tcp,
)
from export_fr3_ee_relative import arrow_vectors
from trial_selection import read_exclusions

WORKSPACE = Path(__file__).resolve().parents[2]
LAYOUT = WORKSPACE / "specialist_sim/src/specialist_sim/configs/fr3_omega.toml"
TEMPLATE = WORKSPACE / "DECO/config/fr3_ee_relative_original.yaml"
FPS = 30


def mount_pose(values):
    # The simulation layout stores xyz + wxyz; the deployment YAML uses xyzw.
    values = np.asarray(values, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all() or not np.isclose(np.linalg.norm(values[3:]), 1):
        raise ValueError("Expected a finite xyz + unit wxyz tool-mount pose")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(values[[4, 5, 6, 3]]).as_matrix()
    matrix[:3, 3] = values[:3]
    return matrix


def exposure_segments(times, bounds):
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid wrist exposure timestamps")
    rows = np.flatnonzero((times >= bounds[0]) & (times <= bounds[1]))
    gaps = np.flatnonzero(np.abs(np.diff(times[rows]) - 1 / FPS) > 0.5 / FPS) + 1
    return [part for part in np.split(rows, gaps) if len(part)]


def episode_table(tcp, captures, image_rows, index, first_frame, trial, segment_index):
    # sample_tcp returns the first two rotation matrix columns.
    first, second = tcp[:, 3:6], tcp[:, 6:9]
    rotation = np.stack((first, second, np.cross(first, second)), axis=-1)
    ticks = np.arange(len(tcp), dtype=np.int64)
    return pa.table({
        "trial": [trial] * len(tcp), "segment_index": np.full(len(tcp), segment_index),
        "episode_index": np.full(len(tcp), index), "frame_index": ticks, "index": first_frame + ticks,
        "task_index": np.zeros(len(tcp), dtype=np.int64), "timestamp": ticks.astype(np.float32) / FPS,
        "source_image_row": image_rows, "capture_time_s": captures,
        "tcp_position_m": arrow_vectors(tcp[:, :3]),
        "tcp_quaternion_xyzw": arrow_vectors(Rotation.from_matrix(rotation).as_quat()),
        "gripper_opening_normalized": tcp[:, 9],
    })


def features(table):
    result = {}
    for field in table.schema:
        dtype, shape = field.type, []
        while pa.types.is_fixed_size_list(dtype):
            shape.append(dtype.list_size)
            dtype = dtype.value_type
        name = "string" if pa.types.is_string(dtype) else np.dtype(dtype.to_pandas_dtype()).name
        result[field.name] = dict(dtype=name, shape=shape or [1], names=None)
    result[VIDEO_KEY] = dict(dtype="video", shape=[SIZE, SIZE, 3], names=["height", "width", "channels"],
                             info={"video.fps": FPS, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                                   "video.is_depth_map": False, "video.has_audio": False})
    return result


def export(report, destination, task, layout=LAYOUT, deployment=DEFAULT_DEPLOYMENT):
    """Publish a unique batch directory only after metadata, videos and labels agree."""
    parameters = dict(line.split("=", 1) for line in report.with_name("parameters.txt").read_text().splitlines() if "=" in line)
    reference_anchor = int(parameters["anchor_ids"].split(",")[0])
    if destination.exists():
        raise FileExistsError(f"Choose a new export directory: {destination}")
    with layout.open("rb") as stream:
        mount = tomllib.load(stream)["layout"]
    calibration, flange_tcp = read_tcp_transform(deployment)
    flange_tag = mount_pose(mount["attachment_from_gripper_base"]) @ mount_pose(mount["gripper_base_from_tag"])
    tag_tcp = np.linalg.solve(flange_tag, flange_tcp)
    with report.open(newline="") as stream:
        trials = list(csv.DictReader(stream))
    excluded = read_exclusions(Path(parameters["dataset"]))
    skipped = {r["trial"]: "excluded after processing" for r in trials if r["trial"] in excluded}
    trials = [r for r in trials if r["trial"] not in excluded]
    if not trials:
        raise ValueError("No trials remain for X3 dataset export")
    if any(row["state_boundary"] != "audio" for row in trials):
        raise ValueError("Expected a reconstruction report for audio-window states")
    # Order by a task/trial hash so the validation tail is independent of recording order.
    trials.sort(key=lambda r: hashlib.sha256(f"{task}:{r['trial']}".encode()).digest())
    destination.parent.mkdir(parents=True, exist_ok=True)
    episodes, frame_count = [], 0
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        batch = Path(tmp) / "batch"
        root = batch / "tcp_frames"
        meta = root / "meta"
        meta.mkdir(parents=True)
        for row in trials:
            trial = row["trial"]
            if row["state_status"] not in {"built", "reused"}:
                skipped[trial] = f"{row['reconstruction']}, {row['state_status']}"
                continue
            bounds = np.array([float(row["state_start_s"]), float(row["state_end_s"])])
            with Recording(Path(row["state_rrd"])) as recording:
                entity = schema.state_image("right")
                images = recording.series("/" + entity)
                image_times = recording.seconds(images.filter(images[schema.selector(entity, "EncodedImage:blob")].is_valid()))
                del images
                segments = exposure_segments(image_times, bounds)
                if not segments:
                    skipped[trial] = "no wrist exposure inside the audio interval"
                for segment_index, segment in enumerate(segments):
                    times = image_times[segment]
                    tcp = sample_tcp(recording, times, np.eye(4), tag_tcp, bounds)
                    if not np.isfinite(tcp).all():
                        raise ValueError(f"Nonfinite fingertip state in trial {trial}")
                    index = len(episodes)
                    table = episode_table(tcp, times, segment, index, frame_count, trial, segment_index)
                    fmt = dict(episode_index=index, episode_chunk=index // 1000, video_key=VIDEO_KEY)
                    path = root / DATA.format(**fmt)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(table, path)
                    encode_video(root / VIDEO.format(**fmt), recording, segment, image_times)
                    episodes.append(dict(episode_index=index, trial=trial, tasks=[task], length=len(table),
                                         segment_index=segment_index, state_rrd=row["state_rrd"]))
                    frame_count += len(table)
        if not episodes:
            raise ValueError(f"No valid wrist exposures in {report}: {skipped}")

        used = list(dict.fromkeys(ep["trial"] for ep in episodes))
        nval = max(1, round(len(used) * 0.1)) if len(used) > 1 else 0
        validation = set(used[len(used)-nval:])
        for ep in episodes:
            ep["split"] = "val" if ep["trial"] in validation else "train"
        cut = sum(ep["split"] == "train" for ep in episodes)
        info = dict(codebase_version="v2.1", robot_type="fr3", fps=FPS, chunks_size=1000,
                    total_episodes=len(episodes), total_frames=frame_count, total_videos=len(episodes),
                    total_chunks=(len(episodes)+999)//1000, total_tasks=1,
                    splits={"train": f"0:{cut}", "val": f"{cut}:{len(episodes)}"},
                    data_path=DATA, video_path=VIDEO, features=features(table), source_speed=1.0,
                    control_point="fingertip_tcp", frame_format="x3_tcp_frames_v1",
                    pose_frame="reconstruction_world", reference_anchor_id=reference_anchor,
                    rotation_representation="quaternion_xyzw",
                    acceptance="x3_audio_reconstruction", source_report=str(report.resolve()), skipped_trials=skipped,
                    flange_to_tcp_xyz_xyzw=calibration.tolist(), tag_from_tcp=tag_tcp.tolist(),
                    calibration_source=str(deployment), mount_layout=str(layout))
        (meta/"info.json").write_text(json.dumps(info, indent=2)+"\n")
        (meta/"episodes.jsonl").write_text("".join(json.dumps(ep)+"\n" for ep in episodes))
        (meta/"tasks.jsonl").write_text(json.dumps(dict(task_index=0, task=task))+"\n")
        cfg = yaml.safe_load(TEMPLATE.read_text())
        del cfg["data"]["chunk_size"]
        reader = cfg["data"]["reader"]
        for key in ("window_state_key", "window_action_key", "window_horizon", "action_representation"):
            del reader[key]
        reader.update(frame_format=info["frame_format"], acceptance=info["acceptance"])
        cfg["data"]["cache_dir"] = str(destination.resolve() / "deco_cache")
        (batch/"x3_tcp_frames.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        batch.rename(destination)

    print(f"DECO dataset: {destination/'tcp_frames'} ({len(used)} trials, {len(episodes)} segments, {frame_count} frames)")
    print(f"DECO config: {destination/'x3_tcp_frames.yaml'}")
    if skipped:
        print(f"Skipped trials: {skipped}")
    if not validation:
        print("Only one usable trial; include another trial for an independent DECO validation split.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("task")
    args = parser.parse_args()
    export(args.report, args.destination, args.task)
