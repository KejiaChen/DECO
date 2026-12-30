"""Export accepted FR3 windows for DECO using fingertip TCP deltas in the base frame."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from scipy.spatial.transform import Rotation, Slerp
from trial_selection import acceptance_exclusions
from specialist_dataset import schema
from specialist_dataset.read import Recording


VIDEO_KEY = "observation.images.wrist"
DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
SIZE = 128
HORIZON = 16
DEFAULT_DEPLOYMENT = Path.home() / "franka_control/franka_umi/config/deployment.yaml"


def read_tcp_transform(config):
    values = np.asarray(yaml.safe_load(config.read_text())["hardware"]["flange_to_tcp"], dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all() or not np.isclose(np.linalg.norm(values[3:]), 1):
        raise ValueError(f"Expected a calibrated xyz + unit xyzw transform in {config}")
    transform = np.eye(4)
    transform[:3, 3] = values[:3]
    transform[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
    return values, transform


def tcp_observations(recording, ref, flange_tcp, captures):
    """Evaluate the reconstructed tag pose and opening on the camera's source clock."""
    return sample_tcp(recording, captures, np.linalg.inv(ref["world_base"]),
                      np.linalg.inv(ref["flange_tag"]) @ flange_tcp,
                      ref.get("pose_time_bounds", ref["source_t"][[0, -1]]))


def sample_tcp(recording, captures, output_from_world, tag_from_tcp, pose_time_bounds):
    """Interpolate the tag before applying the fixed tool offset at each exposure."""
    pose = schema.state_pose("right")
    times, xyz = recording.values(pose, schema.POSE_TRANSLATION, 3)
    rotation_times, xyzw = recording.values(pose, schema.POSE_QUATERNION, 4)
    opening = schema.state_opening("right")
    opening_times, width = recording.values(opening, schema.SCALARS, 1)
    np.testing.assert_array_equal(times, rotation_times)
    np.testing.assert_array_equal(times, opening_times)
    np.testing.assert_allclose(times[[0, -1]], pose_time_bounds, rtol=0, atol=1e-9)
    if opening + "_rad" not in recording.entity_paths():
        width = np.clip((width + 0.1518) / 0.8499, 0, 1)
    if not np.all((width >= 0) & (width <= 1)):
        raise ValueError("Invalid normalized gripper width")
    world_tag = np.tile(np.eye(4), (len(captures), 1, 1))
    world_tag[:, :3, 3] = np.column_stack([np.interp(captures, times, axis) for axis in xyz.T])
    world_tag[:, :3, :3] = Slerp(times, Rotation.from_quat(xyzw))(captures).as_matrix()
    tcp = output_from_world @ world_tag @ tag_from_tcp
    return np.column_stack((tcp[:, :3, 3], tcp[:, :3, 0], tcp[:, :3, 1],
                            np.interp(captures, times, width[:, 0])))


def encode_video(path, recording, image_rows, image_times, *, width=SIZE, height=SIZE):
    path.parent.mkdir(parents=True, exist_ok=True)
    entity = schema.state_image("right")
    key = schema.selector(entity, "EncodedImage:blob")
    table = recording.series("/" + entity)
    table = table.filter(table[key].is_valid())
    np.testing.assert_array_equal(recording.seconds(table), image_times)
    blobs = table[key].combine_chunks()
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "15", "preset": "veryfast"}
        previous = -1
        for row in image_rows:
            if row != previous:
                raw = blobs[int(row)].values[0].values.to_numpy()
                bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape[0] != bgr.shape[1]:
                    raise ValueError(f"Invalid wrist image at row {row}")
                bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
                previous = row
            for packet in stream.encode(av.VideoFrame.from_ndarray(bgr, format="bgr24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def tcp_action_chunks(ref, flange_tcp, ticks):
    flange_rot = Rotation.from_quat(ref["xyzw"])
    p = ref["xyz"] + flange_rot.apply(flange_tcp[:3, 3])
    rot = flange_rot * Rotation.from_matrix(flange_tcp[:3, :3])
    step = np.column_stack((np.diff(p, axis=0), (rot[1:] * rot[:-1].inv()).as_rotvec(), ref["width"][1:]))
    idx = ticks[:, None] + np.arange(HORIZON)
    chunk = step[idx].astype(np.float32)
    decoded = p[ticks, None] + chunk[:, :, :3].cumsum(axis=1, dtype=np.float64)
    np.testing.assert_allclose(decoded, p[idx + 1], atol=1e-6, rtol=0)
    orientation = rot[ticks]
    for j in range(HORIZON):
        orientation = Rotation.from_rotvec(chunk[:, j, 3:6]) * orientation
        assert np.max((orientation.inv() * rot[idx[:, j] + 1]).magnitude()) < 2e-6
    np.testing.assert_allclose(chunk[..., 6], ref["width"][idx + 1], atol=1e-7)
    return chunk


def export(run, root, config):
    settings_path = run / "settings.json"
    settings = (json.loads(settings_path.read_text()) if settings_path.is_file()
                else {"source_speed": 0.25, "acceptance": "ik_and_rcs"})
    original = settings["source_speed"] == 1.0
    calibration, flange_tcp = read_tcp_transform(config)
    if "flange_to_tcp_xyz_xyzw" in settings:
        np.testing.assert_allclose(calibration, settings["flange_to_tcp_xyz_xyzw"], atol=1e-10, rtol=0)
    with (run / "summary.csv").open() as f:
        excluded = acceptance_exclusions(run)
        results = [r for r in csv.DictReader(f) if r["trial"] not in excluded]
    if any(row["status"] == "error" for row in results):
        raise ValueError("Resolve acceptance errors before exporting")
    accepted = []
    for row in results:
        if row["status"] == "accepted":
            d = run / f"trial_{row['trial']}"
            split = json.loads((d / "training_summary.json").read_text())["split"]
            accepted.append((split, row["trial"], d))
    if not accepted:
        raise ValueError("No eligible trials remain for dataset export")
    meta_dir = root / "meta"
    meta_dir.mkdir(parents=True)
    episodes, offset = [], 0
    for split, trial, d in sorted(accepted):
        meta = json.loads((d / "input.json").read_text())
        with (d / "windows.csv").open() as f:
            windows = list(csv.DictReader(f))
        starts = np.array([int(w["action_start"]) for w in windows])
        assert all(int(w["obs_start"]) == k-1 and int(w["action_stop"]) == k+HORIZON
                   and w["split"] == split for k, w in zip(starts, windows, strict=True))
        idx = len(episodes)
        fmt = dict(episode_chunk=idx//1000, episode_index=idx, video_key=VIDEO_KEY)
        with np.load(d / "reference.npz") as ref:
            # A leading image can predate the first available reconstructed pose.
            # Only train on windows with both capture-time observations in range.
            rows = ref["image_row"]
            assert (rows[starts-1] >= 0).all() and (rows[starts] >= 0).all()
            times = ref["source_t"]
            image_times = ref["image_t"]
            starts = starts[(image_times[rows[starts-1]] >= times[0]) & (image_times[rows[starts]] <= times[-1])]
            if not len(starts):
                continue
            np.testing.assert_array_equal(starts, np.arange(starts[0], starts[-1]+1))
            ticks = np.arange(starts[0]-1, starts[-1]+1)
            images = rows[ticks]
            captures = image_times[images]
            targets = times[ticks]
            if original:
                np.testing.assert_array_equal(images, np.arange(images[0], images[0] + len(ticks)))
                np.testing.assert_array_equal(captures, targets)
            chunk = tcp_action_chunks(ref, flange_tcp, ticks)
            with Recording(Path(meta["state"])) as recording:
                states = tcp_observations(recording, ref, flange_tcp, captures)
                if original:
                    # Check every horizon endpoint, including the 16 future poses beyond the last input.
                    all_ticks = np.arange(ticks[0], ticks[-1] + HORIZON + 1)
                    state_sequence = tcp_observations(recording, ref, flange_tcp, times[all_ticks])
                    rotations = Rotation.from_matrix(np.stack((state_sequence[:, 3:6], state_sequence[:, 6:9],
                        np.cross(state_sequence[:, 3:6], state_sequence[:, 6:9])), axis=-1))
                    steps = np.column_stack((np.diff(state_sequence[:, :3], axis=0),
                        (rotations[1:] * rotations[:-1].inv()).as_rotvec(), state_sequence[1:, 9]))
                    np.testing.assert_allclose(chunk, steps[np.arange(len(ticks))[:, None] + np.arange(HORIZON)],
                                               rtol=0, atol=2e-6)
                encode_video(root / VIDEO.format(**fmt), recording, images, image_times)
        n = len(ticks)
        table = pa.table({
            "episode_index": np.full(n, idx), "frame_index": np.arange(n),
            "index": offset + np.arange(n), "task_index": np.zeros(n, dtype=np.int64),
            "timestamp": np.arange(n, dtype=np.float32)/30, "source_tick": ticks,
            **({"source_image_row": images} if original else {}),
            "capture_time_s": captures, "source_target_time_s": targets,
            "observation.state": pa.FixedSizeListArray.from_arrays(states.astype("float32").ravel(), 10),
            "action": pa.FixedSizeListArray.from_arrays(chunk[:, 0].ravel(), 7),
            "action.chunk": pa.FixedSizeListArray.from_arrays(pa.FixedSizeListArray.from_arrays(chunk.ravel(), 7), HORIZON),
        })
        path = root / DATA.format(**fmt)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        episodes.append(dict(episode_index=idx, tasks=["pick_and_place"], length=n, trial=trial,
                             split=split, windows=n-1, unbracketed_windows=len(windows)-(n-1)))
        offset += n
        print(trial, n-1, flush=True)
    assert all(e["split"] in {"train", "val"} for e in episodes)
    cut = sum(e["split"] == "train" for e in episodes)
    features = {key: dict(dtype="int64", shape=[1], names=None)
                for key in ("episode_index", "frame_index", "index", "task_index", "source_tick")}
    if original:
        features["source_image_row"] = dict(dtype="int64", shape=[1], names=None)
    for key in ("capture_time_s", "source_target_time_s"):
        features[key] = dict(dtype="float64", shape=[1], names=None)
    for key, shape in (("timestamp", [1]), ("action", [7]), ("action.chunk", [HORIZON,7]), ("observation.state", [10])):
        features[key] = dict(dtype="float32", shape=shape, names=None)
    features[VIDEO_KEY] = dict(dtype="video", shape=[SIZE,SIZE,3], names=["height","width","channels"],
                               info={"video.fps":30, "video.codec":"h264", "video.pix_fmt":"yuv420p",
                                     "video.is_depth_map":False, "has_audio":False})
    info = dict(codebase_version="v2.1", robot_type="fr3", fps=30, chunks_size=1000,
                total_episodes=len(episodes), total_frames=offset, total_videos=len(episodes),
                total_chunks=(len(episodes)+999)//1000, total_tasks=1, splits={"train":f"0:{cut}","val":f"{cut}:{len(episodes)}"},
                data_path=DATA, video_path=VIDEO, features=features, action_representation="base_delta",
                control_point="fingertip_tcp", flange_to_tcp_xyz_xyzw=calibration.tolist(), calibration_source=str(config.resolve()),
                source_acceptance=str(run), history_steps=2, prediction_steps=HORIZON,
                observation_state="reconstructed fingertip TCP xyz in FR3 base, rotation columns 0 and 1, normalized width at source image capture",
                action_definition="successive TCP targets in FR3 base: dp (m), left rotvec (rad), next normalized width",
                split_field="meta/episodes.jsonl:split", source_speed=settings["source_speed"], acceptance=settings["acceptance"])
    if original:
        info["ik_substeps_per_action"] = settings.get("ik_substeps", 1)
        info["observation_history"] = "previous and current consecutive original camera exposures"
    (meta_dir/"info.json").write_text(json.dumps(info, indent=2)+"\n")
    (meta_dir/"episodes.jsonl").write_text("".join(json.dumps(e)+"\n" for e in episodes))
    (meta_dir/"tasks.jsonl").write_text(json.dumps(dict(task_index=0, task="pick_and_place"))+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path, help="parent dataset directory; contains base_delta/")
    parser.add_argument("--deployment-config", type=Path, default=DEFAULT_DEPLOYMENT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        dataset = Path(staging)/"dataset"
        export(args.run.resolve(strict=True), dataset/"base_delta", args.deployment_config)
        dataset.rename(args.output)
