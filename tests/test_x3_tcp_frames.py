"""Run from DECO with .venv/bin/python -m unittest discover -s tests."""
import unittest

import numpy as np
import pyarrow as pa
from scipy.spatial.transform import Rotation

from x3_tcp_frames import FrameEpisode, frame_split, frame_statistics, window_count


def trajectory(length, trial, segment):
    tick = np.arange(length)
    times = tick / 30
    pos = np.column_stack((tick, 2 * tick, -tick)) * 0.01
    quat = Rotation.from_euler("zy", np.column_stack((tick * 13, tick * 7)), degrees=True).as_quat()
    table = pa.table({"trial": [trial] * length, "segment_index": [segment] * length,
                      "capture_time_s": times, "source_image_row": tick + 100,
                      "tcp_position_m": pos.tolist(), "tcp_quaternion_xyzw": quat.tolist(),
                      "gripper_opening_normalized": tick / length})
    ep = {"trial": trial, "segment_index": segment, "episode_index": segment}
    return table, ep, np.zeros(length, dtype=np.int64), times


class FrameWindowTests(unittest.TestCase):
    def test_relative_rotation_and_last_target(self):
        table, ep, tasks, times = trajectory(5, "004", 0)
        poses = FrameEpisode.from_table(table, ep, 30, tasks, times)
        for horizon in (1, 3):
            count = window_count(len(times), horizon)
            self.assertEqual(count, 4 - horizon)
            states, actions = poses.windows(count, horizon)
            np.testing.assert_array_equal(states[1, :9], [0, 0, 0, 1, 0, 0, 0, 1, 0])
            np.testing.assert_allclose(states[:, 9], poses.width[[count - 1, count]])
            for offset, target in ((-1, states[0]), (1, actions[0]), (horizon, actions[-1])):
                rot = poses.rotation[count]
                np.testing.assert_allclose(rot @ target[:3] + poses.position[count],
                                           poses.position[count + offset], atol=1e-8)
                a, b = target[3:6], target[6:9]
                np.testing.assert_allclose(rot @ np.stack((a, b, np.cross(a, b))),
                                           poses.rotation[count + offset], atol=2e-7)
                self.assertAlmostEqual(target[-1], poses.width[count + offset])
        self.assertEqual(window_count(5, 4), 0)

    def test_short_segments_and_trial_split(self):
        episodes = [dict(trial="004", length=2, episode_index=0, split="train"),
                    dict(trial="004", length=3, episode_index=1, split="train"),
                    dict(trial="005", length=5, episode_index=2, split="val")]
        split = frame_split(episodes, 1)
        self.assertEqual((split["train_windows"], split["val_windows"]), (1, 3))
        with self.assertRaisesRegex(ValueError, "train for H=2; longest segment has 3"):
            frame_split(episodes, 2)
        episodes[0]["split"] = "val"
        with self.assertRaisesRegex(ValueError, "trial 004"):
            frame_split(episodes, 1)

    def test_discontinuous_exposures(self):
        table, ep, tasks, times = trajectory(4, "004", 0)
        for key, values in (("capture_time_s", [0, 1/30, 3/30, 4/30]), ("source_image_row", [0, 1, 5, 6])):
            broken = table.set_column(table.schema.get_field_index(key), key, [pa.array(values)])
            with self.assertRaisesRegex(ValueError, "Discontinuous"):
                FrameEpisode.from_table(broken, ep, 30, tasks, times)

    def test_statistics_weight_each_training_window(self):
        labels, episodes = {}, []
        for i, length in enumerate((4, 9, 7)):
            trial = "004" if i < 2 else "005"
            table, ep, tasks, times = trajectory(length, trial, i)
            labels[i] = FrameEpisode.from_table(table, ep, 30, tasks, times)
            episodes.append(dict(ep, length=length, split="train" if i < 2 else "val"))
        split = frame_split(episodes, 2)
        split["source_fingerprint"] = "test"
        stats = frame_statistics(labels, split, 2, {"std_ddof": 0, "std_epsilon": 1e-8})
        samples = [labels[i].windows(t, 2) for i in (0, 1) for t in range(1, len(labels[i].tasks) - 2)]
        for name, values in zip(("observation", "action"), zip(*samples)):
            values = np.concatenate(values).astype(np.float64)
            for key, expected in (("mean", values.mean(0)), ("std", values.std(0)),
                                  ("min", values.min(0)), ("max", values.max(0))):
                np.testing.assert_allclose(stats[f"{name}_{key}"], expected, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
