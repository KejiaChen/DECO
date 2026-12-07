"""Derive UMI-style relative pose windows from the accepted original-speed FR3 data."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation


def arrow_vectors(values):
    array = pa.array(values.ravel())
    for size in reversed(values.shape[1:]):
        array = pa.FixedSizeListArray.from_arrays(array, size)
    return array


def targets_in_anchor(pos, rot, width, anchor_pos, anchor_rot):
    """Broadcast target and anchor arrays. Rot6d stores the first two matrix rows."""
    inverse = anchor_rot.swapaxes(-1, -2)
    delta = (inverse @ (pos - anchor_pos)[..., None])[..., 0]
    rotation = inverse @ rot
    return np.concatenate((delta, rotation[..., :2, :].reshape(*delta.shape[:-1], 6),
                           width[..., None]), axis=-1).astype(np.float32)


def convert_episode(table, ref, tcp, horizon):
    ticks = table['source_tick'].to_numpy()
    np.testing.assert_array_equal(np.diff(ticks), 1)
    np.testing.assert_array_equal(ref['source_t'][ticks], table['capture_time_s'].to_numpy())
    observed = np.asarray(table['observation.state'].to_pylist(), dtype=np.float64)
    first, second = observed[:, 3:6], observed[:, 6:9]
    obs_rot = Rotation.from_matrix(np.stack((first, second, np.cross(first, second)), axis=-1)).as_matrix()
    obs_pos = observed[:, :3]
    flange = Rotation.from_quat(ref['xyzw'])
    pos = ref['xyz'] + flange.apply(tcp[:3])
    rot = (flange * Rotation.from_quat(tcp[3:])).as_matrix()
    np.testing.assert_allclose(obs_pos, pos[ticks], atol=2e-6, rtol=0)
    np.testing.assert_allclose(obs_rot, rot[ticks], atol=2e-6, rtol=0)
    np.testing.assert_allclose(observed[:, 9], ref['width'][ticks], atol=1e-7, rtol=0)
    future = ticks[:, None] + np.arange(1, horizon + 1)
    actions = targets_in_anchor(pos[future], rot[future], ref['width'][future],
                                obs_pos[:, None], obs_rot[:, None])
    # The very first row only supplies the historical image, never an action window.
    current = np.arange(len(ticks))
    history = np.column_stack((np.maximum(0, current - 1), current))
    states = targets_in_anchor(obs_pos[history], obs_rot[history], observed[history, 9],
                               obs_pos[:, None], obs_rot[:, None])
    states[:, 1, :9] = [0, 0, 0, 1, 0, 0, 0, 1, 0]
    # Decode the float32 labels, including all tail targets beyond the last image row.
    decoded_pos = obs_pos[:, None] + (obs_rot[:, None] @ actions[..., :3, None])[..., 0]
    a, b = actions[..., 3:6].astype(float), actions[..., 6:9].astype(float)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    b -= np.sum(a*b, axis=-1, keepdims=True)*a
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    decoded_rot = obs_rot[:, None] @ np.stack((a, b, np.cross(a, b)), axis=-2)
    np.testing.assert_allclose(decoded_pos, pos[future], atol=1e-7, rtol=0)
    np.testing.assert_allclose(decoded_rot, rot[future], atol=2e-7, rtol=0)
    np.testing.assert_allclose(actions[..., 9], ref['width'][future], atol=1e-7, rtol=0)
    for name, values in [('action', actions[:, 0]), ('action.chunk', actions),
                         ('observation.state', states[:, 1])]:
        table = table.set_column(table.schema.get_field_index(name), name, arrow_vectors(values))
    return table.append_column('observation.state.history', arrow_vectors(states))


def export(source, dest):
    info = json.loads((source/'meta/info.json').read_text())
    if (info['control_point'], info['source_speed'], info['ik_substeps_per_action'],
            info['action_representation']) != ('fingertip_tcp', 1, 4, 'base_delta'):
        raise ValueError('Expected original-speed fingertip base_delta source with four-substep IK')
    run = Path(info['source_acceptance'])
    shutil.copytree(source/'meta', dest/'meta')
    shutil.copytree(source/'videos', dest/'videos')
    horizon = info['prediction_steps']
    for line in (source/'meta/episodes.jsonl').read_text().splitlines():
        ep = json.loads(line)
        index = ep['episode_index']
        path = info['data_path'].format(episode_index=index, episode_chunk=index//info['chunks_size'])
        table = pq.read_table(source/path)
        with np.load(run/f"trial_{ep['trial']}/reference.npz") as ref:
            table = convert_episode(table, ref, np.array(info['flange_to_tcp_xyz_xyzw']), horizon)
        (dest/path).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dest/path)
    for key, shape in [('observation.state.history', [2,10]), ('action',[10]), ('action.chunk',[horizon,10])]:
        info['features'][key] = dict(dtype='float32', shape=shape, names=None)
    info.update(action_representation='ee_relative', rotation_representation='rot6d_first_two_rows',
                observation_state='window history relative to latest exposure TCP, absolute normalized width',
                action_definition='T_obs(t)^-1 @ T_target(t+j), j=1..16; xyz m, rot6d rows, absolute normalized width',
                source_base_delta=str(source.resolve()))
    (dest/'meta/info.json').write_text(json.dumps(info, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error('Destination already exists')
    with tempfile.TemporaryDirectory(dir=args.destination.parent) as tmp:
        staged = Path(tmp)/'dataset'
        export(args.source, staged)
        staged.rename(args.destination)
