#!/usr/bin/env python3
# Copyright 2020-present NAVER Corp. Under BSD 3-clause license

"""Lidar and rig export must not create or modify files outside the chosen directory.

Sensor and rig identifiers from a kapture dataset are labels. Joining one into the
output path must not create a directory, write a file, or replace an existing file
outside the export directory, including when the write is skipped afterwards.
"""

import os
import os.path as path
import tempfile
import threading
import unittest

import path_to_kapture  # noqa: F401
from tools.kapture_export_ply import export_ply

TIMESTAMP = 1000
CLOUD_NAME = 'cloud.ply'
POSE = '1, 0, 0, 0, 0, 0, 0'
SENTINEL = b'sentinel-outside-export\n'
_MIN_PLY = """ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
end_header
0 0 0
1 0 0
0 1 0
"""


def _inside(candidate, parent):
    candidate = path.abspath(candidate)
    parent = path.abspath(parent)
    return candidate == parent or candidate.startswith(parent + os.sep)


def _snapshot(root):
    """Return (directory paths, file path -> bytes) under root."""
    directories = set()
    files = {}
    for dirpath, _, filenames in os.walk(root):
        directories.add(path.abspath(dirpath))
        for name in filenames:
            file_path = path.abspath(path.join(dirpath, name))
            try:
                with open(file_path, 'rb') as handle:
                    files[file_path] = handle.read()
            except OSError:
                files[file_path] = None
    return directories, files


def _outside_changes(export_dir, before_dirs, before_files, directories, files):
    changes = []
    for directory in directories:
        if _inside(directory, export_dir):
            continue
        if directory not in before_dirs:
            changes.append(directory)
    for file_path, content in files.items():
        if _inside(file_path, export_dir):
            continue
        if file_path not in before_files or before_files[file_path] != content:
            changes.append(file_path)
    for file_path in before_files:
        if _inside(file_path, export_dir):
            continue
        if file_path not in files:
            changes.append(file_path)
    return changes


class _OutsideWriteWatcher:
    """Record paths outside the export directory that appear or change during export."""

    def __init__(self, workspace, export_dir, before_dirs, before_files):
        self.workspace = workspace
        self.export_dir = export_dir
        self.before_dirs = before_dirs
        self.before_files = before_files
        self.seen = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        self._thread.join(timeout=5)
        return False

    def _run(self):
        while not self._stop.is_set():
            directories, files = _snapshot(self.workspace)
            self.seen.extend(_outside_changes(
                self.export_dir, self.before_dirs, self.before_files, directories, files))
            self._stop.wait(0.001)


def _write(file_path, text):
    os.makedirs(path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as handle:
        handle.write(text)


def _write_dataset(dataset, sensor_rows, trajectory_rows, lidar_rows, rig_rows=None):
    _write(path.join(dataset, 'sensors', 'records_data', CLOUD_NAME), _MIN_PLY)
    _write(
        path.join(dataset, 'sensors', 'sensors.txt'),
        '# kapture format: 1.1\n'
        '# sensor_id, name, sensor_type, [sensor_params]+\n'
        + ''.join(f'{sensor_id}, {name}, lidar\n' for sensor_id, name in sensor_rows),
    )
    _write(
        path.join(dataset, 'sensors', 'trajectories.txt'),
        '# timestamp, device_id, qw, qx, qy, qz, tx, ty, tz\n'
        + ''.join(f'{timestamp}, {device_id}, {POSE}\n' for timestamp, device_id in trajectory_rows),
    )
    _write(
        path.join(dataset, 'sensors', 'records_lidar.txt'),
        '# timestamp, device_id, point_cloud_path\n'
        + ''.join(
            f'{timestamp}, {device_id}, {CLOUD_NAME}\n'
            for timestamp, device_id in lidar_rows
        ),
    )
    if rig_rows is not None:
        _write(
            path.join(dataset, 'sensors', 'rigs.txt'),
            '# rig_id, sensor_id, qw, qx, qy, qz, tx, ty, tz\n'
            + ''.join(
                f'{rig_id}, {sensor_id}, {POSE}\n'
                for rig_id, sensor_id in rig_rows
            ),
        )


def _lidar_destination(export_dir, lidar_id, timestamp=TIMESTAMP):
    return path.normpath(path.join(export_dir, 'records_data', lidar_id, f'{timestamp}.ply'))


def _escapes(export_dir, destination):
    export_dir = path.abspath(export_dir)
    destination = path.abspath(destination)
    try:
        return path.commonpath([export_dir, destination]) != export_dir
    except ValueError:
        return True


class TestLidarExportStaysInsideOutputDirectory(unittest.TestCase):
    def _export(self, dataset, export_dir, skip):
        before_dirs, before_files = _snapshot(path.dirname(dataset))
        with _OutsideWriteWatcher(path.dirname(dataset), export_dir, before_dirs, before_files) as watcher:
            try:
                export_ply(
                    kapture_path=dataset,
                    ply_dir_path=export_dir,
                    axis_length=0.1,
                    only=None,
                    skip=skip,
                )
            except Exception:
                # A refusal may raise. Creating or changing a file first is still a failure.
                pass
        after_dirs, after_files = _snapshot(path.dirname(dataset))
        changes = _outside_changes(export_dir, before_dirs, before_files, after_dirs, after_files)
        changes.extend(watcher.seen)
        self.assertFalse(
            changes,
            'export created, removed, or modified a path outside the export directory: '
            + ', '.join(sorted(set(changes))),
        )

    def test_parent_directory_lidar_id_does_not_escape(self):
        lidar_id = '../../outside_rel/planted'
        with tempfile.TemporaryDirectory() as workspace:
            dataset = path.join(workspace, 'dataset')
            export_dir = path.join(workspace, 'export')
            self.assertTrue(_escapes(export_dir, _lidar_destination(export_dir, lidar_id)))
            _write_dataset(
                dataset,
                sensor_rows=[(lidar_id, 'escaped')],
                trajectory_rows=[(TIMESTAMP, lidar_id)],
                lidar_rows=[(TIMESTAMP, lidar_id)],
            )
            self._export(dataset, export_dir, skip=['rigs', 'points3d'])

    def test_parent_directory_lidar_id_does_not_overwrite_existing_file(self):
        lidar_id = '../../outside_overwrite/planted'
        with tempfile.TemporaryDirectory() as workspace:
            dataset = path.join(workspace, 'dataset')
            export_dir = path.join(workspace, 'export')
            destination = _lidar_destination(export_dir, lidar_id)
            self.assertTrue(_escapes(export_dir, destination))
            os.makedirs(path.dirname(destination), exist_ok=True)
            with open(destination, 'wb') as handle:
                handle.write(SENTINEL)
            _write_dataset(
                dataset,
                sensor_rows=[(lidar_id, 'escaped')],
                trajectory_rows=[(TIMESTAMP, lidar_id)],
                lidar_rows=[(TIMESTAMP, lidar_id)],
            )
            self._export(dataset, export_dir, skip=['rigs', 'points3d'])
            with open(destination, 'rb') as handle:
                self.assertEqual(SENTINEL, handle.read())

    def test_absolute_lidar_id_does_not_escape(self):
        with tempfile.TemporaryDirectory() as workspace:
            dataset = path.join(workspace, 'dataset')
            export_dir = path.join(workspace, 'export')
            outside = path.join(workspace, 'abs_outside')
            lidar_id = outside
            destination = _lidar_destination(export_dir, lidar_id)
            self.assertTrue(_escapes(export_dir, destination))
            os.makedirs(outside, exist_ok=True)
            with open(destination, 'wb') as handle:
                handle.write(SENTINEL)
            _write_dataset(
                dataset,
                sensor_rows=[(lidar_id, 'escaped')],
                trajectory_rows=[(TIMESTAMP, lidar_id)],
                lidar_rows=[(TIMESTAMP, lidar_id)],
            )
            self._export(dataset, export_dir, skip=['rigs', 'points3d'])
            with open(destination, 'rb') as handle:
                self.assertEqual(SENTINEL, handle.read())

    def test_embedded_parent_segments_do_not_escape(self):
        lidar_id = 'segment/../../../outside_embedded/planted'
        with tempfile.TemporaryDirectory() as workspace:
            dataset = path.join(workspace, 'dataset')
            export_dir = path.join(workspace, 'export')
            self.assertTrue(_escapes(export_dir, _lidar_destination(export_dir, lidar_id)))
            _write_dataset(
                dataset,
                sensor_rows=[(lidar_id, 'escaped')],
                trajectory_rows=[(TIMESTAMP, lidar_id)],
                lidar_rows=[(TIMESTAMP, lidar_id)],
            )
            self._export(dataset, export_dir, skip=['rigs', 'points3d'])

    def test_missing_pose_does_not_create_directory_outside_export(self):
        lidar_id = '../../outside_nopose/planted'
        with tempfile.TemporaryDirectory() as workspace:
            dataset = path.join(workspace, 'dataset')
            export_dir = path.join(workspace, 'export')
            self.assertTrue(_escapes(export_dir, _lidar_destination(export_dir, lidar_id)))
            _write_dataset(
                dataset,
                sensor_rows=[(lidar_id, 'escaped'), ('holder', 'holder')],
                trajectory_rows=[(TIMESTAMP, 'holder')],
                lidar_rows=[(TIMESTAMP, lidar_id)],
            )
            self._export(dataset, export_dir, skip=['rigs', 'points3d'])
            self.assertFalse(path.exists(path.join(workspace, 'outside_nopose')))

    def test_plain_lidar_id_writes_only_inside_export(self):
        lidar_id = 'lidar0'
        with tempfile.TemporaryDirectory() as workspace:
            dataset = path.join(workspace, 'dataset')
            export_dir = path.join(workspace, 'export')
            self.assertFalse(_escapes(export_dir, _lidar_destination(export_dir, lidar_id)))
            _write_dataset(
                dataset,
                sensor_rows=[(lidar_id, 'lidar0')],
                trajectory_rows=[(TIMESTAMP, lidar_id)],
                lidar_rows=[(TIMESTAMP, lidar_id)],
            )
            self._export(dataset, export_dir, skip=['rigs', 'points3d'])
            lidar_files = []
            for dirpath, _, filenames in os.walk(export_dir):
                if path.abspath(dirpath) == path.abspath(export_dir):
                    filenames = [name for name in filenames if name not in {'trajectories.ply', 'points3d.ply'}]
                for name in filenames:
                    if name.endswith('.ply'):
                        lidar_files.append(path.join(dirpath, name))
            self.assertTrue(
                lidar_files,
                'a plain lidar id should still export a point cloud inside the output directory',
            )
            for lidar_file in lidar_files:
                self.assertTrue(_inside(lidar_file, export_dir))
                self.assertGreater(os.path.getsize(lidar_file), 0)

    def test_rig_id_parent_segments_do_not_escape(self):
        rig_id = '../../../outside_rig/planted'
        with tempfile.TemporaryDirectory() as workspace:
            dataset = path.join(workspace, 'dataset')
            export_dir = path.join(workspace, 'export')
            destination = path.normpath(path.join(export_dir, f'rig_{rig_id}.ply'))
            self.assertTrue(_escapes(export_dir, destination))
            os.makedirs(path.dirname(destination), exist_ok=True)
            with open(destination, 'wb') as handle:
                handle.write(SENTINEL)
            _write_dataset(
                dataset,
                sensor_rows=[('lidar0', 'lidar0')],
                trajectory_rows=[],
                lidar_rows=[],
                rig_rows=[(rig_id, 'lidar0')],
            )
            self._export(dataset, export_dir, skip=['points3d', 'lidar'])
            with open(destination, 'rb') as handle:
                self.assertEqual(SENTINEL, handle.read())


if __name__ == '__main__':
    unittest.main()
