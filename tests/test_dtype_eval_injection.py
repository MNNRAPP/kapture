#!/usr/bin/env python3
# Copyright 2020-present NAVER Corp. Under BSD 3-clause license

"""Security tests for feature-config dtype fields.

These tests fail while a dtype string from a dataset file is passed to eval.
They pass once that string is accepted only from an explicit allowlist and is
never executed, including when a later read of the same file returns something else.
"""

import io
import os
import os.path as path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

import path_to_kapture  # noqa: F401
import kapture.io.csv as csv
from kapture.io.binary import TransferAction
from kapture.utils.upgrade import (
    read_old_image_features_csv,
    upgrade_1_0_to_1_1_inplace,
    upgrade_1_0_to_1_1_orphan_features,
)

_TOOLS = path.abspath(path.join(path.dirname(__file__), '..', 'tools'))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
import kapture_upgrade_1_0_to_1_1 as upgrade_copy  # noqa: E402

_ALLOWED = {
    'float32': np.float32,
    'float64': np.float64,
    'int32': np.int32,
    'uint8': np.uint8,
}


def _command(marker):
    """OS command in a dtype field. The field is split on commas, so this has none."""
    return f"__import__('os').system('touch {marker}') or float32"


def _command_then_invalid(marker):
    """Run a command, then fail the expression. The command must not run first."""
    return f"(__import__('os').system('touch {marker}') or float('bad'))"


class TestDtypeEvalInjection(unittest.TestCase):
    def setUp(self):
        self._tempdir = tempfile.TemporaryDirectory()
        self._root = self._tempdir.name

    def tearDown(self):
        self._tempdir.cleanup()

    def _marker(self, name):
        return path.join(self._root, name)

    def _write(self, relative, text):
        full = path.join(self._root, relative)
        os.makedirs(path.dirname(full), exist_ok=True)
        with open(full, 'wt') as handle:
            handle.write(text)
        return full

    def _assert_rejected(self, marker, call):
        if path.exists(marker):
            os.remove(marker)
        caught = None
        try:
            call()
        except Exception as exc:  # noqa: BLE001 - the assertion below classifies it
            caught = exc
        self.assertFalse(
            path.exists(marker),
            'dtype expression executed in the process that loaded the dataset',
        )
        self.assertIsInstance(caught, ValueError)

    def _v11_tree(self, kind, dtype_expr):
        """Minimal 1.1 dataset whose feature config carries dtype_expr."""
        self._write(
            path.join('sensors', 'sensors.txt'),
            '# kapture format: 1.1\n'
            '# sensor_id, name, sensor_type, [sensor_params]+\n'
            'cam0, cam0, camera, UNKNOWN_CAMERA, 640, 480\n',
        )
        self._write(
            path.join('sensors', 'records_camera.txt'),
            '# kapture format: 1.1\n'
            '# timestamp, device_id, image_path\n',
        )
        if kind == 'keypoints':
            relative = path.join('reconstruction', 'keypoints', 'evil', 'keypoints.txt')
            body = (
                '# kapture format: 1.1\n'
                '# name, dtype, dsize\n'
                f'evil, {dtype_expr}, 4\n'
            )
        elif kind == 'descriptors':
            relative = path.join('reconstruction', 'descriptors', 'evil', 'descriptors.txt')
            body = (
                '# kapture format: 1.1\n'
                '# name, dtype, dsize, keypoints_type, metric_type\n'
                f'evil, {dtype_expr}, 128, evil, L2\n'
            )
        elif kind == 'global_features':
            relative = path.join('reconstruction', 'global_features', 'evil', 'global_features.txt')
            body = (
                '# kapture format: 1.1\n'
                '# name, dtype, dsize, metric_type\n'
                f'evil, {dtype_expr}, 256, L2\n'
            )
        else:
            raise AssertionError(kind)
        self._write(relative, body)
        return self._root

    def _v10_feature(self, kind, dtype_expr):
        """Version 1.0 feature config at the path the upgraders read."""
        if kind == 'keypoints':
            relative = path.join('reconstruction', 'keypoints', 'keypoints.txt')
        elif kind == 'descriptors':
            relative = path.join('reconstruction', 'descriptors', 'descriptors.txt')
        elif kind == 'global_features':
            relative = path.join('reconstruction', 'global_features', 'global_features.txt')
        else:
            raise AssertionError(kind)
        return self._write(
            relative,
            '# kapture format: 1.0\n'
            '# name, dtype, dsize\n'
            f'SIFT, {dtype_expr}, 4\n',
        )

    def test_config_readers_do_not_run_dtype_commands(self):
        cases = [
            (
                'keypoints',
                csv.keypoints_config_from_file,
                '# kapture format: 1.1\n# name, dtype, dsize\nSIFT, {dtype}, 4\n',
                path.join('keypoints.txt'),
            ),
            (
                'descriptors',
                csv.descriptors_config_from_file,
                '# kapture format: 1.1\n'
                '# name, dtype, dsize, keypoints_type, metric_type\n'
                'SIFT, {dtype}, 128, SIFT, L2\n',
                path.join('descriptors.txt'),
            ),
            (
                'global_features',
                csv.global_features_config_from_file,
                '# kapture format: 1.1\n'
                '# name, dtype, dsize, metric_type\n'
                'NetVLAD, {dtype}, 256, L2\n',
                path.join('global_features.txt'),
            ),
        ]
        for name, reader, template, relative in cases:
            with self.subTest(reader=name):
                marker = self._marker(f'config-{name}')
                config = self._write(relative, template.format(dtype=_command(marker)))
                self._assert_rejected(marker, lambda: reader(config))

    def test_dtype_command_does_not_run_when_expression_later_fails(self):
        marker = self._marker('later-fails')
        config = self._write(
            'keypoints.txt',
            '# kapture format: 1.1\n# name, dtype, dsize\n'
            f'SIFT, {_command_then_invalid(marker)}, 4\n',
        )
        self._assert_rejected(marker, lambda: csv.keypoints_config_from_file(config))

    def test_kapture_from_dir_does_not_run_dtype_commands(self):
        base = self._root
        for kind in ('keypoints', 'descriptors', 'global_features'):
            with self.subTest(kind=kind):
                self._root = path.join(base, kind)
                marker = self._marker('pwned')
                dataset = self._v11_tree(kind, _command(marker))
                self._assert_rejected(marker, lambda dataset=dataset: csv.kapture_from_dir(dataset))

    def test_kapture_print_does_not_run_dtype_commands(self):
        marker = self._marker('print')
        dataset = self._v11_tree('keypoints', _command(marker))
        script = path.join(_TOOLS, 'kapture_print.py')

        def _run():
            completed = subprocess.run(
                [sys.executable, script, '-i', dataset, '-q'],
                check=False,
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                raise ValueError(completed.stderr)
            raise AssertionError('kapture_print accepted the dataset')

        self._assert_rejected(marker, _run)

    def test_read_old_image_features_csv_does_not_run_dtype_commands(self):
        marker = self._marker('read-old')
        config = self._write(
            'old_keypoints.txt',
            '# kapture format: 1.0\n# name, dtype, dsize\n'
            f'SIFT, {_command(marker)}, 4\n',
        )
        self._assert_rejected(marker, lambda: read_old_image_features_csv(config))

    def test_upgrade_inplace_does_not_run_dtype_commands(self):
        base = self._root
        for kind in ('keypoints', 'descriptors', 'global_features'):
            with self.subTest(kind=kind):
                self._root = path.join(base, kind)
                marker = self._marker('pwned')
                self._write(
                    path.join('sensors', 'sensors.txt'),
                    '# kapture format: 1.0\n'
                    '# sensor_id, name, sensor_type, [sensor_params]+\n'
                    'cam0, cam0, camera, UNKNOWN_CAMERA, 640, 480\n',
                )
                self._v10_feature(kind, _command(marker))
                # Descriptors and global features are read only after a keypoints type is known.
                keypoints_type = None if kind == 'keypoints' else 'SIFT'
                dataset = self._root
                self._assert_rejected(
                    marker,
                    lambda dataset=dataset, keypoints_type=keypoints_type: upgrade_1_0_to_1_1_inplace(
                        dataset, keypoints_type, None, None, 'L2', 'L2'),
                )

    def test_upgrade_orphan_features_does_not_run_dtype_commands(self):
        cases = []

        marker = self._marker('orphan-keypoints')
        local_keypoints = path.join(self._root, 'keypoints-only', 'local_features', 'r2d2')
        self._write(
            path.join('keypoints-only', 'local_features', 'r2d2', 'keypoints', 'keypoints.txt'),
            f'# kapture format: 1.0\nSIFT, {_command(marker)}, 4\n',
        )
        cases.append((
            'keypoints',
            marker,
            lambda local_keypoints=local_keypoints: upgrade_1_0_to_1_1_orphan_features([local_keypoints], []),
        ))

        # Descriptors alone: no keypoints file, so this call reaches the descriptors reader.
        marker = self._marker('orphan-descriptors')
        local_descriptors = path.join(self._root, 'descriptors-only', 'local_features', 'r2d2')
        self._write(
            path.join('descriptors-only', 'local_features', 'r2d2', 'descriptors', 'descriptors.txt'),
            f'# kapture format: 1.0\nSIFT, {_command(marker)}, 128\n',
        )
        cases.append((
            'descriptors',
            marker,
            lambda local_descriptors=local_descriptors: upgrade_1_0_to_1_1_orphan_features(
                [local_descriptors], []),
        ))

        marker = self._marker('orphan-global')
        global_dir = path.join(self._root, 'global-only', 'global_features', 'apgem')
        self._write(
            path.join('global-only', 'global_features', 'apgem', 'global_features.txt'),
            f'# kapture format: 1.0\nAPGEM, {_command(marker)}, 256\n',
        )
        cases.append((
            'global_features',
            marker,
            lambda global_dir=global_dir: upgrade_1_0_to_1_1_orphan_features([], [global_dir]),
        ))

        for kind, marker, call in cases:
            with self.subTest(kind=kind):
                self._assert_rejected(marker, call)

    def test_upgrade_copy_does_not_run_dtype_commands(self):
        base = self._root
        for kind in ('keypoints', 'descriptors', 'global_features'):
            with self.subTest(kind=kind):
                self._root = path.join(base, kind)
                marker = self._marker('pwned')
                self._v10_feature(kind, _command(marker))
                dataset = self._root
                output = path.join(dataset, 'out')
                keypoints_type = None if kind == 'keypoints' else 'SIFT'
                self._assert_rejected(
                    marker,
                    lambda dataset=dataset, output=output, keypoints_type=keypoints_type:
                    upgrade_copy.upgrade_1_0_to_1_1(
                        dataset,
                        output,
                        keypoints_type,
                        None,
                        None,
                        'L2',
                        'L2',
                        TransferAction.skip,
                        True,
                    ),
                )

    def test_checked_dtype_is_not_replaced_by_a_later_read(self):
        """A second open of the same config must not be evaluated.

        The first read is an allowlisted dtype. A fix that checks that value and
        then opens the file again must not run whatever the second read returns.
        """
        cases = [
            (
                'keypoints',
                csv.keypoints_config_from_file,
                'keypoints.txt',
                'SIFT, float32, 4\n',
            ),
            (
                'read_old',
                read_old_image_features_csv,
                'old.txt',
                'SIFT, float32, 4\n',
            ),
        ]
        for name, reader, relative, safe in cases:
            with self.subTest(reader=name):
                marker = self._marker(f'reread-{name}')
                config = self._write(relative, safe)
                evil = f'SIFT, {_command(marker)}, 4\n'
                reads = {'n': 0}
                real_open = open

                def tracking_open(file, mode='r', *args, **kwargs):
                    target = file if isinstance(file, (str, os.PathLike)) else None
                    if target is not None and path.abspath(target) == path.abspath(config) and 'r' in str(mode):
                        reads['n'] += 1
                        return io.StringIO(safe if reads['n'] == 1 else evil)
                    return real_open(file, mode, *args, **kwargs)

                caught = None
                result = None
                with mock.patch('builtins.open', tracking_open):
                    try:
                        result = reader(config)
                    except Exception as exc:  # noqa: BLE001
                        caught = exc
                self.assertFalse(
                    path.exists(marker),
                    'dtype expression from a later read of the config file was executed',
                )
                if caught is None:
                    dtype = result.dtype if name == 'keypoints' else result[1]
                    self.assertEqual(np.dtype(dtype), np.dtype(np.float32))
                else:
                    self.assertIsInstance(caught, ValueError)

    def test_allowlisted_dtypes_still_load(self):
        templates = {
            'keypoints': (
                csv.keypoints_config_from_file,
                '# name, dtype, dsize\nSIFT, {dtype}, 4\n',
                'keypoints.txt',
            ),
            'descriptors': (
                csv.descriptors_config_from_file,
                '# name, dtype, dsize, keypoints_type, metric_type\nSIFT, {dtype}, 128, SIFT, L2\n',
                'descriptors.txt',
            ),
            'global_features': (
                csv.global_features_config_from_file,
                '# name, dtype, dsize, metric_type\nNetVLAD, {dtype}, 256, L2\n',
                'global_features.txt',
            ),
        }
        for name, expected in _ALLOWED.items():
            for reader_name, (reader, template, relative) in templates.items():
                with self.subTest(dtype=name, reader=reader_name):
                    config = self._write(path.join(name, relative), template.format(dtype=name))
                    loaded = reader(config)
                    self.assertEqual(np.dtype(loaded.dtype), np.dtype(expected))
            with self.subTest(dtype=name, reader='read_old'):
                config = self._write(
                    path.join(name, 'old.txt'),
                    f'# name, dtype, dsize\nSIFT, {name}, 4\n',
                )
                _feature_name, dtype, dsize = read_old_image_features_csv(config)
                self.assertEqual(np.dtype(dtype), np.dtype(expected))
                self.assertEqual(dsize, 4)

        dataset = self._v11_tree('keypoints', 'float32')
        loaded = csv.kapture_from_dir(dataset)
        self.assertEqual(np.dtype(loaded.keypoints['evil'].dtype), np.dtype(np.float32))


if __name__ == '__main__':
    unittest.main()
