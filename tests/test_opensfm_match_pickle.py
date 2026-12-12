#!/usr/bin/env python3
# Copyright 2020-present NAVER Corp. Under BSD 3-clause license

"""OpenSfM match import must not execute code stored in ``*_matches.pkl.gz`` files.

These tests fail while ``pickle.load`` runs on those files. A fix passes them
when importing a project does not run the embedded payload, including when the
importer rejects the file.
"""

import gzip
import json
import os
import os.path as path
import pickle
import shlex
import subprocess
import sys
import tempfile
import unittest

import path_to_kapture  # enables import kapture  # noqa: F401
from kapture.converter.opensfm.import_opensfm import import_opensfm
from kapture.io.records import TransferAction


def _write_reconstruction(project_dir):
    reconstruction = [{
        'cameras': {
            'cam': {
                'projection_type': 'perspective',
                'width': 10,
                'height': 8,
                'focal': 1.0,
            },
        },
        'shots': {
            '01.jpg': {
                'camera': 'cam',
                'rotation': [0.0, 0.0, 0.0],
                'translation': [0.0, 0.0, 0.0],
            },
        },
    }]
    with open(path.join(project_dir, 'reconstruction.json'), 'w', encoding='utf-8') as f:
        json.dump(reconstruction, f)
    image_dir = path.join(project_dir, 'images')
    os.makedirs(image_dir, exist_ok=True)
    with open(path.join(image_dir, '01.jpg'), 'wb') as f:
        f.write(b'image')


def _write_gzip_pickle(filepath, payload):
    os.makedirs(path.dirname(filepath), exist_ok=True)
    with gzip.open(filepath, 'wb') as f:
        pickle.dump(payload, f)


class _CommandPayload:
    """Pickle payload whose reduction runs a command that creates ``marker_path``."""

    def __init__(self, marker_path):
        self.marker_path = marker_path

    def __reduce__(self):
        command = shlex.join([
            sys.executable,
            '-c',
            'open(%r, "wb").close()' % self.marker_path,
        ])
        return (os.system, (command,))


class _EvalPayload:
    """Pickle payload whose reduction runs Python that creates ``marker_path``."""

    def __init__(self, marker_path):
        self.marker_path = marker_path

    def __reduce__(self):
        expression = 'open(%r, "wb").close() or {}' % self.marker_path
        return (eval, (expression,))


class TestOpenSfMMatchPickle(unittest.TestCase):
    def setUp(self):
        self._tempdir = tempfile.TemporaryDirectory()
        self.project_dir = path.join(self._tempdir.name, 'opensfm')
        self.output_dir = path.join(self._tempdir.name, 'kapture')
        os.makedirs(self.project_dir)
        _write_reconstruction(self.project_dir)

    def tearDown(self):
        self._tempdir.cleanup()

    def _assert_marker_absent(self, marker_path):
        self.assertFalse(
            path.exists(marker_path),
            'OpenSfM match import executed a pickle payload at %s' % marker_path)

    def test_import_opensfm_does_not_run_match_pickle_command(self):
        """A top-level ``*_matches.pkl.gz`` file must not run a shell command."""
        marker_path = path.join(self._tempdir.name, 'command_marker')
        _write_gzip_pickle(
            path.join(self.project_dir, 'matches', '01.jpg_matches.pkl.gz'),
            _CommandPayload(marker_path))
        try:
            import_opensfm(
                self.project_dir,
                self.output_dir,
                force_overwrite_existing=True,
                images_import_method=TransferAction.link_absolute)
        except Exception:
            pass
        self._assert_marker_absent(marker_path)

    def test_import_opensfm_does_not_run_nested_match_pickle_code(self):
        """``os.walk`` must not execute a pickle stored under a matches subdirectory."""
        marker_path = path.join(self._tempdir.name, 'eval_marker')
        _write_gzip_pickle(
            path.join(self.project_dir, 'matches', 'nested', '02.jpg_matches.pkl.gz'),
            _EvalPayload(marker_path))
        try:
            import_opensfm(
                self.project_dir,
                self.output_dir,
                force_overwrite_existing=True,
                images_import_method=TransferAction.link_absolute)
        except Exception:
            pass
        self._assert_marker_absent(marker_path)

    def test_kapture_import_opensfm_cli_does_not_run_match_pickle(self):
        """The ``kapture_import_opensfm`` entry point must not run match pickles.

        Uses the tool's default image transfer (``link_absolute``).
        """
        marker_path = path.join(self._tempdir.name, 'cli_marker')
        _write_gzip_pickle(
            path.join(self.project_dir, 'matches', '01.jpg_matches.pkl.gz'),
            _CommandPayload(marker_path))
        script = path.abspath(path.join(path.dirname(__file__), '..', 'tools', 'kapture_import_opensfm.py'))
        subprocess.run(
            [sys.executable, script, '-i', self.project_dir, '-o', self.output_dir, '-f', '-q'],
            check=False,
            timeout=60,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL)
        self._assert_marker_absent(marker_path)


if __name__ == '__main__':
    unittest.main()
