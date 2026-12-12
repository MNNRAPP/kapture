#!/usr/bin/env python3
# Copyright 2020-present NAVER Corp. Under BSD 3-clause license

"""
Feature files must stay inside the kapture directory the operator chose.

Image names and feature-type names taken from a COLMAP reconstruction, a COLMAP
database, an OpenMVG project, an NVM file, or a Bundler list are joined onto
the output directory and then written with array_to_file. These tests import
those projects through the same functions the command-line tools call. A name
that is absolute, or that contains parent-directory segments anywhere in the
name, must not create or modify anything outside the output directory. A
rejection has to happen before any directory or file is created outside that
directory, and an existing file outside it must be left byte-for-byte intact.
"""

import json
import os
import os.path as path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

import path_to_kapture  # noqa: F401
# The colmap and openmvg command-line tools import kapture.io.csv, which assigns
# np.float so the matches writers can run on NumPy versions that removed it.
import kapture.io.csv  # noqa: F401
import kapture
from kapture.converter.colmap.database import COLMAPDatabase
from kapture.converter.colmap.import_colmap import import_colmap
from kapture.converter.openmvg.import_openmvg import import_openmvg
from kapture.converter.openmvg.openmvg_commons import (
    OPENMVG_DESC_HEADER_BYTES_NUMBER,
    OPENMVG_DESC_HEADER_DTYPE,
    JSON_KEY,
)
from kapture.io.features import image_keypoints_from_file
from kapture.io.records import TransferAction

sys.path.insert(0, path.abspath(path.join(path.dirname(__file__), '..', 'tools')))
from kapture_import_bundler import import_bundler  # noqa: E402
from kapture_import_nvm import import_nvm  # noqa: E402


# reconstruction/<keypoints|descriptors|matches>/<type> is three directories
# under the kapture root, so four leading ".." segments land in the temp root.
_LEADING_ESCAPE = '../../../../outside/nested/'
# One extra segment ("cam/") consumes one "..", so five are required.
_MIDDLE_ESCAPE = 'cam/../../../../../outside/nested/'

_SENTINEL = b'SENTINEL-FILE-MUST-STAY-UNCHANGED'
_DESCRIPTOR_BYTES = bytes((index * 17 + 3) % 256 for index in range(128))


class TestFeaturePathTraversal(unittest.TestCase):
    def setUp(self):
        self._tempdir = tempfile.TemporaryDirectory()
        self.root = self._tempdir.name
        self.kapture_path = path.join(self.root, 'kapture_out')
        self.outside = path.join(self.root, 'outside')
        os.makedirs(self.kapture_path)
        os.makedirs(self.outside)
        # Directories created before the import are allowed to remain.
        self._present = {self.outside}

    def tearDown(self):
        self._tempdir.cleanup()

    def _outside(self, name):
        return path.join(self.outside, 'nested', name)

    def _run(self, function):
        """Run an import. ValueError is the refusal a fix may raise."""
        error = None
        try:
            function()
        except ValueError:
            return
        except Exception as exc:  # confinement is checked by the caller
            error = exc
        return error

    def _finish(self, error, absent, preserved=None):
        for filepath in absent:
            self.assertFalse(path.lexists(filepath), 'created {}'.format(filepath))
            parent = path.dirname(filepath)
            while parent.startswith(self.outside + os.sep):
                if parent in self._present:
                    break
                self.assertFalse(
                    path.lexists(parent),
                    'created directory {} before refusing'.format(parent))
                parent = path.dirname(parent)
        for filepath, payload in (preserved or {}).items():
            self.assertTrue(path.isfile(filepath), 'removed {}'.format(filepath))
            with open(filepath, 'rb') as handle:
                self.assertEqual(payload, handle.read(), 'overwrote {}'.format(filepath))
        if error is not None:
            raise error

    def _note(self, filepath):
        """Remember a path that already exists, so its parents are not treated as new."""
        cursor = filepath if path.isdir(filepath) else path.dirname(filepath)
        while cursor.startswith(self.outside):
            self._present.add(cursor)
            if cursor == self.outside:
                break
            cursor = path.dirname(cursor)

    def _plant(self, filepath):
        os.makedirs(path.dirname(filepath), exist_ok=True)
        self._note(filepath)
        with open(filepath, 'wb') as handle:
            handle.write(_SENTINEL)
        return filepath

    def _write_images_txt(self, image_name):
        reconstruction = path.join(self.root, 'reconstruction')
        os.makedirs(reconstruction)
        # One image line and one points line. The points become the keypoint file.
        with open(path.join(reconstruction, 'images.txt'), 'w') as handle:
            handle.write('1 1 0 0 0 0 0 0 1 {}\n'.format(image_name))
            handle.write('10.5 20.25 -1\n')
        return reconstruction

    def _import_reconstruction(self, image_name):
        reconstruction = self._write_images_txt(image_name)
        return self._run(lambda: import_colmap(
            self.kapture_path,
            colmap_reconstruction_dir_path=reconstruction,
            force_overwrite_existing=True,
            images_import_strategy=TransferAction.skip,
        ))

    def _database(self, names, keypoints=None, descriptors=None, matches=None):
        database_path = path.join(self.root, 'colmap.db')
        database = COLMAPDatabase.connect(database_path)
        database.create_tables()
        camera_id = database.add_camera(0, 64, 48, np.array([40.0, 32.0, 24.0], dtype=np.float64))
        for image_id, name in enumerate(names, start=1):
            database.add_image(name, camera_id, image_id=image_id)
        if keypoints is not None:
            database.add_keypoints(1, keypoints)
        if descriptors is not None:
            database.add_descriptors(1, descriptors)
        if matches is not None:
            database.add_matches(1, 2, matches)
        database.commit()
        database.close()
        return database_path

    def _import_database(self, database_path, images_dir=None, image_transfer=TransferAction.skip):
        return self._run(lambda: import_colmap(
            self.kapture_path,
            colmap_database_filepath=database_path,
            colmap_images_dir_path=images_dir,
            no_geometric_filtering=True,
            force_overwrite_existing=True,
            images_import_strategy=image_transfer,
        ))

    def _view(self, view_id, filename):
        return {
            JSON_KEY.KEY: view_id,
            JSON_KEY.VALUE: {
                JSON_KEY.POLYMORPHIC_ID: 1073741824,
                JSON_KEY.PTR_WRAPPER: {
                    JSON_KEY.ID: 2147483649 + view_id,
                    JSON_KEY.DATA: {
                        JSON_KEY.LOCAL_PATH: '',
                        JSON_KEY.FILENAME: filename,
                        JSON_KEY.WIDTH: 16,
                        JSON_KEY.HEIGHT: 16,
                        JSON_KEY.ID_VIEW: view_id,
                        JSON_KEY.ID_INTRINSIC: 0,
                        JSON_KEY.ID_POSE: view_id,
                    },
                },
            },
        }

    def _write_openmvg(self, filenames, regions_type='SIFT_Regions', with_descriptors=True,
                       with_matches=False):
        project = path.join(self.root, 'openmvg')
        regions = path.join(project, 'regions')
        os.makedirs(regions)
        sfm = {
            JSON_KEY.SFM_DATA_VERSION: '0.3',
            JSON_KEY.ROOT_PATH: '',
            JSON_KEY.VIEWS: [self._view(index, name) for index, name in enumerate(filenames)],
            JSON_KEY.INTRINSICS: [],
            JSON_KEY.EXTRINSICS: [],
            JSON_KEY.STRUCTURE: [],
            JSON_KEY.CONTROL_POINTS: [],
        }
        with open(path.join(project, 'sfm_data.json'), 'w') as handle:
            json.dump(sfm, handle)
        describer = {
            JSON_KEY.REGIONS_TYPE: {JSON_KEY.POLYMORPHIC_NAME: regions_type},
            JSON_KEY.IMAGE_DESCRIBER: {JSON_KEY.POLYMORPHIC_NAME: 'SIFT_Image_describer'},
        }
        with open(path.join(regions, 'image_describer.json'), 'w') as handle:
            json.dump(describer, handle)
        for name in filenames:
            stem = path.splitext(path.basename(name))[0]
            with open(path.join(regions, stem + '.feat'), 'w') as handle:
                # Two rows so np.loadtxt keeps a 2-D shape of 4 columns.
                handle.write('1.0 2.0 3.0 4.0\n5.0 6.0 7.0 8.0\n')
            if with_descriptors:
                header = np.array([2], dtype=OPENMVG_DESC_HEADER_DTYPE).tobytes()
                self.assertEqual(OPENMVG_DESC_HEADER_BYTES_NUMBER, len(header))
                body = _DESCRIPTOR_BYTES + _DESCRIPTOR_BYTES
                with open(path.join(regions, stem + '.desc'), 'wb') as handle:
                    handle.write(header + body)
        matches_path = None
        if with_matches:
            matches_path = path.join(project, 'matches.txt')
            with open(matches_path, 'w') as handle:
                handle.write('0 1\n1\n0 1\n')
        return project, regions, matches_path

    def _import_openmvg(self, filenames, regions_type='SIFT_Regions', with_descriptors=True,
                        with_matches=False):
        _project, regions, matches_path = self._write_openmvg(
            filenames, regions_type, with_descriptors, with_matches)
        return self._run(lambda: import_openmvg(
            path.join(self.root, 'openmvg', 'sfm_data.json'),
            regions,
            matches_path,
            self.kapture_path,
            TransferAction.skip,
            force_overwrite_existing=True,
        ))

    def test_benign_colmap_reconstruction_stays_inside(self):
        error = self._import_reconstruction('cam0/img.jpg')
        self.assertIsNone(error)
        keypoints_path = path.join(
            self.kapture_path, 'reconstruction', 'keypoints', 'SIFT', 'cam0', 'img.jpg.kpt')
        self.assertTrue(path.isfile(keypoints_path))
        written = image_keypoints_from_file(keypoints_path, np.float32, 2)
        np.testing.assert_array_equal(written, np.array([[10.5, 20.25]], dtype=np.float32))
        self.assertFalse(path.lexists(self._outside('img.jpg.kpt')))

    def test_colmap_reconstruction_parent_segments_do_not_escape(self):
        target = self._outside('from_txt.kpt')
        error = self._import_reconstruction(_LEADING_ESCAPE + 'from_txt')
        self._finish(error, [target])

    def test_colmap_reconstruction_parent_segments_in_the_middle_do_not_escape(self):
        target = self._outside('from_middle.kpt')
        error = self._import_reconstruction(_MIDDLE_ESCAPE + 'from_middle')
        self._finish(error, [target])

    def test_colmap_database_absolute_descriptor_name_does_not_overwrite(self):
        image_name = self._outside('chosen')
        target = image_name + '.desc'
        self._plant(target)
        descriptors = np.frombuffer(_DESCRIPTOR_BYTES, dtype=np.uint8).reshape(1, -1)
        database_path = self._database([image_name], descriptors=descriptors)
        error = self._import_database(database_path)
        self._finish(error, [], {target: _SENTINEL})

    def test_colmap_database_parent_segments_do_not_write_keypoints(self):
        target = self._outside('from_db.kpt')
        keypoints = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]], dtype=np.float32)
        database_path = self._database([_LEADING_ESCAPE + 'from_db'], keypoints=keypoints)
        error = self._import_database(database_path)
        self._finish(error, [target])

    def test_colmap_database_matches_parent_segments_do_not_escape(self):
        # The second name is a plain relative name so the pair join keeps the
        # parent segments from the first name, then appends .matches.
        first = _LEADING_ESCAPE + 'pair'
        second = 'b.jpg'
        target = self._outside('pair.overlapping') 
        target = path.join(target, 'b.jpg.matches')
        matches = np.array([[0, 1]], dtype=np.uint32)
        database_path = self._database([first, second], matches=matches)
        error = self._import_database(database_path)
        self._finish(error, [target])

    def test_colmap_database_absolute_image_name_does_not_link_outside(self):
        image_name = self._outside('linked.jpg')
        images_dir = path.join(self.root, 'images')
        os.makedirs(images_dir)
        database_path = self._database([image_name])
        error = self._import_database(
            database_path, images_dir=images_dir, image_transfer=TransferAction.link_absolute)
        self._finish(error, [image_name])

    def test_openmvg_absolute_filename_does_not_write_features(self):
        filename = self._outside('view.jpg')
        descriptor_target = filename + '.desc'
        keypoint_target = filename + '.kpt'
        self._plant(descriptor_target)
        error = self._import_openmvg([filename], with_descriptors=True)
        self._finish(error, [keypoint_target], {descriptor_target: _SENTINEL})

    def test_openmvg_parent_segments_do_not_write_matches(self):
        # An absolute first name survives the pair join. A plain second name does
        # not discard it, and .matches is appended outside the kapture directory.
        first = self._outside('left.jpg')
        second = 'b.jpg'
        matches_target = path.join(first + '.overlapping', second + '.matches')
        error = self._import_openmvg([first, second], with_descriptors=False, with_matches=True)
        self._finish(error, [first + '.kpt', matches_target])

    def test_openmvg_region_type_parent_segments_do_not_escape(self):
        # The region type is itself a path component, one level above the image
        # name, so three parent segments clear the kapture directory.
        target = path.join(self._outside('escaped'), 'ok.jpg.kpt')
        error = self._import_openmvg(
            ['ok.jpg'],
            regions_type='../../../outside/nested/escaped',
            with_descriptors=True,
        )
        self._finish(error, [target])

    def test_nvm_absolute_image_name_does_not_write_keypoints(self):
        image_name = self._outside('from_nvm.jpg')
        target = image_name + '.kpt'
        nvm_path = path.join(self.root, 'model.nvm')
        with open(nvm_path, 'w') as handle:
            handle.write('NVM_V3\n')
            handle.write('1\n')
            handle.write('{} 1.0 1 0 0 0 0 0 0 0 0\n'.format(image_name))
            handle.write('1\n')
            handle.write('0 0 0 0 0 0 1 0 0 1.0 2.0\n')
            handle.write('0\n')
        error = self._run(lambda: import_nvm(
            nvm_path,
            path.join(self.root, 'nvm_images'),
            self.kapture_path,
            None,
            True,
            True,
            True,
            TransferAction.skip,
        ))
        self._finish(error, [target])

    def test_bundler_absolute_image_name_does_not_write_keypoints(self):
        image_name = self._outside('from_bundler.png')
        target = image_name + '.kpt'
        os.makedirs(path.dirname(image_name), exist_ok=True)
        self._note(path.dirname(image_name))
        Image.new('RGB', (2, 2), color=(10, 20, 30)).save(image_name)
        with open(image_name, 'rb') as handle:
            image_bytes = handle.read()
        list_path = path.join(self.root, 'images.txt')
        with open(list_path, 'w') as handle:
            handle.write(image_name + '\n')
        bundle_path = path.join(self.root, 'bundle.out')
        with open(bundle_path, 'w') as handle:
            handle.write('# Bundle file v0.3\n')
            handle.write('1 1\n')
            handle.write('1.0 0.0 0.0\n')
            handle.write('1 0 0\n0 1 0\n0 0 1\n')
            handle.write('0 0 0\n')
            handle.write('0 0 0\n')
            handle.write('255 0 0\n')
            handle.write('1 0 0 1.0 2.0\n')
        error = self._run(lambda: import_bundler(
            bundle_path,
            list_path,
            path.join(self.root, 'bundler_images'),
            self.kapture_path,
            True,
            True,
            True,
            TransferAction.skip,
        ))
        self._finish(error, [target], {image_name: image_bytes})


if __name__ == '__main__':
    unittest.main()
