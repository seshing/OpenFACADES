"""Check the Mapillary download without using the network."""
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import mapbox_vector_tile
import pandas as pd
import requests

from openfacades.streetview import process_metadata, mapillary

BBOX = [11.565, 48.146, 11.570, 48.149]


def tile(is_pano=True):
    features = [{'geometry': f'POINT({x} {y})', 'properties': {'id': x * 10000 + y, 'is_pano': is_pano}}
                for x in range(0, 4096, 500) for y in range(0, 4096, 500)]
    return mapbox_vector_tile.encode([{'name': 'image', 'features': features}],
                                     default_options={'y_coord_down': True})


def answer(url, params=None, headers=None, timeout=None):
    response = Mock(status_code=200, content=tile())
    if 'graph' in url:
        response.json.return_value = {pid: {
            'id': pid, 'computed_compass_angle': 10, 'quality_score': 0.8, 'camera_type': 'spherical',
            'computed_geometry': {'type': 'Point', 'coordinates': [11.567, 48.147]},
            'captured_at': 1, 'thumb_2048_url': 'link'} for pid in params['ids'].split(',')}
    return response


class MapillaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = temp.name
        sleep = patch('time.sleep')
        sleep.start()
        self.addCleanup(sleep.stop)

    def test_metadata(self):
        raw, clean = os.path.join(self.folder, 'raw.csv'), os.path.join(self.folder, 'clean.csv')
        with patch('requests.get', side_effect=answer):
            mapillary.download_mly_metadata(BBOX, raw, 'key')
        process_metadata(raw, clean)
        data = pd.read_csv(clean)
        self.assertGreater(len(data), 0)
        self.assertAlmostEqual(data.lng[0], 11.567)
        self.assertAlmostEqual(data.lat[0], 48.147)

    def test_area_without_panoramas(self):
        raw, clean = os.path.join(self.folder, 'raw.csv'), os.path.join(self.folder, 'clean.csv')
        with patch('requests.get', return_value=Mock(status_code=200, content=tile(is_pano=False))):
            mapillary.download_mly_metadata(BBOX, raw, 'key')
        process_metadata(raw, clean)
        self.assertEqual(len(pd.read_csv(clean)), 0)

    def test_errors_do_not_show_the_key(self):
        with patch('requests.get', side_effect=requests.ConnectionError('access_token=secret')):
            with self.assertRaises(RuntimeError) as error:
                mapillary.find_panoramas(BBOX, 'secret')
        self.assertNotIn('secret', str(error.exception))

    def test_images(self):
        csv = os.path.join(self.folder, 'select.csv')
        pd.DataFrame({'id': ['1', '2'], 'url': ['good', 'bad']}).to_csv(csv, index=False)
        def get(url, params=None, headers=None, timeout=None):
            return Mock(status_code=200 if url == 'good' else 404, content=b'image')
        with patch('requests.get', side_effect=get):
            mapillary.download_mly_images(csv, self.folder)
        self.assertTrue(os.path.exists(os.path.join(self.folder, '1.jpg')))
        self.assertFalse(os.path.exists(os.path.join(self.folder, '2.jpg')))


if __name__ == '__main__':
    unittest.main()
