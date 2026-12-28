"""Check which external attributes and footprints reach the merged buildings."""
import unittest
from unittest.mock import patch

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from openfacades.footprint import harmonize_buildings
from openfacades.footprint.downloader import BuildingDataDownloader


def buildings(rows):
    """Rows with an 'x' range in metres become 20 m deep rectangles."""
    shapes = [box(500000 + row['x'][0], 5300000, 500000 + row['x'][1], 5300020) for row in rows]
    values = [{key: value for key, value in row.items() if key != 'x'} for row in rows]
    return gpd.GeoDataFrame(values, geometry=shapes, crs=32632).to_crs(4326)


def floors(osm, external):
    merged = harmonize_buildings(osm, external)
    return dict(zip(merged.building_id.astype(str), merged.building_floor))


class FootprintTests(unittest.TestCase):
    def setUp(self):
        self.osm = buildings([{'building_id': 'o', 'building_type': 'yes', 'building_floor': None, 'x': (0, 20)}])

    def external(self, x, **values):
        return buildings([{'building_id': 'e', 'building_type': 'office', 'building_floor': 30., 'x': x, **values}])

    def test_attributes_need_90_percent_coverage_of_the_osm_building(self):
        self.assertEqual(floors(self.osm, self.external((1, 21)))['o'], 30)
        for x in ((19, 39), (0, 10), (3, 23)):
            with self.subTest(x=x):
                self.assertTrue(np.isnan(floors(self.osm, self.external(x))['o']))

    def test_underground_flag_is_downloaded_and_applied(self):
        raw = buildings([{'id': name, 'num_floors': 2., 'is_underground': flag, 'x': (x, x + 20)}
                         for name, flag, x in (('above', False, 50), ('below', True, 100), ('unknown', None, 150))])
        with patch('openfacades.footprint.downloader.core.geodataframe', return_value=raw):
            external = BuildingDataDownloader('overture').download_buildings([0, 0, 1, 1])
        self.assertEqual(set(floors(self.osm, external)), {'o', 'above', 'unknown'})


if __name__ == '__main__':
    unittest.main()
