"""Verify the second detector call and its common native-pixel evidence."""

import base64
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import detector_service as service
from detector import LandslideDetector
from paired_revisit import decode_outside_change_mask, observed_change


class RevisitDetector(LandslideDetector):
    def __init__(self):
        self.threshold = .4
        self.patch_size = 32
        self.calls = []

    def detect_image(self, image, **kwargs):
        self.calls.append((image.copy(), kwargs))
        return np.full(image.shape[:2], float(len(self.calls) == 2), np.float32)


class PairedRevisitTests(unittest.TestCase):
    def setUp(self):
        self.client = service.app.test_client()
        self.detector = RevisitDetector()
        self.grid = {'crs': 'EPSG:32629', 'transform': [10, 0, 100, 0, -10, 200], 'width': 128, 'height': 128}
        self.image = np.random.default_rng(14).uniform(100, 200, (128, 128, 4)).astype(np.float32)
        self.common = np.ones((128, 128), bool)
        self.window = [60, 60, 88, 88]

    def request_pair(self, endpoint, payload, *, reserved=False, after=None):
        def meta(epoch, day, valid):
            return {'format': 'GeoTIFF', 'nir_source': 'measured', 'georeference': self.grid,
                    'acquisition_datetime': day, 'input_sha256': epoch, '_valid_mask': valid}

        first = meta('t1', '2019-01-07', np.ones_like(self.common))
        second = meta('t2', '2019-01-27', self.common)
        after = self.image + 5 if after is None else after
        with patch.object(service, '_prepare_upload', side_effect=[(self.image, first), (after, second)]), \
             patch.object(service, 'input_split', return_value={'reserved': reserved, 'case_id': 'fixture'}), \
             patch.object(service, '_load_upload_detector', return_value=(self.detector, 'minmax', 1)) as load:
            response = self.client.post(endpoint, json=payload)
            if response.status_code != 200:
                load.assert_not_called()
        return response

    def revisit(self, *, reserved=False, after=None, active=False, outside_mask=None):
        payload = {'window': self.window, 'revisit_previews': True, 'active_search': active}
        if outside_mask is not None:
            payload['outside_change_mask'] = outside_mask
        return self.request_pair('/api/revisit_compare', payload, reserved=reserved, after=after)

    def test_revisit_uses_64_pixel_sliding_windows_and_keeps_score_support(self):
        self.common[:, 64:66] = False
        response = self.revisit()
        self.assertEqual(response.status_code, 200, response.get_json())
        body = response.get_json()
        self.assertEqual(body['context_window'], [28, 28, 120, 120])
        self.assertEqual(body['stats'], {'scope_pixels': 784, 'valid_pixels': 728, 't1_candidate_pixels': 0,
                                         't2_candidate_pixels': 728, 'added_candidate_pixels': 728})
        self.assertEqual(len(self.detector.calls), 2)
        for image, settings in self.detector.calls:
            self.assertEqual(image.shape, (92, 92, 4))
            self.assertEqual((settings['window_size'], settings['stride']), (64, 32))
        preview = cv2.imdecode(np.frombuffer(base64.b64decode(body['added_preview_b64']), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(preview.shape, (28, 28, 3))
        self.assertFalse(preview[:, 4:6].any())
        self.assertNotIn('added_regions', body)

    def test_unobserved_roi_and_outside_window_do_not_start_inference(self):
        self.common[60:88, 60:88] = False
        self.assertEqual(self.revisit().get_json()['inference_status'], 'revisit_not_admissible')
        self.window = [110, 110, 140, 140]
        self.assertEqual(self.revisit().status_code, 400)
        self.assertEqual(self.detector.calls, [])

    def test_revisit_protects_reserved_data(self):
        response = self.revisit(reserved=True, active=True)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.get_json()['inference_status'], 'reserved_test_protected')
        self.assertEqual(self.detector.calls, [])

    def test_active_compare_proposes_change_even_with_empty_model_masks(self):
        after = self.image + 5
        after[60:88, 72:88] += 200
        payload = {'offer_revisit': True, 'model_tag': 'mine'}
        empty = np.zeros(self.image.shape[:2], np.float32)
        with patch.object(self.detector, 'detect_image', return_value=empty):
            legacy = self.request_pair('/api/compare', payload, after=after)
            active = self.request_pair('/api/compare', {**payload, 'offer_active_search': True}, after=after)
        self.assertEqual(legacy.status_code, 200, legacy.get_json())
        self.assertEqual(active.status_code, 200, active.get_json())
        self.assertEqual(legacy.get_json()['revisit_options'], [])
        self.assertNotIn('active_search', legacy.get_json())
        result = active.get_json()
        self.assertEqual(result['stats']['n_added_regions'], 0)
        self.assertEqual(result['active_search']['status'], 'evaluated')
        self.assertEqual(result['active_search']['outside_mask_options'], 1)
        candidate = result['revisit_options'][0]
        self.assertEqual(candidate['source'], 'change_outside_mask')
        self.assertEqual(candidate['baseline']['added_candidate_pixels'], 0)
        self.assertEqual(candidate['change_pixels'], 448)
        self.assertEqual(candidate['change_bbox'], [72, 60, 88, 88])
        self.assertEqual(candidate['outside_change_pixels'], 448)
        self.window = candidate['window']
        replay = self.revisit(active=True, after=after, outside_mask=candidate['outside_change_mask'])
        self.assertEqual(replay.status_code, 200, replay.get_json())
        result = replay.get_json()
        self.assertTrue(result['outside_change_mask_validated'])
        self.assertEqual(result['outside_change_pixels'], 448)
        self.assertEqual(sum(region['outside_initial_overlap_pixels'] for region in result['added_regions']), 448)

    def test_active_change_ignores_global_gain_and_change_hidden_in_missing_observation(self):
        after = self.image * 1.1 + 12
        self.common[55:95, 65:105] = False
        after[60:88, 72:88] += 200
        _, changed, info = observed_change(self.image, after, self.common)
        self.assertEqual(info['status'], 'evaluated', info)
        self.assertEqual(info['observed_change_pixels'], 0)
        self.assertFalse(changed.any())

    def test_active_change_quarantines_a_coherent_shift(self):
        after = np.roll(self.image, (3, -4), axis=(0, 1))
        _, changed, info = observed_change(self.image, after, self.common)
        self.assertIsNone(changed)
        self.assertEqual(info['reason'], 'coherent_scene_displacement', info)

    def test_active_regions_preserve_raster_edges_and_overlap(self):
        from rasterio.features import rasterize
        from rasterio.transform import Affine

        after = self.image + 5
        after[60:88, 72:88] += 200
        self.common[:, 64:66] = False
        self.common[68:70, 75:77] = False
        response = self.revisit(after=after, active=True)
        self.assertEqual(response.status_code, 200, response.get_json())
        body = response.get_json()
        self.assertEqual(body['added_regions_crs'], self.grid['crs'])
        self.assertFalse(body['added_regions_truncated'])
        records = body['added_regions']
        self.assertEqual(len(records), 2)
        self.assertEqual(sum(region['area_px'] for region in records), body['stats']['added_candidate_pixels'])
        self.assertEqual(records[0]['bbox'], [66, 60, 88, 88])
        self.assertEqual(len(records[0]['geometry']['coordinates']), 2)
        _, changed, _ = observed_change(self.image, after, self.common)
        self.assertEqual(sum(region['change_overlap_pixels'] for region in records), changed[60:88, 60:88].sum())
        self.assertFalse(body['outside_change_mask_validated'])
        transform = Affine(10, 0, 700, 0, -10, -400)
        filled = rasterize([(region['geometry'], 1) for region in records], out_shape=(28, 28), transform=transform)
        np.testing.assert_array_equal(filled.astype(bool), self.common[60:88, 60:88])

    def test_active_revisit_rejects_outside_mask_beyond_change_support_before_inference(self):
        count = (88 - 60) ** 2
        claimed = base64.b64encode(np.packbits(np.ones(count, bool))).decode('ascii')
        response = self.revisit(active=True, outside_mask=claimed)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()['inference_status'], 'revisit_not_admissible')
        self.assertEqual(self.detector.calls, [])

    def test_outside_change_decoder_requires_zero_tail_padding(self):
        support = np.ones((2, 3), dtype=bool)
        np.testing.assert_array_equal(decode_outside_change_mask('/A==', support), support)
        with self.assertRaisesRegex(ValueError, '非零填充位'):
            decode_outside_change_mask('/Q==', support)


if __name__ == '__main__':
    unittest.main()
