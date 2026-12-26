"""Decision and evidence gates for the optional paired replan route."""

import base64
from datetime import date
import hashlib
import unittest

from monitoring.paired_replan import run_paired_replan


class PairedReplanTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.corrupt_support = False
        self.corrupt_revisit = None
        self.revisit_requests = []
        self.windows = [
            {'id': f'roi_{i}', 'change': 'added', 'area_px': 4, 'window': [i, i, i + 3, i + 3],
             'context_window': [0, 0, 10, 10], 'added_preview_b64': 'UE5H',
             'baseline': {'valid_pixels': 9, 'scope_pixels': 9, 'added_candidate_pixels': 5 - i}}
            for i in (1, 2)
        ]
        self.scenes = {
            b'low': (50, '2019-01-27', 100, 'measured'),
            b'better': (75, '2019-01-27', 100, 'measured'),
            b'best': (90, '2019-01-27', 100, 'measured'),
            b'later': (100, '2019-01-28', 100, 'measured'),
            b'other_grid': (100, '2019-01-27', 200, 'measured'),
            b'other_bands': (100, '2019-01-27', 100, 'red_proxy'),
        }

    def tool(self, route, payload):
        t1 = base64.b64decode(payload['image_t1'])
        t2 = base64.b64decode(payload['image_t2'])
        self.calls.append((route, t1, t2))
        if t2 == b'reserved':
            return 409, {'inference_status': 'reserved_test_protected'}
        pixels, day, origin, bands = self.scenes[t2]
        grid = {'crs': 'EPSG:32629', 'transform': [10, 0, origin, 0, -10, 100],
                'width': 10, 'height': 10}
        inputs = {
            epoch: {'sha256': hashlib.sha256(data).hexdigest(), 'acquisition_datetime': timestamp,
                    'nir_source': kind}
            for epoch, data, timestamp, kind in
            [('t1', t1, '2019-01-07', 'measured'), ('t2', t2, day, bands)]
        }
        observation = {'grid': grid, 'inputs': inputs, 'common_valid_ratio': pixels / 100,
                       'scope_pixels': 100, 'common_valid_pixels': pixels,
                       'chronology': {'status': 'provided_order_checked'}}
        if route == '/api/inspect_compare':
            return (400 if pixels < 60 else 200), {
                'status': 'insufficient_common_observation' if pixels < 60 else 'ready',
                'observation': observation,
            }
        model = {'threshold': .4, 'artifact': {'weights_sha256': 'fixture-weights'}}
        if route == '/api/revisit_compare':
            self.revisit_requests.append(payload)
            window = next(item for item in self.windows if item['window'] == payload['window'])
            reply = {'status': 'completed', 'window_size': 64, 'window': window['window'],
                     'context_window': window['context_window'], 'observation': observation, 'model_info': model,
                     'stats': {**window['baseline'], 'added_candidate_pixels': 1}, 'added_preview_b64': 'UE5H'}
            if self.corrupt_revisit == 'weights':
                reply['model_info'] = {'threshold': .4, 'artifact': {'weights_sha256': 'other-weights'}}
            if self.corrupt_revisit == 'support':
                reply['stats']['valid_pixels'] -= 1
            if self.corrupt_revisit == 'context':
                reply['context_window'] = [1, 1, 10, 10]
            return 200, reply
        body = {
            'model_tag': 'mine', 'size': [10, 10], 'threshold': .4,
            'model_info': model, 'change_overlay_b64': 'UE5H',
            'stats': {'ratio_basis': 'common_observed_pixels',
                      'valid_pixels': pixels - int(self.corrupt_support)},
            'registration': {'raster_grids_checked': True, 'valid_ratio': pixels / 100},
            'band_meta': {name: {**meta, 'input_sha256': meta['sha256'], 'georeference': grid}
                          for name, meta in inputs.items()},
        }
        if payload.get('offer_revisit'):
            body['revisit_options'] = self.windows
        return 200, body

    def run_replan(self, t2=b'low', options=(), **kwargs):
        return run_paired_replan(self.tool, b'fixed_t1', t2, options, **kwargs)

    def test_selects_best_compatible_t2_and_calls_one_detection(self):
        result = self.run_replan(options=[b'later', b'better', b'other_grid', b'other_bands', b'best'])
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['compare_calls'], 1)
        self.assertEqual(self.calls[-1], ('/api/compare', b'fixed_t1', b'best'))

    def test_explicit_window_permits_valid_alternate_day(self):
        result = self.run_replan(options=[b'later', b'best'],
                                 t2_window=(date(2019, 1, 27), date(2019, 1, 28)))
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(self.calls[-1], ('/api/compare', b'fixed_t1', b'later'))

    def test_no_valid_backup_stops_without_detection(self):
        result = self.run_replan(options=[b'low', b'later', b'other_grid'])
        self.assertEqual((result['status'], result['compare_calls']), ('needs_data', 0))

    def test_reserved_input_stops_before_any_alternate_or_detection(self):
        result = self.run_replan(t2=b'reserved', options=[b'best'])
        self.assertEqual((result['status'], result['compare_calls']), ('blocked', 0))
        self.assertEqual(len(self.calls), 1)

    def test_supplied_selector_cannot_bypass_eligibility(self):
        result = self.run_replan(options=[b'later', b'best'], select_t2=lambda options: 'backup_t2_1')
        self.assertEqual((result['reason'], result['compare_calls']),
                         ('selector_returned_ineligible_backup', 0))

    def test_detection_result_with_different_support_is_blocked(self):
        self.corrupt_support = True
        result = self.run_replan(t2=b'best', options=[b'better'])
        self.assertEqual((result['status'], result['compare_calls']), ('blocked', 1))
        self.assertNotIn('comparison', result)
        self.assertEqual(len(self.calls), 2)

    def test_actions_change_the_actual_pair_and_revisit_requests(self):
        result = self.run_replan(options=[b'better', b'best'], select_t2=lambda _: 'backup_t2_1',
                                 select_revisit=lambda _: 'roi_2', include_previews=True)
        self.assertEqual((result['status'], result['compare_calls'], result['revisit_calls']), ('complete', 1, 1))
        self.assertEqual(self.calls[-2:], [('/api/compare', b'fixed_t1', b'better'),
                                          ('/api/revisit_compare', b'fixed_t1', b'better')])
        self.assertEqual(self.revisit_requests[0]['window'], self.windows[1]['window'])
        self.assertEqual(result['revisit']['baseline']['added_candidate_pixels'], 3)
        self.assertEqual(result['revisit']['follow_up']['added_candidate_pixels'], 1)
        self.assertTrue(result['revisit']['requires_human_review'])
        self.assertEqual(result['revisit']['follow_up_added_preview_b64'], 'UE5H')

    def test_revisit_can_stop_or_reject_an_outside_action_without_inference(self):
        for action, expected in (('skip', 'complete'), ('roi_9', 'blocked')):
            with self.subTest(action=action):
                result = self.run_replan(t2=b'best', select_revisit=lambda _: action)
                self.assertEqual((result['status'], result['compare_calls'], result['revisit_calls']),
                                 (expected, 1, 0))
                self.assertIn('comparison', result)
                self.assertNotIn('revisit', result)

    def test_changed_revisit_context_weights_or_observed_support_is_rejected(self):
        for field in ('context', 'weights', 'support'):
            with self.subTest(field=field):
                self.corrupt_revisit = field
                result = self.run_replan(t2=b'best', select_revisit=lambda _: 'roi_1')
                self.assertEqual(result['reason'], 'revisit_result_does_not_match_initial_evidence')
                self.assertIn('comparison', result)
                self.assertNotIn('revisit', result)


if __name__ == '__main__':
    unittest.main()
