"""Exercise the action, evidence and notification contract without a provider."""

import unittest

from monitoring.paired_replan import run_paired_replan
import test_paired_replan


class ActiveDetectionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_paired_replan.PairedReplanTests()
        self.fixture.setUp()
        self.revisit = self.fixture.windows[1]
        for row in self.fixture.windows:
            row.update(source='model_candidate', change_pixels=1, change_strength=.3,
                       outside_change_mask='+AA=', outside_change_pixels=5)
        self.revisit.update(source='change_outside_mask', change_pixels=5, change_strength=.8)
        self.revisit['baseline']['added_candidate_pixels'] = 0
        self.change = {'status': 'evaluated', 'reason': 'change_measured'}
        self.overlap = 4
        self.corrupt_change = False
        self.empty_search = False

    def tool(self, route, payload):
        status, body = self.fixture.tool(route, payload)
        if status == 200 and payload.get('offer_active_search'):
            body['active_search'] = self.change
            body['stats'].update(n_added_regions=0, n_expanded_regions=0)
            if self.empty_search:
                body['revisit_options'] = []
        if status == 200 and route == '/api/revisit_compare' and payload.get('active_search'):
            body['active_search'] = ({'status': 'insufficient_evidence'} if self.corrupt_change else self.change)
            body['added_regions_crs'] = 'EPSG:32629'
            body['added_regions_truncated'] = False
            body['outside_change_mask_validated'] = True
            body['outside_change_pixels'] = self.revisit['outside_change_pixels']
            body['stats']['added_candidate_pixels'] = 6
            body['added_regions'] = [{'bbox': [2, 2, 4, 5], 'area_px': 6, 'change_overlap_pixels': self.overlap,
                                      'outside_initial_overlap_pixels': self.overlap,
                                      'geometry': {'type': 'Polygon', 'coordinates': [[
                                          [120, 80], [140, 80], [140, 50], [120, 50], [120, 80],
                                      ]]}}]
        return status, body

    def run_active(self, after=b'best', **kwargs):
        return run_paired_replan(self.tool, b'fixed_t1', after, active_search=True, **kwargs)

    def test_change_outside_initial_mask_drives_real_action_and_candidate_status(self):
        result = self.run_active()
        self.assertEqual((result['compare_calls'], result['revisit_calls']), (1, 1))
        self.assertEqual(result['revisit']['source'], 'change_outside_mask')
        self.assertEqual(result['revisit']['selected_roi'], 'roi_2')
        self.assertEqual(self.fixture.revisit_requests[0]['window'], self.revisit['window'])
        self.assertEqual(self.fixture.revisit_requests[0]['outside_change_mask'], '+AA=')
        self.assertEqual(result['active_assessment']['state'], 'evidence_supported')
        self.assertEqual(result['active_assessment']['regions'][0]['bbox'], [2, 2, 4, 5])
        self.assertEqual(result['active_assessment']['supported_outside_initial_pixels'], 4)
        self.assertNotIn('outside_change_mask', str(result))
        self.assertEqual(result['monitoring_status']['notification'], 'investigate_candidate')

    def test_revisit_without_change_overlap_does_not_confirm_evidence(self):
        self.overlap = 0
        result = self.run_active()
        self.assertEqual(result['active_assessment']['state'], 'insufficient_evidence')
        self.assertEqual(result['active_assessment']['regions'], [])
        self.assertEqual(result['monitoring_status']['notification'], 'request_evidence_review')

    def test_changed_change_receipt_is_blocked(self):
        self.corrupt_change = True
        result = self.run_active()
        self.assertEqual((result['status'], result['reason']), ('blocked', 'revisit_region_evidence_invalid'))
        self.assertEqual(result['active_assessment']['regions'], [])

    def test_observation_gap_is_distinct_from_observed_no_candidate(self):
        self.empty_search = True
        observed = self.run_active()
        missing = self.run_active(after=b'low')
        self.assertEqual(observed['active_assessment']['state'], 'observed_no_candidate')
        self.assertEqual(missing['active_assessment']['state'], 'observation_missing')
        self.assertEqual(missing['compare_calls'], 0)

    def test_failed_change_analysis_does_not_claim_observed_absence(self):
        self.change = {'status': 'insufficient_evidence', 'reason': 'registration_unverified'}
        self.empty_search = True
        result = self.run_active()
        self.assertEqual(result['active_assessment']['state'], 'insufficient_evidence')


if __name__ == '__main__':
    unittest.main()
