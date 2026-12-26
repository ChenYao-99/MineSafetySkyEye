"""Malformed API requests must fail before any detector or cloud work."""
import os
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['YOLO_AUTOINSTALL'] = 'false'
import backend as service
from archive_test_support import isolate_archive


class RequestValidation(unittest.TestCase):
    def setUp(self):
        isolate_archive(self,service)
        self.client = service.app.test_client()

    def test_primitive_types_rejected_before_expensive_work(self):
        with patch.object(service, 'detector_request', side_effect=AssertionError('must not proxy')), \
             patch.object(service, 'analyze_with_agents', side_effect=AssertionError('must not call cloud')):
            for endpoint, data in [('/api/pipeline', {'num': 'bad'}), ('/api/pipeline', {'sample_index': True}),
                                   ('/api/pipeline', {'fuse': 'false'}), ('/api/knowledge', {'query': {}}),
                                   ('/api/analyze', {'question': []}), ('/api/pipeline_upload', {'image': {}}),
                                   ('/api/pipeline_compare', {'image_t1': 3, 'image_t2': 'image'}),
                                   ('/api/monitor_compare', {'image_t1': '', 'backup_images_t2': {}})]:
                with self.subTest(endpoint=endpoint, data=data):
                    self.assertEqual(self.client.post(endpoint, json=data).status_code, 400)

    def test_monitoring_backend_runs_both_accepted_actions_through_detector_proxy(self):
        from test_paired_replan import PairedReplanTests

        detector_fixture = PairedReplanTests()
        detector_fixture.setUp()

        def proxy(route, payload):
            status, result = detector_fixture.tool(route, payload)
            return result if status == 200 else {**result, 'error': 'low coverage', 'status_code': status}

        def decide(stage, _):
            return {'status': 'complete', 'action': {'pair': 'backup_t2_1', 'revisit': 'roi_2'}[stage]}

        with patch.object(service, 'detector_request', side_effect=proxy), \
             patch.object(service, 'LOCAL_FACTS_ONLY', False), \
             patch('monitoring.agent_policy.live_decision', side_effect=decide) as model:
            response = self.client.post('/api/monitor_compare', json={
                'policy': 'agents', 'image_t1': 'Zml4ZWRfdDE=', 'image_t2': 'bG93',
                'backup_images_t2': ['YmV0dGVy', 'YmVzdA=='],
            })

        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual([call.args[0] for call in model.call_args_list], ['pair', 'revisit'])
        self.assertEqual(result['revisit']['selected_roi'], 'roi_2')
        self.assertEqual(result['revisit']['follow_up_added_preview_b64'], 'UE5H')
        self.assertEqual(detector_fixture.calls[-1], ('/api/revisit_compare', b'fixed_t1', b'better'))

    def test_local_facts_mode_refuses_cloud_monitoring_before_proxy(self):
        with patch.object(service, 'LOCAL_FACTS_ONLY', True), \
             patch.object(service, 'detector_request', side_effect=AssertionError('must not proxy')):
            for policy in ('agents', 'active_agents'):
                response = self.client.post('/api/monitor_compare', json={'policy': policy})
                self.assertEqual(response.status_code, 409)

    def test_active_agent_action_triggers_outside_mask_revisit(self):
        from test_active_detection import ActiveDetectionTests

        fixture = ActiveDetectionTests()
        fixture.setUp()

        def proxy(route, payload):
            status, result = fixture.tool(route, payload)
            return result if status == 200 else {**result, 'error': 'inspection rejected', 'status_code': status}

        payload = {'policy': 'active_agents', 'image_t1': 'Zml4ZWRfdDE=', 'image_t2': 'YmVzdA=='}
        with patch.object(service, 'detector_request', side_effect=proxy), \
             patch.object(service, 'LOCAL_FACTS_ONLY', False), \
             patch('monitoring.agent_policy.live_decision', return_value={'status': 'complete', 'action': 'roi_2'}) as model:
            response = self.client.post('/api/monitor_compare', json=payload)
        result = response.get_json()
        self.assertEqual(response.status_code, 200, result)
        self.assertEqual(model.call_args.args[0], 'active_revisit')
        self.assertTrue(all('outside_change_mask' not in row and 'window' not in row
                            for row in model.call_args.args[1]))
        self.assertEqual(result['revisit']['source'], 'change_outside_mask')
        self.assertEqual(result['active_assessment']['supported_outside_initial_pixels'], 4)

    def test_oversized_requests_are_json_413(self):
        with patch.dict(service.app.config, {'MAX_CONTENT_LENGTH': 32}), \
             patch.object(service, 'detector_request', side_effect=AssertionError('must not proxy')):
            response = self.client.post('/api/detect_upload', json={'image': 'A' * 64})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.get_json()['max_request_bytes'], 32)

    def test_missing_selected_sample_does_not_fall_back_to_other_sample(self):
        response_data = {'samples': [{'index': 2, 'risk_level': 'red'}]}
        with patch.object(service, 'detector_request', return_value=response_data) as detector, \
             patch.object(service, 'analyze_with_agents', side_effect=AssertionError('must not analyze a different sample')):
            response = self.client.post('/api/pipeline', json={'sample_index': 9})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(detector.call_args.args[1]['start'], 9)
        self.assertEqual(detector.call_args.args[1]['num'], 1)
        self.assertNotIn('detection', response.get_json())

    def test_unexpected_server_failure_is_json_and_does_not_expose_diagnostics(self):
        with patch.object(service.case_archive,'list_cases',side_effect=RuntimeError('PRIVATE_PROVIDER_DIAGNOSTIC')):
            response=self.client.get('/api/cases')
        self.assertEqual(response.status_code,500);self.assertEqual(response.get_json()['status_code'],500)
        self.assertNotIn('PRIVATE_PROVIDER_DIAGNOSTIC',response.get_data(as_text=True))


if __name__ == '__main__':
    unittest.main(verbosity=2)
