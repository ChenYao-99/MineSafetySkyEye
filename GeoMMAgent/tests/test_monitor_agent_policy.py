"""Check the actual CAMEL provider request without contacting DashScope."""

import json
import os
import unittest
from unittest.mock import patch

import httpx

from monitoring import agent_policy


class MonitorAgentPolicyTests(unittest.TestCase):
    def decide(self, stage, options, reply, status=200):
        self.requests = []

        def provider(request):
            self.requests.append(request)
            return httpx.Response(status, json=reply)

        with patch.dict(os.environ, {
            'QWEN_BASE_URL': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'QWEN_API_KEY': 'local-fixture',
        }), patch.object(agent_policy, 'load_dotenv'):
            return agent_policy.live_decision(stage, options, transport=httpx.MockTransport(provider))

    @staticmethod
    def completion(content):
        return {
            'id': 'fixture', 'object': 'chat.completion', 'created': 0, 'model': 'qwen3-vl-plus',
            'choices': [{'index': 0, 'finish_reason': 'stop',
                         'message': {'role': 'assistant', 'content': content}}],
        }

    def test_revisit_role_sends_only_the_allowed_facts_and_reads_action(self):
        facts = [{'id': 'roi_2', 'area_px': 132, 'added_candidate_pixels': 60, 'scope_pixels': 240,
                  'source_path': 'private-fixture.tif', 'coordinates': [123.1, 45.5]}]
        result = self.decide('revisit', facts, self.completion('roi_2'))
        self.assertEqual((result['status'], result['role'], result['action']),
                         ('complete', 'DetectionReviewAgent', 'roi_2'))
        self.assertEqual((result['http_requests'], result['http_status'], len(self.requests)), (1, 200, 1))
        self.assertEqual(result['evidence'], [{'id': 'roi_2', 'area_px': 132, 'added_candidate_pixels': 60}])
        wire = json.loads(self.requests[0].content)
        self.assertNotIn('tools', wire)
        sent = json.dumps(wire['messages'])
        for private in ('scope_pixels', 'source_path', 'private-fixture.tif', 'coordinates'):
            self.assertNotIn(private, sent)
        self.assertIn('added_candidate_pixels', sent)

    def test_pair_role_cannot_choose_an_alias_outside_the_list(self):
        result = self.decide('pair', [{'id': 'backup_t2_2', 'common_valid_ratio': .98, 'date': '2019-01-27'}],
                             self.completion('backup_t2_1'))
        self.assertEqual((result['status'], result['http_status'], len(self.requests)), ('blocked', 200, 1))
        self.assertIn('invalid_monitoring_action', result['validation_errors'])
        self.assertNotIn('2019-01-27', self.requests[0].content.decode())

    def test_active_role_uses_change_facts_without_local_spatial_payload(self):
        facts = [{'id': 'roi_1', 'area_px': 21, 'added_candidate_pixels': 0,
                  'source': 'change_outside_mask', 'change_pixels': 15, 'valid_pixels': 30,
                  'change_strength': .66, 'outside_change_mask': 'LOCAL-MASK-FIXTURE',
                  'window': [101, 102, 106, 108]}]
        result = self.decide('active_revisit', facts, self.completion('roi_1'))
        self.assertEqual((result['status'], result['role'], result['action']),
                         ('complete', 'ActiveDetectionAgent', 'roi_1'))
        self.assertEqual(len(self.requests), 1)
        wire = json.loads(self.requests[0].content)
        sent = json.dumps(wire['messages'])
        self.assertIn('change_outside_mask', sent)
        self.assertNotIn('LOCAL-MASK-FIXTURE', sent)
        self.assertNotIn('outside_change_mask', sent)
        self.assertNotIn('"window"', sent)

    def test_provider_error_does_not_retry_or_leak_error_body(self):
        result = self.decide('revisit', [{'id': 'roi_1', 'area_px': 125, 'added_candidate_pixels': 88}],
                             {'error': {'message': 'private-provider-detail'}}, status=429)
        self.assertEqual((result['status'], result['http_status'], len(self.requests)), ('blocked', 429, 1))
        self.assertNotIn('private-provider-detail', json.dumps(result))


if __name__ == '__main__':
    unittest.main()
