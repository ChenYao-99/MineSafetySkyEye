import unittest

from monitoring.trend import monitoring_status


CONTEXT = {
    'site_id': 'fixture_mine', 'slope_id': 'fixture_slope', 'sensor_id': 'fixture_radar',
    'geometry_id': 'fixture_line_of_sight', 'method': 'fixture_radar_rate',
    'metric': 'velocity', 'unit': 'mm/h',
}
CUTOFF = '2026-10-13T12:00:00Z'


def policy(**overrides):
    return {**CONTEXT, 'policy_id': 'fixture_only', 'approved': True,
            'approved_at': '2026-10-13T07:00:00Z', 'effective_at': '2026-10-13T08:00:00Z',
            'comparison': 'at_or_above', 'limit': 4.0, 'min_quality': .8,
            'min_observations': 3, 'min_duration_seconds': 7200,
            'max_gap_seconds': 3600, 'max_age_seconds': 3600, **overrides}


def observation(hour, **overrides):
    time = f'2026-10-13T{hour:02d}:00:00Z'
    return {**CONTEXT, 'observation_id': f'fixture_{hour}', 'observed_at': time,
            'available_at': time, 'value': 5.0, 'quality': .9, 'verified': True, **overrides}


class MonitoringTrendTests(unittest.TestCase):
    def replay(self, observations, *, as_of=CUTOFF, site_policy=None):
        return monitoring_status({'state': 'evidence_supported'}, as_of=as_of, observations=observations,
                                 site_policy=policy() if site_policy is None else site_policy)

    def test_optical_only_keeps_observability_and_review_separate(self):
        expected = {
            'observation_missing': 'request_observation', 'observed_no_candidate': 'none',
            'evidence_supported': 'investigate_candidate', 'insufficient_evidence': 'request_evidence_review',
        }
        for state, notification in expected.items():
            with self.subTest(state=state):
                result = monitoring_status({'state': state, 'confidence': 1, 'area_px': 99999})
                self.assertEqual(result['state'], state)
                self.assertEqual(result['notification'], notification)
                self.assertEqual(result['deformation']['state'], 'not_requested')

    def test_contiguous_threshold_crossing_is_simulated(self):
        result = self.replay([observation(11), observation(9), observation(10)])
        self.assertEqual(result['state'], 'simulated_deformation_escalation')
        self.assertEqual(result['notification'], 'simulated_escalation')
        self.assertEqual(result['optical_state'], 'evidence_supported')
        self.assertEqual(result['deformation']['observation_ids'], ['fixture_9', 'fixture_10', 'fixture_11'])
        self.assertEqual(result['deformation']['crossing_duration_seconds'], 7200)

    def test_direction_and_inclusive_boundary_are_site_specific(self):
        records = [observation(hour, value=-4.) for hour in (9, 10, 11)]
        result = self.replay(records, site_policy=policy(comparison='at_or_below', limit=-4.))
        self.assertEqual(result['state'], 'simulated_deformation_escalation')
        self.assertEqual(self.replay(records)['state'], 'evidence_supported')

    def test_future_and_delayed_records_do_not_change_earlier_replay(self):
        prefix = [observation(9), observation(10)]
        result = self.replay(prefix, as_of='2026-10-13T11:00:00+00:00')
        later = prefix + [observation(11, available_at='2026-10-13T12:00:00Z'),
                          {'available_at': '2026-10-13T13:00:00Z', 'observed_at': 'unreadable'}]
        self.assertEqual(self.replay(later, as_of='2026-10-13T11:00:00Z'), result)
        self.assertEqual(result['notification'], 'investigate_candidate')
        self.assertEqual(self.replay(later)['state'], 'simulated_deformation_escalation')

    def test_invalid_times_or_versions_fail_closed(self):
        records = [observation(i) for i in (9, 10, 11)]
        checks = [
            (self.replay(records, as_of='2026-10-13T12:00:00'), 'invalid_replay_or_policy_time'),
            (self.replay(records, site_policy=policy(approved=False)), 'site_policy_unapproved'),
            (self.replay(records, site_policy=policy(limit=float('nan'))), 'invalid_site_policy'),
            (self.replay(records, site_policy=policy(approved_at='2026-10-13T13:00:00Z')),
             'site_policy_not_yet_available'),
            (self.replay([*records, observation(12, available_at=records[-1]['available_at'])]),
             'observation_available_before_capture'),
        ]
        for result, reason in checks:
            with self.subTest(reason=reason):
                self.assertEqual(result['deformation']['reason'], reason)
                self.assertEqual(result['state'], 'evidence_supported')

    def test_early_records_do_not_count_under_later_policy(self):
        result = self.replay([observation(i) for i in (9, 10, 11)],
                             site_policy=policy(effective_at='2026-10-13T10:00:00Z'))
        self.assertEqual(result['state'], 'evidence_supported')
        self.assertEqual(result['deformation']['observation_ids'], ['fixture_10', 'fixture_11'])

    def test_duplicate_ingestion_does_not_create_persistence(self):
        result = self.replay([observation(9), observation(9), observation(10)],
                             as_of='2026-10-13T11:00:00Z')
        self.assertEqual(result['state'], 'evidence_supported')
        self.assertEqual(result['deformation']['observation_ids'], ['fixture_9', 'fixture_10'])
        duplicate_time = observation(10, observation_id='another_id', observed_at='2026-10-13T18:00:00+08:00')
        result = self.replay([observation(9), observation(10), duplicate_time, observation(11)])
        self.assertEqual(result['deformation']['reason'], 'duplicate_observation_time')
        result = self.replay([observation(9), observation(10), observation(9, value=6), observation(11)])
        self.assertEqual(result['deformation']['reason'], 'conflicting_observation_identity')

    def test_optical_measurements_cannot_become_deformation_evidence(self):
        for metric, unit in (('mask_area', 'm^2'), ('velocity', 'pixels/h')):
            with self.subTest(metric=metric, unit=unit):
                records = [observation(i, metric=metric, unit=unit) for i in (9, 10, 11)]
                result = self.replay(records, site_policy=policy(metric=metric, unit=unit))
                self.assertEqual(result['state'], 'evidence_supported')
                self.assertEqual(result['deformation']['reason'], 'unsupported_deformation_metric_or_unit')

    def test_mixed_measurement_context_blocks_escalation(self):
        for key in CONTEXT:
            with self.subTest(key=key):
                result = self.replay([observation(9), observation(10), observation(11, **{key: 'other'})])
                self.assertEqual(result['state'], 'evidence_supported')
                self.assertEqual(result['deformation']['reason'], 'mixed_measurement_context')

    def test_low_quality_staleness_and_gaps_do_not_count_as_continuous(self):
        checks = [
            ([observation(9), observation(10), observation(11, verified=1)], CUTOFF,
             'untrusted_observation_interrupts_series'),
            ([observation(9), observation(10, quality=.3), observation(11)], CUTOFF,
             'untrusted_observation_interrupts_series'),
            ([observation(8), observation(10), observation(11)], CUTOFF,
             'observation_gap_interrupts_series'),
            ([observation(9), observation(10), observation(11)], '2026-10-13T12:00:01Z',
             'latest_observation_stale'),
        ]
        for records, cutoff, reason in checks:
            with self.subTest(reason=reason):
                result = self.replay(records, as_of=cutoff)
                self.assertEqual(result['state'], 'evidence_supported')
                self.assertEqual(result['deformation']['reason'], reason)


if __name__ == '__main__':
    unittest.main()
