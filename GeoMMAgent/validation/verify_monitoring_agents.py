"""Compare bounded rule and GeoMMAgent actions on the same development inputs."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

from verify_paired_replan import DEV_CASE, DETECTOR, ROOT, mask_right_columns
from monitoring.paired_replan import local_detector_transport, run_paired_replan, select_revisit_by_added_pixels


class DecisionClient:
    """Only the GeoMMAgent environment gets the text-only decision task."""

    def __init__(self, python):
        self.python = python
        self.attempts = []

    def choose(self, stage, facts):
        if len(self.attempts) >= 6:
            raise RuntimeError('Acceptance request allowance exhausted')
        info = {'stage': stage, 'max_http_requests': 1}
        self.attempts.append(info)
        try:
            result = subprocess.run(
                [str(self.python), '-B', str(ROOT / 'monitoring/agent_policy.py'), stage],
                input=json.dumps(facts, ensure_ascii=True), capture_output=True, encoding='utf-8',
                cwd=ROOT, timeout=80, env={**os.environ, 'PYTHONIOENCODING': 'utf-8',
                                           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            if result.returncode:
                info['worker_exit_code'] = result.returncode
                info['worker_error_types'] = sorted(set(re.findall(r'\b[A-Za-z]+(?:Error|Exception)\b',
                                                                   result.stderr)))
                raise RuntimeError('Decision process failed')
            records = [line.removeprefix('DECISION_JSON ') for line in result.stdout.splitlines()
                       if line.startswith('DECISION_JSON ')]
            if len(records) != 1:
                info['worker_error'] = 'missing_or_duplicate_decision_record'
                raise RuntimeError('Decision response could not be identified')
            answer = json.loads(records[0])
            if answer.get('http_requests') not in (0, 1):
                raise RuntimeError('Decision request count unavailable')
            info.update(answer)
            if answer.get('status') != 'complete' or answer['http_requests'] != 1:
                raise RuntimeError('Decision did not complete successfully')
            return answer['action']
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            info['transport_error_type'] = type(exc).__name__
            raise RuntimeError('Decision transport failed') from exc


def check(online, agent_python, accepted_pair=None):
    t1 = (DEV_CASE / 'pre_BGRN_10m.tif').read_bytes()
    t2 = (DEV_CASE / 'post_BGRN_10m.tif').read_bytes()
    primary = mask_right_columns(t2, .5)
    backups = [mask_right_columns(t2, .7), t2]
    if accepted_pair is not None:
        image_hashes = [hashlib.sha256(raw).hexdigest() for raw in (t1, primary, *backups)]
        if accepted_pair.get('image_hashes') != image_hashes:
            raise ValueError('Prior decision used different image bytes')
    transport = local_detector_transport(DETECTOR)
    import detector_service

    prediction = detector_service.LandslideDetector.detect_image
    runs = []

    def record(detector, image, **kwargs):
        value = prediction(detector, image, **kwargs)
        runs.append({'device': str(detector.device), 'input_shape': list(image.shape[:2]),
                     'window_size': kwargs.get('window_size') or detector.patch_size})
        return value

    with patch.object(detector_service.LandslideDetector, 'detect_image', record):
        baseline = run_paired_replan(transport, t1, primary, backups, select_revisit=select_revisit_by_added_pixels)
        assert baseline['status'] == 'complete' and baseline['revisit_calls'] == 1, baseline
        assert [run['window_size'] for run in runs] == [32, 32, 64, 64]
        result = {'case': 'Las Cruces, observed development data with controlled missing pixels',
                  'rule_baseline': baseline, 'rule_inferences': runs.copy()}

        if online:
            client = DecisionClient(agent_python)
            runs.clear()
            def select_pair(facts):
                if accepted_pair is None:
                    return client.choose('pair', facts)
                decision = accepted_pair['decision']
                evidence = [{'id': row['id'], 'common_valid_ratio': row['common_valid_ratio']}
                            for row in facts]
                if (decision.get('role') != 'ObservationPlanningAgent'
                        or decision.get('status') != 'complete'
                        or decision.get('http_requests') != 1
                        or decision.get('evidence') != evidence):
                    raise ValueError('Prior observation decision does not match this trial')
                return decision['action']

            outcome = run_paired_replan(
                transport, t1, primary, backups,
                select_t2=select_pair,
                select_revisit=lambda facts: client.choose('revisit', facts),
            )
            result.update(agent_route=outcome, agent_inferences=runs.copy(),
                          outbound_attempts=client.attempts, resumed_pair_decision=accepted_pair)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--online', action='store_true',
                        help='Run the text-only DashScope decisions on this development fixture.')
    parser.add_argument('--agent-python', default='D:/Miniconda3/envs/GeoMMA/python.exe', type=Path)
    parser.add_argument('--accepted-pair', type=Path,
                        help='Resume after a verified online pair decision on these exact options.')
    args = parser.parse_args()
    if args.accepted_pair and not args.online:
        parser.error('--accepted-pair requires --online')
    pair = json.loads(args.accepted_pair.read_text(encoding='utf-8')) if args.accepted_pair else None
    with redirect_stdout(sys.stderr):
        receipt = check(args.online, args.agent_python, pair)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
