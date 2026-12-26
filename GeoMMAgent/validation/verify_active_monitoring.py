"""Exercise active search on public development pairs with the real local detector."""

import argparse
import base64
from contextlib import redirect_stdout
import json
import sys
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window

from verify_paired_replan import DEV_CASE, DETECTOR, mask_right_columns
from monitoring.paired_replan import local_detector_transport, run_paired_replan, select_revisit_by_added_pixels


CASES = ('LasCruces', 'Hpakant', 'Amyntaio', 'Xinjing')


def summarize(result):
    comparison = (result.get('comparison') or {}).get('observation', {})
    revisit = result.get('revisit') or {}
    assessment = result.get('active_assessment') or {}
    return {
        'status': result['status'], 'reason': result['reason'],
        'compare_calls': result['compare_calls'], 'revisit_calls': result['revisit_calls'],
        'selected_t2': next((step['selected_t2'] for step in result['trace'] if 'selected_t2' in step), None),
        'original_common_coverage': result['trace'][0]['observation'].get('common_valid_ratio'),
        'selected_common_coverage': comparison.get('common_valid_ratio'),
        'active_search_status': (result.get('active_search') or {}).get('status'),
        'revisit': {key: value for key, value in revisit.items() if key in (
            'selected_roi', 'source', 'window', 'context_window', 'window_size', 'baseline', 'follow_up',
            'outside_change_pixels', 'added_regions_truncated')},
        'assessment': {key: value for key, value in assessment.items() if key != 'regions'},
        'supported_region_count': len(assessment.get('regions', [])),
        'notification': (result.get('monitoring_status') or {}).get('notification'),
    }


def audit_partial_reference(path, result, packet):
    """Count only supported, initially missed pixels after all decisions have completed."""
    assessment = result.get('active_assessment', {})
    count = assessment.get('supported_outside_initial_pixels', 0)
    label_path = path / 'partial_labels.tif'
    if not count or not packet or not label_path.is_file():
        return None
    x0, y0, x1, y1 = result['revisit']['window']
    width, height = x1 - x0, y1 - y0
    grid = result['comparison']['observation']['grid']
    window = Window(x0, y0, width, height)
    with rasterio.open(label_path) as labels:
        if ((labels.width, labels.height) != (grid['width'], grid['height'])
                or labels.crs != rasterio.crs.CRS.from_user_input(grid['crs'])
                or not np.allclose(tuple(labels.transform)[:6], grid['transform'], rtol=0, atol=1e-6)):
            return {'status': 'reference_grid_mismatch'}
        reference = labels.read(1, window=window)
        supported = rasterize([row['geometry'] for row in assessment['regions']],
                              out_shape=reference.shape, transform=labels.window_transform(window)).astype(bool)
    outside = np.unpackbits(np.frombuffer(base64.b64decode(packet), dtype=np.uint8), count=width * height)
    scored = reference[supported & outside.reshape(reference.shape).astype(bool)]
    assert len(scored) == count, 'The exported geometry does not reproduce the accepted outside-mask support'
    return {'status': 'partial_development_reference', 'supported_pixels': count,
            'labelled_positive_core_pixels': int((scored == 1).sum()),
            'labelled_background_pixels': int((scored == 0).sum()),
            'unscored_pixels': int(((scored != 0) & (scored != 1)).sum())}


def check(cases):
    detect = local_detector_transport(DETECTOR)
    import detector_service

    predict = detector_service.LandslideDetector.detect_image
    executions = []
    revisit_input = {}

    def call(endpoint, payload):
        if endpoint == '/api/revisit_compare':
            revisit_input['packet'] = payload.get('outside_change_mask')
        return detect(endpoint, payload)

    def record(detector, array, **kwargs):
        result = predict(detector, array, **kwargs)
        executions.append({'device': str(detector.device), 'shape': list(array.shape[:2]),
                           'window_size': kwargs.get('window_size') or detector.patch_size})
        return result

    records = []
    with patch.object(detector_service.LandslideDetector, 'detect_image', record):
        for case in cases:
            path = DEV_CASE.parent / case
            first, second = [(path / f'{period}_BGRN_10m.tif').read_bytes() for period in ('pre', 'post')]
            # The controlled NoData pair exercises genuine choice with the unchanged public T2 as backup.
            primary = mask_right_columns(second, .5) if case == 'LasCruces' else second
            options = [second] if case == 'LasCruces' else []
            for name, extra in (
                ('candidate_only', {'select_revisit': select_revisit_by_added_pixels}),
                ('active_rules', {'active_search': True}),
            ):
                executions.clear()
                revisit_input.clear()
                result = run_paired_replan(call, first, primary, options, **extra)
                assert result['compare_calls'] <= 1 and result['revisit_calls'] <= 1
                if result.get('revisit'):
                    assert [step['window_size'] for step in executions] == [32, 32, 64, 64]
                records.append({'case': case, 'policy': name, 'inference_executions': list(executions),
                                'result': summarize(result),
                                'partial_reference': audit_partial_reference(path, result, revisit_input.get('packet'))})

    completed = [row for row in records if row['policy'] == 'active_rules' and row['result'].get('revisit')]
    assert completed, 'None of the selected development pairs completed real active re-inference'
    return {'purpose': 'development workflow acceptance; no labelled accuracy or operational warning claim',
            'research_inputs': 'existing public development GeoTIFFs; no reserved inputs and no external calls',
            'records': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        results = check(args.case or CASES)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
