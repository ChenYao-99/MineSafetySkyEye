"""Verify one bounded replan on the Las Cruces development pair, offline."""

import base64
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import rasterio
from rasterio.io import MemoryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitoring.paired_replan import local_detector_transport, run_paired_replan

DETECTOR = ROOT.with_name('LMHLD')
DEV_CASE = DETECTOR / 'datasets/mine_benchmark_20261002/development/LasCruces'


def mask_right_columns(image_bytes, visible_fraction):
    """Keep original pixels and metadata, lowering support with an internal raster mask."""
    with MemoryFile(image_bytes) as source, source.open() as src:
        mask = src.dataset_mask()
        mask[:, int(src.width * visible_fraction):] = 0
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK='YES'), MemoryFile() as modified:
            with modified.open(**src.profile) as dst:
                dst.write(src.read())
                dst.write_mask(mask)
                dst.descriptions = src.descriptions
                dst.scales, dst.offsets = src.scales, src.offsets
                dst.update_tags(**src.tags(), replan_fixture='controlled_nodata')
            return modified.read()


def compare_payload(t1, t2):
    return {'image_t1': base64.b64encode(t1).decode('ascii'),
            'image_t2': base64.b64encode(t2).decode('ascii'),
            'model_tag': 'mine', 'analysis_grid': 'native', 'registration': 'auto'}


def check():
    t1 = (DEV_CASE / 'pre_BGRN_10m.tif').read_bytes()
    clean_t2 = (DEV_CASE / 'post_BGRN_10m.tif').read_bytes()
    rejected_t2 = mask_right_columns(clean_t2, .5)
    partial_t2 = mask_right_columns(clean_t2, .7)
    call = local_detector_transport(DETECTOR)
    import detector_service

    actual_predict = detector_service.LandslideDetector.detect_image
    executions = []

    def record_prediction(detector, image, **kwargs):
        result = actual_predict(detector, image, **kwargs)
        executions.append({'device': str(detector.device), 'shape': list(image.shape[:2])})
        return result

    with patch.object(detector_service.LandslideDetector, 'detect_image', record_prediction):
        baseline_status, baseline_body = call('/api/compare', compare_payload(t1, rejected_t2))
        assert baseline_status == 400 and '60%' in baseline_body['error'] and not executions

        no_backup = run_paired_replan(call, t1, rejected_t2, [rejected_t2])
        assert no_backup['status'] == 'needs_data' and no_backup['compare_calls'] == 0
        assert not executions

        result = run_paired_replan(call, t1, rejected_t2, [partial_t2, clean_t2])
        assert result['status'] == 'complete', result
        assert result['compare_calls'] == 1 and len(executions) == 2
        assert result['selected_t2_sha256'] == hashlib.sha256(clean_t2).hexdigest()
        assert result['trace'][1]['eligibility'] == result['trace'][2]['eligibility'] == 'eligible'
        replan_executions = executions.copy()

        clean_status, clean_body = call('/api/compare', compare_payload(t1, clean_t2))
        assert clean_status == 200 and len(executions) == 4
        assert result['comparison']['stats'] == clean_body['stats']
        assert result['comparison']['model_info'] == clean_body['model_info']

    return {
        'case': 'Las Cruces, previously observed development pair',
        'failure_fixture': 'controlled NoData mask on the archived T2 image',
        'backup_scope': 'two same-date versions of T2 on its original grid',
        'fixed_pipeline_with_missing_observations': {
            'http_status': baseline_status, 'error': baseline_body['error'], 'model_inferences': 0,
        },
        'no_eligible_backup': {'outcome': no_backup['status'], 'model_inferences': 0},
        'replan_model_inferences': replan_executions,
        'matches_direct_comparison_on_selected_pair': True,
        'replanned_task': result,
    }


if __name__ == '__main__':
    with redirect_stdout(sys.stderr):
        receipt = check()
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
