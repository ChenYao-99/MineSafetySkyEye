"""Bounded two-date monitoring with local observation selection and verification."""

import argparse
import base64
from contextlib import redirect_stdout
from datetime import date, datetime
import hashlib
import json
from pathlib import Path
import sys


def local_detector_transport(detector_root):
    """Use the real Flask routes in-process with the detector's Python environment."""
    detector_root = Path(detector_root).resolve()
    sys.path.insert(0, str(detector_root))
    import detector_service
    if Path(detector_service.__file__).resolve().parent != detector_root:
        raise RuntimeError('Loaded detector from a different checkout')
    client = detector_service.app.test_client()

    def call(endpoint, payload):
        response = client.post(endpoint, json=payload)
        return response.status_code, response.get_json()

    return call


def _scene(name, raw):
    return {'id': name, 'sha256': hashlib.sha256(raw).hexdigest(),
            'image': base64.b64encode(raw).decode('ascii')}


def _checked_pair(observation, t1, t2):
    """Verify the inspection covers the requested bytes on a dated GeoTIFF grid."""
    inputs = observation.get('inputs') or {}
    return (bool(observation.get('grid'))
            and (observation.get('chronology') or {}).get('status') == 'provided_order_checked'
            and inputs.get('t1', {}).get('sha256') == t1['sha256']
            and inputs.get('t2', {}).get('sha256') == t2['sha256'])


def _capture_day(observation):
    label = observation['inputs']['t2']['acquisition_datetime']
    return datetime.fromisoformat(label.replace('Z', '+00:00')).date()


def _verify_detection(body, expected):
    stats = body.get('stats') or {}
    metadata = body.get('band_meta') or {}
    registered = body.get('registration') or {}
    scope = expected['grid']
    inputs_match = all(
        (metadata.get(epoch) or {}).get('input_sha256') == source['sha256']
        and (metadata.get(epoch) or {}).get('acquisition_datetime') == source['acquisition_datetime']
        and (metadata.get(epoch) or {}).get('nir_source') == source['nir_source']
        for epoch, source in expected['inputs'].items()
    )
    returned_grid = (metadata.get('t2') or {}).get('georeference') or {}
    return (inputs_match
            and all(returned_grid.get(key) == value for key, value in scope.items())
            and body.get('model_tag') == 'mine'
            and body.get('threshold') is not None
            and body.get('size') == [scope['height'], scope['width']]
            and registered.get('raster_grids_checked') is True
            and registered.get('valid_ratio') == round(expected['common_valid_ratio'], 4)
            and stats.get('valid_pixels') == expected['common_valid_pixels']
            and stats.get('ratio_basis') == 'common_observed_pixels')


def _weight_identity(model_info):
    return ((model_info or {}).get('artifact') or {}).get('weights_sha256')


def select_revisit_by_added_pixels(options):
    best = max(options, key=lambda item: item['added_candidate_pixels'])
    return best['id'] if best['added_candidate_pixels'] else 'skip'


def _bounded_revisit(call, payload, body, inspected, choose, outcome, *, active_search=False):
    trace = outcome['trace']
    windows = {item['id']: item for item in body.get('revisit_options', ())}
    if not windows:
        return 'complete', 'no_admissible_revisit_window'

    # Only the detector's local evidence table contains coordinates.
    active_fields = ('source', 'change_pixels', 'change_strength') if active_search else ()
    facts = tuple({'id': item['id'], 'change': item['change'], 'area_px': item['area_px'],
                   **item['baseline'], **{key: item[key] for key in active_fields}}
                  for item in windows.values())
    trace.append({'role': 'candidate_review', 'action': 'review_options', 'options': facts})
    try:
        chosen = choose(facts)
    except (ValueError, RuntimeError, OSError):
        return 'blocked', 'revisit_selector_failed'
    if chosen == 'skip':
        trace.append({'role': 'candidate_review', 'action': 'skip_revisit'})
        return 'complete', 'candidate_review_ended_after_initial_detection'
    if not isinstance(chosen, str) or chosen not in windows:
        return 'blocked', 'revisit_selector_returned_ineligible_window'

    picked = windows[chosen]
    trace.append({'role': 'candidate_review', 'action': 'revisit', 'selected_roi': chosen,
                  'window': picked['window']})
    action = {'active_search': True} if active_search else {}
    if active_search and picked.get('outside_change_mask'):
        action['outside_change_mask'] = picked['outside_change_mask']
    status, reply = call('/api/revisit_compare', {**payload, 'window': picked['window'], **action})
    outcome['revisit_calls'] += 1
    trace.append({'role': 'detector', 'tool': 'revisit_compare', 'roi': chosen, 'http_status': status})
    if status != 200 or not reply:
        return 'detection_failed', (reply or {}).get('inference_status', 'revisit_failed')
    stats = reply.get('stats') or {}
    baseline = picked['baseline']
    weight = _weight_identity(body.get('model_info'))
    context = reply.get('context_window')
    if (reply.get('status') != 'completed' or reply.get('window_size') != 64
            or reply.get('window') != picked['window'] or reply.get('observation') != inspected
            or not isinstance(context, list) or len(context) != 4
            or context != picked.get('context_window')
            or not weight or _weight_identity(reply.get('model_info')) != weight
            or (reply.get('model_info') or {}).get('threshold') != body.get('threshold')
            or any(stats.get(key) != baseline[key] for key in ('valid_pixels', 'scope_pixels'))):
        return 'blocked', 'revisit_result_does_not_match_initial_evidence'
    revisit = {
        'selected_roi': chosen, 'window': picked['window'], 'context_window': context,
        'window_size': reply['window_size'], 'baseline': baseline, 'follow_up': stats,
        'requires_human_review': True,
    }
    if active_search:
        from monitoring.active_detection import checked_revisit_regions
        try:
            regions = checked_revisit_regions(reply, picked, inspected, outcome['active_search'])
        except (ValueError, TypeError, KeyError):
            return 'blocked', 'revisit_region_evidence_invalid'
        revisit.update(source=picked['source'], change_pixels=picked['change_pixels'],
                       change_strength=picked['change_strength'], added_regions=regions,
                       added_regions_crs=reply['added_regions_crs'],
                       outside_change_pixels=reply['outside_change_pixels'],
                       added_regions_truncated=reply['added_regions_truncated'])
    if payload.get('revisit_previews'):
        revisit['baseline_added_preview_b64'] = picked.get('added_preview_b64')
        revisit['follow_up_added_preview_b64'] = reply.get('added_preview_b64')
    outcome['revisit'] = revisit
    return 'complete', 'initial_and_revisit_results_matched_to_same_inputs_and_support'


def run_paired_replan(call, t1_bytes, t2_bytes, backup_t2_bytes=(), *,
                      t2_window=None, select_t2=None, select_revisit=None, include_previews=False,
                      active_search=False):
    """Inspect, pick a pair, and optionally redo inference once in a candidate ROI.

    Selectors receive only admissible choices. The local detector executes and
    verifies every chosen action on the pinned inputs.
    """
    if active_search:
        from monitoring.active_detection import assess_active_detection, checked_active_options, select_active_revisit
        from monitoring.trend import monitoring_status
        if select_revisit is None:
            select_revisit = select_active_revisit
    t1 = _scene('t1', t1_bytes)
    primary = _scene('primary_t2', t2_bytes)
    fixed = {'image_t1': t1['image'], 'model_tag': 'mine',
             'analysis_grid': 'native', 'registration': 'auto'}
    trace = []
    outcome = {'policy': 'supplied_selector' if select_t2 is not None else 'local_rules',
               't1_sha256': t1['sha256'], 'primary_t2_sha256': primary['sha256'],
               'compare_calls': 0, 'trace': trace}
    if select_revisit is not None:
        outcome['revisit_calls'] = 0

    def inspect(target):
        status, reply = call('/api/inspect_compare', {**fixed, 'image_t2': target['image']})
        reply = reply or {}
        event = {'role': 'observation_audit', 'tool': 'inspect_compare',
                 't2': target['id'], 't2_sha256': target['sha256'], 'http_status': status,
                 'status': reply.get('status') or reply.get('inference_status'),
                 'observation': reply.get('observation') or {}}
        if reply.get('error'):
            event['error'] = reply['error']
        trace.append(event)
        return event

    def stop(status, reason):
        outcome.update(status=status, reason=reason)
        trace.append({'role': 'evidence_review', 'action': status, 'reason': reason})
        if active_search:
            assessment = assess_active_detection(outcome)
            outcome['active_assessment'] = assessment
            outcome['monitoring_status'] = monitoring_status(assessment)
            trace.extend([
                {'role': 'evidence_verification', 'action': assessment['state'], 'reason': assessment['reason']},
                {'role': 'trend_monitoring', 'action': outcome['monitoring_status']['state']},
            ])
        return outcome

    first = inspect(primary)
    mode = (first['http_status'], first['status'])
    ready = (200, 'ready')
    insufficient = (400, 'insufficient_common_observation')
    if mode not in (ready, insufficient):
        return stop('service_error' if first['http_status'] >= 500 else 'blocked',
                    first['status'] or 'primary_inspection_failed')
    initial_observation = first['observation']
    if not _checked_pair(initial_observation, t1, primary):
        return stop('needs_data', 'verified_grid_and_epoch_order_required')
    primary_day = _capture_day(initial_observation)
    start, end = t2_window or (primary_day, primary_day)
    if not start <= primary_day <= end:
        return stop('blocked', 'primary_outside_t2_window')
    outcome['t2_window'] = [start.isoformat(), end.isoformat()]

    selected, inspected = primary, initial_observation
    if mode == insufficient:
        eligible = {}
        for i, raw in enumerate(backup_t2_bytes, 1):
            backup = _scene(f'backup_t2_{i}', raw)
            attempt = inspect(backup)
            obs = attempt['observation']
            if (attempt['http_status'], attempt['status']) != ready:
                attempt['eligibility'] = 'inspection_rejected'
            elif not _checked_pair(obs, t1, backup) or obs['grid'] != initial_observation['grid']:
                attempt['eligibility'] = 'changed_or_unverified_grid'
            elif not start <= _capture_day(obs) <= end:
                attempt['eligibility'] = 'outside_t2_window'
            elif obs['inputs']['t2']['nir_source'] != initial_observation['inputs']['t2']['nir_source']:
                attempt['eligibility'] = 'different_spectral_input'
            else:
                attempt['eligibility'] = 'eligible'
                eligible[backup['id']] = (backup, obs)
        if not eligible:
            return stop('needs_data', 'no_eligible_t2_backup')

        options = tuple({'id': name, 'date': _capture_day(obs).isoformat(),
                         'common_valid_ratio': obs['common_valid_ratio']}
                        for name, (_, obs) in eligible.items())
        try:
            chosen = (select_t2(options) if select_t2 is not None
                      else max(options, key=lambda item: item['common_valid_ratio'])['id'])
        except (ValueError, RuntimeError, OSError):
            return stop('blocked', 'selector_failed')
        if not isinstance(chosen, str) or chosen not in eligible:
            return stop('blocked', 'selector_returned_ineligible_backup')
        selected, inspected = eligible[chosen]

    outcome['selected_t2_sha256'] = selected['sha256']
    trace.append({'role': 'detection_planner',
                  'action': 'keep_t2' if mode == ready else 'replace_t2',
                  'selected_t2': selected['id'],
                  'reason': 'initial_pair_ready' if mode == ready else 'insufficient_common_observation'})
    payload = {**fixed, 'image_t2': selected['image']}
    if include_previews:
        payload['revisit_previews'] = True
    options = {'offer_revisit': True} if select_revisit is not None else {}
    if active_search:
        options['offer_active_search'] = True
    status, body = call('/api/compare', {**payload, **options})
    outcome['compare_calls'] += 1
    trace.append({'role': 'detector', 'tool': 'compare', 't2': selected['id'],
                  't2_sha256': selected['sha256'], 'http_status': status})
    if status != 200 or not body:
        return stop('detection_failed', (body or {}).get('inference_status', 'compare_failed'))
    if not _verify_detection(body, inspected):
        return stop('blocked', 'detector_result_does_not_match_inspected_pair')
    outcome['comparison'] = {
        'observation': inspected, 'stats': body['stats'], 'model_info': body.get('model_info'),
        'threshold': body['threshold'],
    }
    if include_previews:
        outcome['comparison']['change_overlay_b64'] = body.get('change_overlay_b64')
    if active_search:
        try:
            outcome['active_search'] = checked_active_options(body)
        except (ValueError, TypeError, KeyError):
            return stop('blocked', 'active_search_receipt_invalid')
    if select_revisit is not None:
        return stop(*_bounded_revisit(call, payload, body, inspected, select_revisit, outcome,
                                     active_search=active_search))
    return stop('complete', 'same_grid_dates_inputs_and_common_support_verified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--t1', required=True, type=Path)
    parser.add_argument('--t2', required=True, type=Path)
    parser.add_argument('--backup-t2', action='append', default=[], type=Path)
    parser.add_argument('--t2-window', nargs=2, type=date.fromisoformat, metavar='YYYY-MM-DD',
                        help='Inclusive dates; defaults to the primary T2 date.')
    parser.add_argument('--detector-root', type=Path,
                        default=Path(__file__).resolve().parents[1].with_name('LMHLD'))
    args = parser.parse_args()
    if args.t2_window and args.t2_window[0] > args.t2_window[1]:
        parser.error('T2 window start must not be later than its end')
    with redirect_stdout(sys.stderr):
        result = run_paired_replan(local_detector_transport(args.detector_root),
                                   args.t1.read_bytes(), args.t2.read_bytes(),
                                   (path.read_bytes() for path in args.backup_t2),
                                   t2_window=args.t2_window)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'complete' else 2


if __name__ == '__main__':
    sys.exit(main())
