"""Bounded active-search decisions and conservative optical evidence labels."""

from math import ceil, isfinite


def select_active_revisit(options):
    """Give an observed change missed by initial masks the one revisit slot."""
    eligible = [row for row in options if row['change_pixels'] or row['added_candidate_pixels']]
    if not eligible:
        return 'skip'
    return max(eligible, key=lambda row: (
        row['source'] == 'change_outside_mask', row['change_pixels'] / row['valid_pixels'],
        row['change_strength'], row['added_candidate_pixels'],
    ))['id']


def checked_active_options(body):
    """A detector without the active contract cannot make a no-candidate claim."""
    report = body.get('active_search')
    options = body.get('revisit_options')
    if (not isinstance(report, dict) or report.get('status') not in ('evaluated', 'insufficient_evidence')
            or not isinstance(options, list) or len(options) > 3):
        raise ValueError('Active search result missing')
    seen = set()
    for row in options:
        baseline = row.get('baseline') if isinstance(row, dict) else None
        if not isinstance(baseline, dict):
            raise ValueError('Active search support missing')
        ident, source = row.get('id'), row.get('source')
        changed, strength = row.get('change_pixels'), row.get('change_strength')
        outside, packet = row.get('outside_change_pixels', 0), row.get('outside_change_mask')
        valid, scope, added = (baseline.get(key) for key in ('valid_pixels', 'scope_pixels', 'added_candidate_pixels'))
        if (ident not in ('roi_1', 'roi_2', 'roi_3') or ident in seen
                or source not in ('change_outside_mask', 'model_candidate')
                or any(type(n) is not int for n in (changed, valid, scope, added, outside, row.get('area_px')))
                or not 0 < valid <= scope or not 0 <= added <= valid or not 0 <= changed <= valid
                or not 0 <= outside <= valid
                or (report['status'] == 'evaluated' and (not isinstance(packet, str) or not 0 < len(packet) <= 2732))
                or (source == 'change_outside_mask' and not 0 < changed <= outside)
                or type(strength) not in (int, float) or not isfinite(strength) or strength < 0):
            raise ValueError('Invalid active search option')
        seen.add(ident)
    return {**report, 'options': [{key: row.get(key) for key in (
        'id', 'source', 'window', 'change_bbox', 'change_pixels', 'change_strength', 'outside_change_pixels'
    )} for row in options]}


def checked_revisit_regions(reply, selected, observation, search):
    """Check the detector's actual mask footprints and shared observation support."""
    regions = reply.get('added_regions')
    truncated = reply.get('added_regions_truncated')
    crs = observation['grid']['crs']
    if not isinstance(regions, list) or type(truncated) is not bool or reply.get('added_regions_crs') != crs:
        raise ValueError('Revisit footprint contract is incomplete')
    change_receipt = {key: value for key, value in search.items() if key not in ('options', 'outside_mask_options')}
    if reply.get('active_search') != change_receipt:
        raise ValueError('Revisit change analysis differs from the selected observation pair')
    x0, y0, x1, y1 = selected['window']
    has_outside_packet = bool(selected.get('outside_change_mask'))
    outside_count = selected.get('outside_change_pixels', 0)
    if (reply.get('outside_change_mask_validated') is not has_outside_packet
            or reply.get('outside_change_pixels') != outside_count):
        raise ValueError('Revisit outside-mask evidence differs from its initial window')
    total_area = total_outside = 0
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError('Invalid revisit footprint')
        box, area, overlap = (region.get(key) for key in ('bbox', 'area_px', 'change_overlap_pixels'))
        outside = region.get('outside_initial_overlap_pixels')
        if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
            raise ValueError('Invalid native grid footprint bounds')
        a, b, c, d = box
        geometry = region.get('geometry') or {}
        if (not (x0 <= a < c <= x1 and y0 <= b < d <= y1)
                or type(area) is not int or not 0 < area <= (c - a) * (d - b)
                or type(overlap) is not int or not 0 <= overlap <= area
                or type(outside) is not int or not 0 <= outside <= overlap
                or not isinstance(geometry, dict) or geometry.get('type') != 'Polygon'
                or not geometry.get('coordinates')):
            raise ValueError('Revisit footprint is inconsistent with the selected window')
        total_area += area
        total_outside += outside
    if total_area > reply['stats']['added_candidate_pixels'] or total_outside > outside_count:
        raise ValueError('Revisit footprint area exceeds added candidate pixels')
    return regions


def assess_active_detection(outcome):
    """Identify candidates supported by both signals from the same optical pair.

    Spatial overlaps are a development rule for investigation, not a calibrated
    event probability. Coincident appearance and model evidence have a shared source.
    """
    comparison = outcome.get('comparison')
    search = outcome.get('active_search', {})
    revisit = outcome.get('revisit')
    state, reason, regions = 'insufficient_evidence', 'revisit_unavailable', []
    if not comparison:
        if outcome['compare_calls'] == 0:
            state, reason = 'observation_missing', 'input_not_observable'
    elif outcome['status'] == 'complete' and search.get('status') == 'evaluated':
        if revisit:
            agreement_field = ('outside_initial_overlap_pixels' if revisit['source'] == 'change_outside_mask'
                               else 'change_overlap_pixels')
            regions = [row for row in revisit['added_regions']
                       if row[agreement_field] >= max(3, ceil(.1 * row['area_px']))]
            state, reason = (('evidence_supported', 'change_and_revisit_agree') if regions
                             else ('insufficient_evidence', 'no_validated_region'))
        elif (not search.get('options') and comparison['stats'].get('n_added_regions') == 0
                and comparison['stats'].get('n_expanded_regions') == 0):
            state, reason = 'observed_no_candidate', 'no_candidate_in_observed_area'
        else:
            reason = 'revisit_not_run'
    return {'state': state, 'reason': reason, 'regions': regions,
            'region_crs': (revisit or {}).get('added_regions_crs') if regions else None,
            'supported_outside_initial_pixels': sum(row['outside_initial_overlap_pixels'] for row in regions),
            'evidence_basis': 'overlap_of_optical_change_and_local_segmentation_on_same_pair'}
