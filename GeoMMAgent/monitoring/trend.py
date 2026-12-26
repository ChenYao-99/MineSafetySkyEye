"""Internal optical status and causal, offline replay of one deformation series."""

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from math import isfinite


_OPTICAL_STATUS = {
    'observation_missing': ('request_observation', 'optical_observation_missing'),
    'observed_no_candidate': ('none', 'no_candidate_in_observed_scope'),
    'evidence_supported': ('investigate_candidate', 'supported_optical_candidate'),
    'insufficient_evidence': ('request_evidence_review', 'optical_evidence_insufficient'),
}
_CONTEXT = ('site_id', 'slope_id', 'sensor_id', 'geometry_id', 'method', 'metric', 'unit')
_LENGTH_UNITS = ('mm', 'cm', 'm')
_TIME_UNITS = ('s', 'min', 'h', 'd', 'day', 'yr', 'year')
_DEFORMATION_UNITS = {
    'displacement': frozenset(_LENGTH_UNITS),
    'velocity': frozenset(f'{length}/{time}' for length in _LENGTH_UNITS for time in _TIME_UNITS),
    'acceleration': frozenset(f'{length}/{time}^2' for length in _LENGTH_UNITS for time in _TIME_UNITS),
}


def _utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError('A timezone-aware timestamp is required')
    return value.astimezone(timezone.utc)


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _identifier(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def _deformation_state(state, reason, **evidence):
    return {'state': state, 'reason': reason, **evidence}


def _replay_deformation(as_of, observations, policy):
    if policy is None:
        return _deformation_state('unavailable', 'site_policy_missing')
    if not isinstance(policy, Mapping) or policy.get('approved') is not True:
        return _deformation_state('unavailable', 'site_policy_unapproved')
    try:
        cutoff = _utc(as_of)
        start = max(_utc(policy.get('approved_at')), _utc(policy.get('effective_at')))
    except (TypeError, ValueError, OverflowError):
        return _deformation_state('unavailable', 'invalid_replay_or_policy_time')
    if start > cutoff:
        return _deformation_state('unavailable', 'site_policy_not_yet_available')

    if not all(_identifier(policy.get(key)) for key in ('policy_id', *_CONTEXT)):
        return _deformation_state('unavailable', 'invalid_site_policy')
    if policy['unit'] not in _DEFORMATION_UNITS.get(policy['metric'], ()):
        return _deformation_state('unavailable', 'unsupported_deformation_metric_or_unit')
    comparison = policy.get('comparison')
    limit = policy.get('limit')
    min_quality = policy.get('min_quality')
    min_observations = policy.get('min_observations')
    min_duration = policy.get('min_duration_seconds')
    max_gap = policy.get('max_gap_seconds')
    max_age = policy.get('max_age_seconds')
    if (comparison not in ('at_or_above', 'at_or_below') or not _number(limit)
            or not _number(min_quality) or not 0 <= min_quality <= 1
            or type(min_observations) is not int or min_observations < 2
            or not all(_number(seconds) and seconds > 0 for seconds in (min_duration, max_gap, max_age))):
        return _deformation_state('unavailable', 'invalid_site_policy')

    provenance = {key: policy[key] for key in ('policy_id', *_CONTEXT)}
    provenance['as_of'] = cutoff.isoformat()
    if not isinstance(observations, Iterable) or isinstance(observations, (str, bytes, Mapping)):
        return _deformation_state('unavailable', 'invalid_observation_series', **provenance)

    by_id = {}
    by_time = {}
    for item in observations:
        if not isinstance(item, Mapping):
            return _deformation_state('unavailable', 'invalid_observation_record', **provenance)
        try:
            available = _utc(item.get('available_at'))
            if available > cutoff:
                continue
            observed = _utc(item.get('observed_at'))
        except (TypeError, ValueError, OverflowError):
            return _deformation_state('unavailable', 'invalid_observation_time', **provenance)
        if observed > available:
            return _deformation_state('unavailable', 'observation_available_before_capture', **provenance)
        if observed < start:
            continue
        if any(item.get(key) != policy[key] for key in _CONTEXT):
            return _deformation_state('unavailable', 'mixed_measurement_context', **provenance)

        identifier = item.get('observation_id')
        value, quality = item.get('value'), item.get('quality')
        if not _identifier(identifier) or not _number(value) or not _number(quality) or not 0 <= quality <= 1:
            return _deformation_state('unavailable', 'invalid_observation_measurement', **provenance)
        verified = item.get('verified') is True
        record = (observed, available, value, quality, verified)
        if identifier in by_id:
            if by_id[identifier] == record:
                continue
            return _deformation_state('unavailable', 'conflicting_observation_identity', **provenance)
        if observed in by_time:
            return _deformation_state('unavailable', 'duplicate_observation_time', **provenance)
        by_id[identifier] = record
        by_time[observed] = identifier

    if not by_time:
        return _deformation_state('unavailable', 'no_observations_available_at_replay_time', **provenance)
    times = sorted(by_time, reverse=True)
    latest = times[0]
    provenance['latest_observed_at'] = latest.isoformat()
    if (cutoff - latest).total_seconds() > max_age:
        return _deformation_state('unavailable', 'latest_observation_stale', **provenance)

    crossing = []
    previous = latest
    reason = 'persistence_not_established'
    for observed in times:
        identifier = by_time[observed]
        _, _, value, quality, verified = by_id[identifier]
        if not verified or quality < min_quality:
            reason = 'untrusted_observation_interrupts_series'
            break
        if (previous - observed).total_seconds() > max_gap:
            reason = 'observation_gap_interrupts_series'
            break
        crosses = value >= limit if comparison == 'at_or_above' else value <= limit
        if not crosses:
            reason = 'no_sustained_threshold_crossing'
            break
        crossing.append(identifier)
        previous = observed

    span = (latest - previous).total_seconds()
    provenance.update(observation_ids=list(reversed(crossing)), crossing_duration_seconds=span)
    if len(crossing) >= min_observations and span >= min_duration:
        return _deformation_state('crossing_sustained', 'site_rule_sustained_in_replay', **provenance)
    state = 'unavailable' if not crossing and reason == 'untrusted_observation_interrupts_series' else 'observed'
    return _deformation_state(state, reason, **provenance)


def monitoring_status(assessment, *, as_of=None, observations=(), site_policy=None):
    """Report internal follow-up and optionally simulate a site-defined trend rule.

    The optical assessment supplies only its state. An offline replay requires a
    timezone-aware cutoff and a policy with approval and effective timestamps,
    a single measurement context, a directional limit, quality, freshness, gap,
    and persistence constraints. Observations use the same context and carry
    unique IDs, capture and availability timestamps, a value, and verification.
    Persistence is measured on the qualifying suffix of available observations.
    """
    optical_state = assessment.get('state') if isinstance(assessment, Mapping) else None
    if not isinstance(optical_state, str) or optical_state not in _OPTICAL_STATUS:
        optical_state = 'insufficient_evidence'
    notification, reason = _OPTICAL_STATUS[optical_state]
    result = {'state': optical_state, 'notification': notification,
              'reason': reason, 'optical_state': optical_state}
    if site_policy is None and as_of is None and isinstance(observations, (list, tuple)) and not observations:
        result['deformation'] = _deformation_state('not_requested', 'optical_assessment_only')
        return result

    deformation = _replay_deformation(as_of, observations, site_policy)
    result['deformation'] = deformation
    if deformation['state'] == 'crossing_sustained':
        result.update(state='simulated_deformation_escalation', notification='simulated_escalation',
                      reason=deformation['reason'])
    return result
