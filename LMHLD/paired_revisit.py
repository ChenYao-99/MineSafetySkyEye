"""Bounded native-grid revisit windows and comparable, local evidence."""

import base64
import binascii

import cv2
import numpy as np

REVISIT_WINDOW_SIZE = 64
MAX_SCORE_SIDE = 128
CONTEXT_MARGIN = 32
MAX_REVISIT_OPTIONS = 3
MIN_CHANGE_PIXELS = 10
MIN_CHANGE_CONTRAST = 0.18
MAX_ADDED_REGIONS = 32


def box_slice(box):
    x0, y0, x1, y1 = box
    return np.s_[y0:y1, x0:x1]


def revisit_context(window, shape):
    height, width = shape
    if not isinstance(window, (list, tuple)) or len(window) != 4 or any(type(v) is not int for v in window):
        raise ValueError('复测范围须为原生格网上的四个整数边界')
    x0, y0, x1, y1 = window
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
            and x1 - x0 <= MAX_SCORE_SIDE and y1 - y0 <= MAX_SCORE_SIDE):
        raise ValueError('复测范围超出图幅或局部分析上限')
    cx0, cy0 = max(0, x0 - CONTEXT_MARGIN), max(0, y0 - CONTEXT_MARGIN)
    cx1, cy1 = min(width, x1 + CONTEXT_MARGIN), min(height, y1 + CONTEXT_MARGIN)
    if min(cx1 - cx0, cy1 - cy0) < REVISIT_WINDOW_SIZE:
        raise ValueError('可用上下文不足以执行64像素滑窗')
    return [cx0, cy0, cx1, cy1], np.s_[y0-cy0:y1-cy0, x0-cx0:x1-cx0]


def window_counts(t1, t2, valid):
    valid = np.asarray(valid, bool)
    first, second = (np.asarray(mask, bool) & valid for mask in (t1, t2))
    return {
        'scope_pixels': int(valid.size),
        'valid_pixels': int(valid.sum()),
        't1_candidate_pixels': int(first.sum()),
        't2_candidate_pixels': int(second.sum()),
        'added_candidate_pixels': int((second & ~first).sum()),
    }


def propose_windows(instances, mask1, mask2, valid, minimum_ratio):
    height, width = valid.shape
    proposals = []
    for instance in instances:
        if instance['change'] not in ('added', 'expanded'):
            continue
        x, y, w, h = instance['bbox']
        window = [max(0, x - 8), max(0, y - 8), min(width, x + w + 8), min(height, y + h + 8)]
        try:
            context, _ = revisit_context(window, valid.shape)
        except ValueError:
            continue
        region = box_slice(window)
        if min(valid[region].mean(), valid[box_slice(context)].mean()) < minimum_ratio:
            continue
        if any(item['window'] == window for item in proposals):
            continue
        proposals.append({'id': f'roi_{len(proposals) + 1}', 'window': window, 'context_window': context,
                          'change': instance['change'], 'area_px': instance['area_px'],
                          'baseline': window_counts(mask1[region], mask2[region], valid[region])})
        if len(proposals) == MAX_REVISIT_OPTIONS:
            break
    return proposals


def _registration_cue(image1, image2, observed):
    """Screen for a coherent shift without resampling the observation grid."""
    height, width = observed.shape
    side = min(64, height // 2, width // 2)
    shifts = []
    if side >= 32:
        window = cv2.createHanningWindow((side, side), cv2.CV_32F)
        for y in np.linspace(0, height - side, 3, dtype=int):
            for x in np.linspace(0, width - side, 3, dtype=int):
                tile = np.s_[y:y + side, x:x + side]
                if not observed[tile].all():
                    continue
                first, second = [np.array(image[tile][..., 1], dtype=np.float32, order='C', copy=True)
                                 for image in (image1, image2)]
                for band in (first, second):
                    band -= band.mean()
                if min(first.std(), second.std()) <= 1e-6:
                    continue
                shift, agreement = cv2.phaseCorrelate(first, second, window)
                if agreement >= .35 and np.isfinite(shift).all():
                    shifts.append(shift)
    if len(shifts) < 2:
        return {'status': 'inconclusive', 'usable_tiles': len(shifts), 'median_shift_px': None}
    median = np.median(shifts, axis=0)
    agreeing = np.linalg.norm(np.asarray(shifts) - median, axis=1) <= 1
    coherent = agreeing.sum() >= max(2, (2 * len(shifts) + 2) // 3)
    status = 'inconclusive'
    if coherent:
        status = 'displacement_suspected' if np.linalg.norm(median) > 1.25 else 'consistent'
    return {'status': status, 'usable_tiles': len(shifts),
            'median_shift_px': [round(float(value), 3) for value in median]}


def observed_change(image1, image2, valid):
    """A robust visible-band appearance cue, evaluated on common pixel support.

    This is a development search heuristic. It neither classifies the cause of
    a change nor certifies ground registration or absence of an accident.
    """
    observed = np.asarray(valid, dtype=bool)
    registration = _registration_cue(image1, image2, observed)
    audit = {'status': 'insufficient_evidence', 'method': 'robust_visible_residual_v1',
             'registration_check': registration, 'observed_change_pixels': None}
    if registration['status'] == 'displacement_suspected':
        return None, None, {**audit, 'reason': 'coherent_scene_displacement'}

    # Ignore edges of missing observations and radiometrically scale each epoch
    # against its robust scene contrast, rather than its extrema or display RGB.
    interior = cv2.erode(observed.astype(np.uint8), np.ones((3, 3), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
    step = max(1, int(np.ceil(np.sqrt(interior.size / 100_000))))
    sample_grid = np.s_[::step, ::step]
    sample = interior[sample_grid]
    audit['change_evaluable_pixels'] = int(interior.sum())
    if sample.sum() < 64:
        return None, None, {**audit, 'reason': 'insufficient_interior_observations'}

    q1, q2 = [np.percentile(image[sample_grid][..., :3][sample], (10, 50, 90), axis=0)
              for image in (image1, image2)]
    span1, span2 = q1[2] - q1[0], q2[2] - q2[0]
    available = np.nonzero(np.minimum(span1, span2) > 1e-6)[0]
    if not len(available):
        return None, None, {**audit, 'reason': 'insufficient_visible_contrast'}
    residual = np.zeros(observed.shape, dtype=np.float32)
    for channel in available:
        delta = (image2[..., channel] - q2[1, channel]) / span2[channel]
        delta -= (image1[..., channel] - q1[1, channel]) / span1[channel]
        residual += np.abs(delta)
    residual /= len(available)
    residual[~interior] = 0
    samples = residual[sample_grid][sample]
    median = float(np.median(samples))
    audit['scene_residual_median'] = round(median, 6) if np.isfinite(median) else None
    if not np.isfinite(samples).all() or median >= MIN_CHANGE_CONTRAST:
        return None, None, {**audit, 'reason': 'scene_wide_appearance_mismatch'}
    mad = float(np.median(np.abs(samples - median)))
    threshold = max(MIN_CHANGE_CONTRAST, median + 4.5 * 1.4826 * mad)
    changed = interior & np.isfinite(residual) & (residual > threshold)
    return residual, changed, {**audit, 'status': 'evaluated',
                               'reason': 'common_observed_visible_difference',
                               'threshold': round(threshold, 6),
                               'observed_change_pixels': int(changed.sum())}


def _change_facts(mask, residual, window):
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return {'change_pixels': 0, 'change_strength': 0.0, 'change_bbox': None}
    x, y = window[:2]
    return {'change_pixels': len(rows), 'change_strength': round(float(residual[mask].mean(dtype=np.float64)), 6),
            'change_bbox': [x + int(cols.min()), y + int(rows.min()),
                            x + int(cols.max()) + 1, y + int(rows.max()) + 1]}


def _source_windows(mask1, mask2, valid, outside, residual, minimum_ratio):
    if not outside.any():
        return []
    _, labels, stats, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8), connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    candidates = np.argsort(-areas[1:], kind='stable')[:32] + 1
    height, width = valid.shape
    proposals = []
    for label in candidates:
        x, y, w, h, area = map(int, stats[label])
        if area < MIN_CHANGE_PIXELS:
            break
        bounds = np.s_[y:y + h, x:x + w]
        if max(w, h) + 16 > MAX_SCORE_SIDE:
            # A broad component can still supply a bounded revisit around its
            # strongest observed part. Pixels outside that window stay unscored.
            _, _, _, (cx, cy) = cv2.minMaxLoc(residual[bounds], mask=(labels[bounds] == label).astype(np.uint8))
            center_x, center_y = x + cx, y + cy
        else:
            center_x, center_y = x + w // 2, y + h // 2
        dx, dy = [min(dim, MAX_SCORE_SIDE, max(32, size + 16))
                  for dim, size in ((width, w), (height, h))]
        x0, y0 = max(0, min(width - dx, center_x - dx // 2)), max(0, min(height - dy, center_y - dy // 2))
        window = [x0, y0, x0 + dx, y0 + dy]
        try:
            context, _ = revisit_context(window, valid.shape)
        except ValueError:
            continue
        region = box_slice(window)
        if min(valid[region].mean(), valid[box_slice(context)].mean()) < minimum_ratio:
            continue
        facts = _change_facts(labels[region] == label, residual[region], window)
        if facts['change_pixels'] < MIN_CHANGE_PIXELS or any(p['window'] == window for p in proposals):
            continue
        proposals.append({'window': window, 'context_window': context,
                          'source': 'change_outside_mask', 'change': 'observed_change',
                          'area_px': facts['change_pixels'], **facts,
                          'baseline': window_counts(mask1[region], mask2[region], valid[region])})
        if len(proposals) == MAX_REVISIT_OPTIONS:
            break
    return proposals


def propose_active_windows(instances, mask1, mask2, valid, image1, image2, minimum_ratio):
    residual, changed, audit = observed_change(image1, image2, valid)
    model = propose_windows(instances, mask1, mask2, valid, minimum_ratio)
    for item in model:
        item.update(source='model_candidate', change_pixels=0, change_strength=0.0, change_bbox=None)
        if changed is not None:
            scope = box_slice(item['window'])
            item.update(_change_facts(changed[scope], residual[scope], item['window']))
    outside = None if changed is None else changed & ~(mask1.astype(bool) | mask2.astype(bool))
    independent = [] if outside is None else _source_windows(mask1, mask2, valid, outside, residual, minimum_ratio)
    options = []
    for item in independent[:1] + model + independent[1:]:
        if any(existing['window'] == item['window'] for existing in options):
            continue
        options.append({**item, 'id': f'roi_{len(options) + 1}'})
        if len(options) == MAX_REVISIT_OPTIONS:
            break
    if outside is not None:
        for item in options:
            support = outside[box_slice(item['window'])]
            item['outside_change_pixels'] = int(support.sum())
            item['outside_change_mask'] = base64.b64encode(np.packbits(support, bitorder='big')).decode('ascii')
    audit['outside_mask_options'] = sum(item['source'] == 'change_outside_mask' for item in options)
    return options, audit


def decode_outside_change_mask(encoded, observed):
    """Validate compare-receipt support against this window's observed change.

    The coordinator pins this data to the original compare receipt. The second
    detector call verifies appearance support, without repeating full-scene
    first-pass inference to derive the original masks again.
    """
    if observed is None:
        raise ValueError('当前无法核对配对影像的变化证据')
    byte_count = (observed.size + 7) // 8
    expected_chars = ((byte_count + 2) // 3) * 4
    if not isinstance(encoded, str) or len(encoded) != expected_chars:
        raise ValueError('初筛外变化掩膜长度与复测范围不一致')
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError('初筛外变化掩膜不是有效的Base64编码') from None
    if len(raw) != byte_count or base64.b64encode(raw).decode('ascii') != encoded:
        raise ValueError('初筛外变化掩膜编码或长度无效')
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder='big')
    if bits[observed.size:].any():
        raise ValueError('初筛外变化掩膜含非零填充位')
    mask = bits[:observed.size].astype(bool).reshape(observed.shape)
    if (mask & ~observed).any():
        raise ValueError('初筛外变化掩膜超出可复核的变化像元')
    return mask


def added_regions(mask1, mask2, valid, observed, window, grid, outside=None):
    """Polygonize added common-support pixels on the native pixel-edge grid."""
    from rasterio.features import shapes
    from rasterio.transform import Affine

    added = np.asarray(valid, bool) & np.asarray(mask2, bool) & ~np.asarray(mask1, bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(added.astype(np.uint8), connectivity=4)
    areas = stats[:, cv2.CC_STAT_AREA]
    largest = np.argsort(-areas[1:], kind='stable')[:MAX_ADDED_REGIONS] + 1
    kept = np.zeros(count, dtype=bool)
    kept[largest] = True
    overlap = (np.bincount(labels[observed], minlength=count) if observed is not None
               else np.zeros(count, dtype=int))
    outside_overlap = (np.bincount(labels[outside], minlength=count) if outside is not None
                       else np.zeros(count, dtype=int))
    x0, y0 = window[:2]
    a, b, east, d, e, north = grid['transform']
    transform = Affine(a, b, east + a * x0 + b * y0, d, e, north + d * x0 + e * y0)
    records = {}
    for geometry, value in shapes(labels, mask=kept[labels], connectivity=4, transform=transform):
        label = int(value)
        x, y, width, height, area = map(int, stats[label])
        records[label] = {'bbox': [x0 + x, y0 + y, x0 + x + width, y0 + y + height],
                          'area_px': area, 'geometry': geometry,
                          'change_overlap_pixels': int(overlap[label]),
                          'outside_initial_overlap_pixels': int(outside_overlap[label])}
    return [records[label] for label in largest], count - 1 > len(largest)
