"""Read-only bounded observations from model catalog/status endpoints."""
import hashlib
import json
import math
import time
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def read_json_observation(url, *, timeout=2, ttl=5, max_bytes=65536):
    """GET only; no credentials, model preload, tokenizer or generation request."""
    started = time.time()
    result = {'source': url, 'observed_at': started, 'expires_at': started + ttl,
              'status': 'UNKNOWN'}
    try:
        request = urllib.request.Request(url, headers={'Accept': 'application/json'})
        deadline = time.monotonic() + timeout
        with urllib.request.build_opener(NoRedirect).open(request, timeout=timeout) as response:
            chunks = []; size = 0
            while size <= max_bytes:
                if time.monotonic() > deadline:
                    raise ValueError('MODEL_FACTS_TIMEOUT')
                block = response.read1(min(65536, max_bytes + 1 - size))
                if not block:
                    break
                chunks.append(block); size += len(block)
            raw = b''.join(chunks)
        if len(raw) > max_bytes:
            raise ValueError('MODEL_FACTS_OVERFLOW')
        def invalid_constant(value):
            raise ValueError('MODEL_FACTS_NONFINITE_NUMBER')
        data = json.loads(raw, parse_constant=invalid_constant)
        if not isinstance(data, dict) or time.time() > result['expires_at']:
            raise ValueError('MODEL_FACTS_INVALID_OR_EXPIRED')
        result.update(status='OBSERVED', value=data, response_sha256=hashlib.sha256(raw).hexdigest())
    except (OSError, ValueError):
        result['reason'] = 'MODEL_FACTS_UNAVAILABLE'
    return result


def _valid_eta(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _reservation_blocks_gpus(reservation, target_gpus):
    if not isinstance(reservation, dict):
        return False
    res_gpus = reservation.get('gpus')
    if res_gpus is None:
        return True
    if not isinstance(res_gpus, list) or not res_gpus or not all(isinstance(g, str) and g for g in res_gpus):
        return True  # fail safe on malformed reservation GPU scope
    return not set(target_gpus).isdisjoint(res_gpus)


def _multi_gpu_availability(value, lease, model, result):
    gpus_map = lease.get('gpus')
    if not isinstance(gpus_map, dict) or not gpus_map:
        return result
    model_gpus = value.get('model_gpus')
    mapped = False
    if model_gpus is not None:
        if not isinstance(model_gpus, dict):
            return result
        if model in model_gpus:
            raw_targets = model_gpus[model]
            if (not isinstance(raw_targets, list) or not raw_targets
                    or not all(isinstance(g, str) and g in gpus_map for g in raw_targets)):
                return result
            target_gpus = list(dict.fromkeys(raw_targets))
            mapped = True
        else:
            target_gpus = sorted(gpus_map)
    else:
        # Rolling-upgrade gateway emitting gpus without model_gpus: fail safe across all GPUs.
        target_gpus = sorted(gpus_map)

    states = []
    for gid in target_gpus:
        st = gpus_map.get(gid)
        if not isinstance(st, dict) or st.get('error') or type(st.get('held')) is not bool:
            return result
        states.append((gid, st))

    # Reservation check: per-GPU reservation or top-level reservation overlapping target_gpus.
    top_res = lease.get('reservation') if isinstance(lease.get('reservation'), dict) else None
    per_res = [st['reservation'] for _, st in states if isinstance(st.get('reservation'), dict)]
    blocking_res = per_res[0] if per_res else (top_res if _reservation_blocks_gpus(top_res, target_gpus) else None)
    if blocking_res is not None:
        result.update(status='BUSY', reason='GPU_RESERVED', owner_kind='reservation',
                      reservation=str(blocking_res.get('name') or ''))
        etas = [_valid_eta(blocking_res.get('seconds_left'))] + [_valid_eta(st.get('eta_seconds')) for _, st in states]
        valid = [e for e in etas if e is not None]
        if valid:
            result['eta_seconds'] = max(valid)
        elif _valid_eta(lease.get('eta_seconds')) is not None and top_res is blocking_res:
            result['eta_seconds'] = lease['eta_seconds']
        return result

    image_waiting = [st for _, st in states
                     if any(t.get('kind') == 'image' for t in st.get('queue') or [] if isinstance(t, dict))]
    non_text_held = [st for _, st in states if st['held'] and (st.get('owner') or {}).get('kind') != 'text']
    if image_waiting:
        result.update(status='BUSY', reason='GPU_IMAGE_WAITING', owner_kind='image')
        valid = [e for e in (_valid_eta(st.get('eta_seconds')) for st in (*image_waiting, *non_text_held)) if e is not None]
        if valid:
            result['eta_seconds'] = max(valid)
        return result

    if non_text_held:
        kinds = {(st.get('owner') or {}).get('kind') for st in non_text_held}
        result.update(status='BUSY', reason='GPU_LEASE_HELD',
                      owner_kind='image' if 'image' in kinds else 'unknown')
        valid = [e for e in (_valid_eta(st.get('eta_seconds')) for st in non_text_held) if e is not None]
        if valid:
            result['eta_seconds'] = max(valid)
        return result

    slots = value.get('resident_slots')
    if isinstance(slots, dict):
        if mapped:
            resident = all(
                isinstance(slots.get(gid), dict) and slots[gid].get('model') == model
                and (slots[gid].get('gpus') is None or sorted(slots[gid]['gpus']) == sorted(target_gpus))
                for gid in target_gpus
            )
        else:
            resident = any(isinstance(s, dict) and s.get('model') == model for s in slots.values())
    else:
        resident = value.get('current_model') == model

    text_held = [st for _, st in states if st['held']]
    if text_held:
        result.update(status='QUEUED', reason='GPU_TEXT_QUEUE', immediate=True, queued=True, owner_kind='text',
                      resident=resident, loading_required=not resident)
        valid = [e for e in (_valid_eta(st.get('eta_seconds')) for st in text_held) if e is not None]
        if valid:
            result['eta_seconds'] = max(valid)
    else:
        result.update(status='AVAILABLE', reason='GPU_LEASE_FREE', immediate=True,
                      resident=resident, loading_required=not resident)
    return result


def gpu_availability(observation, model, *, now=None):
    """A free lease is an admission observation, never a reservation or VRAM proof."""
    now = time.time() if now is None else now
    result = {k: observation.get(k) for k in ('source', 'observed_at', 'expires_at', 'response_sha256')}
    result.update(status='UNKNOWN', reason='GPU_STATUS_UNKNOWN', immediate=False)
    try:
        if (observation['status'] != 'OBSERVED' or not observation['observed_at'] <= now <= observation['expires_at']):
            return result
        value = observation['value']
        lease = value['gpu_coordination']
        if (value.get('role') != 'qualified-model-gateway' or value.get('status') != 'ok'
                or lease.get('enabled') is not True or lease.get('error')
                or type(lease.get('held')) is not bool):
            return result
        if model not in value.get('available_models', []):
            result.update(status='UNAVAILABLE', reason='GPU_MODEL_NOT_ADVERTISED')
            return result
        if lease.get('multi_gpu') is True:
            return _multi_gpu_availability(value, lease, model, result)
        if isinstance(lease.get('reservation'), dict):
            # Contract gpu-lease/2: a named reservation; only its holder's requests (with its secret) get the GPU.
            result.update(status='BUSY', reason='GPU_RESERVED', owner_kind='reservation',
                          reservation=str(lease['reservation'].get('name') or ''))
        elif any(t.get('kind') == 'image' for t in lease.get('queue') or [] if isinstance(t, dict)):
            # The gateway answers text 503 gpu_busy while an image job waits for the GPU.
            result.update(status='BUSY', reason='GPU_IMAGE_WAITING', owner_kind='image')
        elif lease['held'] and (lease.get('owner') or {}).get('kind') == 'text':
            # Another text request: the gateway serves waiting text in order, so this admits (after it).
            result.update(status='QUEUED', reason='GPU_TEXT_QUEUE', immediate=True, queued=True, owner_kind='text',
                          resident=value.get('current_model') == model,
                          loading_required=value.get('current_model') != model)
        elif lease['held']:
            kind = (lease.get('owner') or {}).get('kind')
            result.update(status='BUSY', reason='GPU_LEASE_HELD', owner_kind='image' if kind == 'image' else 'unknown')
        else:
            result.update(status='AVAILABLE', reason='GPU_LEASE_FREE', immediate=True,
                          resident=value.get('current_model') == model,
                          loading_required=value.get('current_model') != model)
        eta = _valid_eta(lease.get('eta_seconds'))  # contract gpu-lease/1: until text gets the GPU, from the node's estimates
        if result['status'] in ('BUSY', 'QUEUED') and eta is not None:
            result['eta_seconds'] = eta
    except (KeyError, TypeError, AttributeError):
        pass
    return result
