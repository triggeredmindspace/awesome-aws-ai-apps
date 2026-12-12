stop_reason = getattr(response, 'stop_reason', None)
        if stop_reason is None and hasattr(response, 'stop'):
            stop_reason = getattr(response.stop, 'reason', None)
        if stop_reason == "refusal":