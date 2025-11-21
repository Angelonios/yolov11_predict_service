import httpx


def post(model=None, source=None, stream=False, verbose=False, kwargs={}, port=8080, timeout=None):
    payload = {
        "model": {
            "model_name": model,
            "verbose": verbose,
        },
        "predict": {
            "source": source,
            "stream": stream,
            **kwargs
        },
    }
    headers = {
        "accept": "application/json",
        "content-type": "application/json"
    }
    return httpx.post(
        f"http://localhost:{port}/api/v1/predict",
        headers=headers,
        json=payload,
        timeout=timeout,
    )
