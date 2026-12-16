"""Explicit, timed local loading for LM Studio benchmarks."""
from contextlib import contextmanager
from time import perf_counter
from urllib.parse import urlsplit


@contextmanager
def timed_model(client, model, enabled):
    if not enabled:
        yield model, None
        return
    import httpx

    url = urlsplit(str(client.base_url))
    if url.hostname not in {"localhost", "127.0.0.1", "::1"} or url.path.rstrip("/") != "/v1":
        raise ValueError("--measure-load richiede LM Studio locale su /v1")
    endpoint = url._replace(path="/api/v1/models", query="", fragment="").geturl()
    with httpx.Client(timeout=180, trust_env=False,
                      headers={"Authorization": f"Bearer {client.api_key}"}) as api:
        def request(action, payload=None):
            try:
                response = api.post(endpoint + action, json=payload) if payload else api.get(endpoint)
                return response.raise_for_status().json()
            except httpx.HTTPError as exc:
                raise ValueError(f"LM Studio {action}: {exc}") from exc

        catalog = request("")["models"]
        entry = next((item for item in catalog if item["key"] == model), None)
        if not entry or not (entry.get("capabilities") or {}).get("vision"):
            raise ValueError(f"VLM locale non verificato: {model}")
        if entry.get("loaded_instances"):
            raise ValueError(f"{model} già caricato. Ometti --measure-load per una prova a caldo.")
        start = perf_counter()
        loaded = request("/load", {"model": model, "context_length": 4096})
        elapsed = perf_counter() - start
        identifier = loaded["instance_id"]
        try:
            yield identifier, elapsed
        finally:
            request("/unload", {"instance_id": identifier})
