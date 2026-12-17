"""Provider metadata, environment-based URL templates and free image-model discovery.

No API requests happen on import. This does not infer actual pricing from a model name
other than OpenRouter's explicitly advertised zero-price input/output endpoint.
"""
from __future__ import annotations
import os
import re
from typing import Mapping
from urllib.parse import urlparse

ENV_PATTERN = re.compile(r'\$\{([A-Z][A-Z0-9_]*)\}')


def resolve_endpoint(spec: dict, environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    template = str(spec.get('base_url', '')).rstrip('/')
    def replace(match):
        name = match.group(1)
        value = env.get(name, '').strip()
        if not value:
            raise ValueError(f'Missing endpoint variable: {name}')
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', value):
            raise ValueError(f'Invalid endpoint variable: {name}')
        return value
    result = ENV_PATTERN.sub(replace, template)
    if '${' in result:
        raise ValueError('Unresolved endpoint variable')
    parsed = urlparse(result)
    allowed_schemes = ('https', 'http') if spec.get('provider') == 'ollama_remote' else ('https',)
    if parsed.scheme not in allowed_schemes or not parsed.hostname:
        raise ValueError('Remote provider endpoint must be HTTPS (except remote Ollama HTTP)')
    if parsed.username or parsed.password:
        raise ValueError('Credentials are not permitted in endpoint URL')
    return result


def check_config(alias: str, spec: dict, *, environ=None) -> dict:
    env = os.environ if environ is None else environ
    enabled = bool(spec.get('enabled', False))
    keyname = spec.get('api_key_env', '')
    has_key = bool(env.get(keyname)) if keyname else True
    provider = spec.get('provider', '')
    endpoint_ok = provider == 'mock'
    missing_endpoint_var = ''
    if provider != 'mock':
        try:
            from src.vlm.backends.http_api import require_remote_url
            require_remote_url(resolve_endpoint(spec, env))
            endpoint_ok = True
        except (TypeError, ValueError) as error:
            missing_endpoint_var = str(error) if 'Missing endpoint variable' in str(error) else ''
    return {'model': alias, 'model_id': spec.get('model_id', ''), 'provider': provider,
            'cost_class': spec.get('cost_class', 'unclassified'), 'vision': bool(spec.get('vision', True)),
            'enabled': enabled, 'required_key_present': has_key, 'endpoint_valid': endpoint_ok,
            'ready_to_try': enabled and has_key and endpoint_ok,
            'missing_endpoint_variable': missing_endpoint_var}


def select_openrouter_free_vision_models(payload: dict) -> list[dict]:
    """Filter current public /api/v1/models list; never guess image support by model title."""
    matching = []
    for entry in payload.get('data', []):
        if not isinstance(entry, dict):
            continue
        model_id = entry.get('id', '')
        prices = entry.get('pricing') or {}
        modalities = (entry.get('architecture') or {}).get('input_modalities') or []
        outputs = (entry.get('architecture') or {}).get('output_modalities') or []
        if not (isinstance(model_id, str) and model_id.endswith(':free')):
            continue
        if 'image' not in modalities or 'text' not in outputs:
            continue
        try:
            if float(prices.get('prompt', 'nan')) != 0 or float(prices.get('completion', 'nan')) != 0:
                continue
        except (TypeError, ValueError):
            continue
        matching.append({'model_id': model_id, 'context_length': entry.get('context_length'),
                         'name': entry.get('name', model_id)})
    return sorted(matching, key=lambda model: model['model_id'])
