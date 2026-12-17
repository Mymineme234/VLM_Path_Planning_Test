"""Bounded retries, no automatic model substitution; HTTP error content not logged."""
from __future__ import annotations
import base64
import os
import re
import time
from urllib.parse import urlparse
import requests
from ..schemas import VLMRequest, VLMResponse

class VLMAPIError(RuntimeError):
    """Safe diagnostic metadata, NEVER headers, key, full request or raw response."""
    def __init__(self, reason: str, *, status_code: int | None = None,
                 provider_code: str | None = None, provider_message: str | None = None,
                 attempts: int = 0):
        super().__init__(reason)
        self.reason = reason
        self.status_code = status_code
        self.provider_code = provider_code
        self.provider_message = provider_message
        self.attempts = attempts


def _safe_provider_error(response, secret: str = '') -> tuple[str | None, str | None]:
    """Keep a short sanitized provider error; no request text or HTTP headers."""
    try:
        payload = response.json()
        if isinstance(payload, list):
            payload = next((x for x in payload if isinstance(x,dict) and isinstance(x.get('error'),dict)), {})
        item = payload.get('error', {}) if isinstance(payload,dict) else {}
        if not isinstance(item, dict):
            return None, None
        code = item.get('code')
        message = item.get('message')
        code = str(code)[:60] if isinstance(code, (int, str)) else None
        if not isinstance(message, str):
            return code, None
        message = message.replace(secret, '[REDACTED]') if secret else message
        message = re.sub(r'(?i)bearer\s+\S+', 'Bearer [REDACTED]', message)
        message = re.sub(r'(?i)(api[_ -]?key|token|authorization)\s*[:=]\s*\S+', r'\1=[REDACTED]', message)
        return code, message[:240]
    except (TypeError, ValueError, AttributeError):
        return None, None


def require_remote_url(url: str):
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError('Remote API requires a valid HTTP(S) URL')
    hostname = parsed.hostname.lower()
    if hostname in ('localhost', '127.0.0.1', '::1', '0.0.0.0'):
        raise ValueError('Local inference endpoints are intentionally disabled')
    if 'replace_with_' in url.lower():
        raise ValueError('Configure the real remote API hostname first')


class HTTPVisionClient:
    def __init__(self, config: dict, *, defaults: dict | None = None, session=None):
        self.config = dict(config)
        self.defaults = dict(defaults or {})
        self.provider = self.config['provider']
        self.model_id = self.config['model_id']
        self.base_url = str(self.config.get('base_url', '')).rstrip('/')
        require_remote_url(self.base_url)
        self.session = session or requests.Session()
        self.timeout = float(config.get('timeout_s', 90))
        self.max_retries = min(5, max(0, int(self.defaults.get('max_retries', 2))))
        self.initial_delay = max(0, float(self.defaults.get('retry_initial_delay_s', 0.5)))

    def _request_data(self, req: VLMRequest):
        raise NotImplementedError

    def _extract_response(self, result: dict, elapsed: float) -> VLMResponse:
        raise NotImplementedError

    def generate(self, req: VLMRequest) -> VLMResponse:
        token = os.getenv(self.config.get('api_key_env', ''), '') if self.config.get('api_key_env') else ''
        if not token and self.config.get('api_key_env') and self.provider != 'ollama_remote':
            raise VLMAPIError('missing_api_key', attempts=0)
        url, payload = self._request_data(req)
        headers = {'Content-Type': 'application/json'}
        if token:
            headers['Authorization'] = f'Bearer {token}'
        start = time.perf_counter()
        for attempt in range(1, self.max_retries + 2):
            try:
                response = self.session.post(url, json=payload, headers=headers, timeout=self.timeout)
            except requests.RequestException as exc:
                error = VLMAPIError('network_error', attempts=attempt)
                if attempt > self.max_retries:
                    raise error from exc
                time.sleep(min(10.0, self.initial_delay * (2**(attempt-1))))
                continue

            if response.status_code >= 400:
                code, message = _safe_provider_error(response, token)
                retryable = response.status_code == 429 or 500 <= response.status_code <= 599
                error = VLMAPIError('retryable_http_error' if retryable else 'http_error',
                                    status_code=response.status_code,
                                    provider_code=code, provider_message=message,
                                    attempts=attempt)
                if retryable and attempt <= self.max_retries:
                    retry_after = response.headers.get('Retry-After', '')
                    try:
                        delay = min(10.0, max(0.0, float(retry_after)))
                    except (TypeError, ValueError):
                        delay = min(10.0, self.initial_delay * (2**(attempt-1)))
                    time.sleep(delay)
                    continue
                raise error

            try:
                data = response.json()
                result = self._extract_response(data, time.perf_counter()-start)
                result.attempts = attempt
                return result
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise VLMAPIError('malformed_api_response',
                                  status_code=response.status_code, attempts=attempt) from exc
        raise VLMAPIError('unknown_api_error', attempts=self.max_retries + 1)


class OpenAICompatibleVisionClient(HTTPVisionClient):
    def _request_data(self, req):
        encoded = base64.b64encode(req.image_png).decode('ascii')
        return self.base_url + '/chat/completions', {
            'model': self.model_id,
            'messages': [
                {'role': 'system', 'content': req.system_prompt},
                {'role': 'user', 'content': [
                    {'type': 'text', 'text': req.user_prompt},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'+encoded}},
                ]},
            ],
            'stream': False,
            'temperature': req.temperature,
            'max_tokens': req.max_output_tokens,
        }

    def _extract_response(self, data, elapsed):
        choice = data['choices'][0]
        text = choice['message']['content']
        if isinstance(text, list):
            text = ''.join(x.get('text', '') for x in text if isinstance(x, dict))
        usage = data.get('usage', {}) or {}
        return VLMResponse(str(text), self.provider, data.get('model', self.model_id), elapsed,
            usage.get('prompt_tokens'), usage.get('completion_tokens'), usage.get('total_tokens'),
            data.get('id'), usage)


class RemoteOllamaVisionClient(HTTPVisionClient):
    def _request_data(self, req):
        encoded = base64.b64encode(req.image_png).decode('ascii')
        return self.base_url + '/api/chat', {
            'model': self.model_id,
            'messages': [
                {'role': 'system', 'content': req.system_prompt},
                {'role': 'user', 'content': req.user_prompt, 'images': [encoded]},
            ],
            'options': {'temperature': req.temperature, 'num_predict': req.max_output_tokens},
            'stream': False,
        }

    def _extract_response(self, data, elapsed):
        return VLMResponse(str(data['message']['content']), self.provider, data.get('model', self.model_id),
            elapsed, data.get('prompt_eval_count'), data.get('eval_count'),
            ((data.get('prompt_eval_count') or 0) + (data.get('eval_count') or 0)) or None,
            None, {'total_duration_ns': data.get('total_duration')})
