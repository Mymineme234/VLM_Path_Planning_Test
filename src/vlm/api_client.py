"""Configuration-driven remote VLM registry. Never silently switch model/provider."""
from pathlib import Path
import yaml
from .schemas import VLMResponse
from .backends.http_api import OpenAICompatibleVisionClient, RemoteOllamaVisionClient
from .provider_catalog import resolve_endpoint

class MockVisionClient:
    provider = 'mock'
    model_id = 'deterministic_mock'
    def generate(self, request):
        return VLMResponse('Answer: Path 1\nExplanation: mock output for integration testing.', 'mock', self.model_id, 0.0)

class ModelRegistry:
    def __init__(self, config_path):
        config = yaml.safe_load(Path(config_path).read_text(encoding='utf8')) or {}
        self.models = config.get('models', {})
        self.defaults = config.get('defaults', {})
        if not self.models:
            raise ValueError('No models configured')

    def create(self, alias: str):
        if alias not in self.models:
            raise KeyError(f'Unknown model alias {alias!r}')
        config = self.models[alias]
        if not config.get('enabled', False):
            raise ValueError(f'Model {alias!r} disabled; validate endpoint and enable explicitly')
        provider = config['provider']
        if provider == 'mock':
            return MockVisionClient()
        resolved_config = {**config, 'base_url': resolve_endpoint(config)}
        if provider == 'openai_compatible':
            return OpenAICompatibleVisionClient(resolved_config, defaults=self.defaults)
        if provider == 'ollama_remote':
            return RemoteOllamaVisionClient(resolved_config, defaults=self.defaults)
        raise ValueError(f'Unknown provider {provider!r}')
