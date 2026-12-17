"""Versioned prompt rendering without leaking evaluation labels."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import re
import yaml

@dataclass(frozen=True)
class RenderedPrompt:
    prompt_id: str
    system: str
    user: str
    output_format: str
    sha256: str

class PromptManager:
    def __init__(self, path):
        self.path = Path(path)
        config = yaml.safe_load(self.path.read_text(encoding='utf8')) or {}
        self.prompts = config.get('prompts', {})
        if not self.prompts:
            raise ValueError('No prompts configured')

    def render(self, prompt_id: str, prompt_input: dict, *, descriptors: dict | None = None,
               allow_descriptors: bool = False) -> RenderedPrompt:
        if prompt_id not in self.prompts:
            raise KeyError(f'Unknown prompt: {prompt_id}')
        spec = self.prompts[prompt_id]
        required = bool(spec.get('requires_descriptors', False))
        if required and not allow_descriptors:
            raise PermissionError('Descriptor-assisted prompt requires explicit opt-in')
        if required and not descriptors:
            raise ValueError('Descriptor-assisted prompt requires descriptors')
        safe = {'scenario': str(prompt_input['scenario'])}
        if required:
            for n in (1, 2):
                safe[f'path_{n}_descriptors'] = json.dumps(descriptors[f'path_{n}_descriptors'], ensure_ascii=False, sort_keys=True)
        # Dictionary construction is an explicit allowlist: reference/ground_truth cannot enter.
        system = str(spec['system'])
        user = re.sub(r'\{(scenario|path_1_descriptors|path_2_descriptors)\}', lambda m: safe[m.group(1)], str(spec['template']))
        sha = hashlib.sha256(json.dumps({'system': system, 'user': user, 'id': prompt_id}, sort_keys=True).encode()).hexdigest()
        return RenderedPrompt(prompt_id, system, user, str(spec.get('output_format', 'text')), sha)
