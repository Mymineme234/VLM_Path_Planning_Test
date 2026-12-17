"""Explicit role-specific task prompts, versioned separately from PathEval Phase 1."""
from __future__ import annotations
from pathlib import Path
import yaml

class IntegrationPrompts:
    def __init__(self, path):
        data=yaml.safe_load(Path(path).read_text(encoding='utf8')) or {}
        self.prompts=data.get('prompts',{})
    def render(self, name, *, task=None):
        item=self.prompts[name]
        system=str(item['system'])
        user=str(item['template']).replace('{task}',str(task or ''))
        return system,user
