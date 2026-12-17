"""Strict deterministic parser: ambiguous predictions count as invalid."""
from __future__ import annotations
import json
import re
from .schemas import ParsedChoice

LABEL = re.compile(r'(?i)\bpath\s*([12])\b')
ANSWER = re.compile(r'(?im)^\s*(?:answer|selection|selected\s*path)\s*:\s*(?:path\s*)?([12])\s*[. ]*$')


def _from_selected(value):
    if isinstance(value, bool):
        return None
    if type(value) is int and value in (1, 2):
        return value
    if isinstance(value, str) and re.fullmatch(r'\s*(?:path\s*)?[12]\s*', value, re.I):
        return int(re.search(r'[12]', value).group())
    return None


def parse_path_choice(response: str) -> ParsedChoice:
    raw = str(response or '').strip()
    if not raw:
        return ParsedChoice(None, False, error='empty_response')
    # Do not search JSON embedded in prose: only a complete JSON object/fenced JSON is accepted.
    content = raw
    match = re.fullmatch(r'```(?:json)?\s*(\{.*\})\s*```', raw, flags=re.I | re.S)
    if match:
        content = match.group(1)
    if content.startswith('{'):
        try:
            payload = json.loads(content)
        except (ValueError, TypeError):
            return ParsedChoice(None, False, error='invalid_json')
        if not isinstance(payload, dict):
            return ParsedChoice(None, False, error='non_object_json')
        choice = _from_selected(payload.get('selected_path'))
        if choice is None:
            return ParsedChoice(None, False, error='missing_or_invalid_selected_path')
        return ParsedChoice(choice, True, str(payload.get('explanation', ''))[:1200])
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    first = lines[0]
    m = ANSWER.fullmatch(first)
    if m:
        # Contradictory explicit answer labels mean invalid, not cherry-pick first.
        others = [ANSWER.fullmatch(line) for line in lines[1:]]
        if any(n and n.group(1) != m.group(1) for n in others):
            return ParsedChoice(None, False, error='contradictory_answers')
        explanation = ' '.join(line.partition(':')[2].strip() for line in lines[1:] if line.lower().startswith('explanation:'))
        return ParsedChoice(int(m.group(1)), True, explanation[:1200])
    if re.fullmatch(r'(?i)(?:path\s*)?[12]', raw):
        return ParsedChoice(int(re.search(r'[12]', raw).group()), True)
    return ParsedChoice(None, False, error='unparseable_or_ambiguous')


def reference_label(reference: str) -> int:
    match = re.fullmatch(r'\s*(?:path\s*)?([12])\s*', str(reference), re.I)
    if not match:
        raise ValueError(f'Unexpected PathEval reference label: {reference!r}')
    return int(match.group(1))
