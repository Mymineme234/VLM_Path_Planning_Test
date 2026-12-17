"""Read-only final P5 release preflight.

Never generates a global release, evaluates holdouts, changes frozen files,
or starts providers. The hard spend limit is external to this project.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any

SCHEMA = 'p5_final_release_readiness_v1'
POLICY_SCHEMA = 'p5_prelaunch_budget_policy_draft_v1'


def digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'),
                                      ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def _load(path: Path) -> dict:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f'Expected JSON object at {path}')
    return data


def _path(repo: Path, raw: str | Path) -> Path:
    root = Path(repo).resolve()
    p = Path(raw)
    p = (p if p.is_absolute() else root / p).resolve()
    if not p.is_relative_to(root):
        raise ValueError('Path escapes repository')
    return p


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def make_policy(global_sha: str, e1_sha: str, planned_reservations: int) -> dict:
    """An editable, *non-executable* decision draft, not a permission token."""
    if len(global_sha) != 64 or len(e1_sha) != 64 or not isinstance(planned_reservations, int) or planned_reservations < 1:
        raise ValueError('Invalid plan hashes/reservations')
    p = {
        'schema': POLICY_SCHEMA,
        'purpose': 'Researcher budget/method decisions, NOT a release or spending enforcement',
        'global_protocol_sha256': global_sha,
        'e1_plan_sha256': e1_sha,
        'planned_e1_e9_logical_reservations': planned_reservations,
        'http_attempt_cap': None,
        'max_usd_budget': None,
        'external_provider_spend_limit_confirmed': False,
        'retry_policy': 'ZERO_AUTOMATIC_RETRY_REQUIRED',
        'all_official_workers_zero_retry_verified': False,
        'e8_scope_decision': None,
        'e1_independence_researcher_attested': False,
        'e9_independence_researcher_attested': False,
        'methods_frozen_researcher_attested': False,
        'approval_issued': False,
        'may_run_test': False,
        'note': 'The default HTTPVisionClient retries twice unless overridden. A logical-call cap is NOT a hard USD ceiling.',
    }
    p['policy_sha256'] = digest(p)
    return p


def check_policy(p: dict, global_sha: str, e1_sha: str) -> list[str]:
    issues = []
    if p.get('schema') != POLICY_SCHEMA:
        return ['Invalid policy schema']
    expected = digest({k:v for k,v in p.items() if k != 'policy_sha256'})
    if p.get('policy_sha256') != expected:
        issues.append('Policy integrity changed; create a new version instead of editing a frozen draft')
    if p.get('global_protocol_sha256') != global_sha or p.get('e1_plan_sha256') != e1_sha:
        issues.append('Policy references different E1/global plan hashes')
    if p.get('approval_issued') is not False or p.get('may_run_test') is not False:
        issues.append('Policy draft must NEVER authorize release or test execution')
    if not _positive(p.get('max_usd_budget')):
        issues.append('No positive researcher-defined USD budget')
    if not isinstance(p.get('http_attempt_cap'), int) or isinstance(p.get('http_attempt_cap'), bool) or p['http_attempt_cap'] < 1:
        issues.append('No positive researcher-defined HTTP-attempt cap')
    if p.get('external_provider_spend_limit_confirmed') is not True:
        issues.append('No externally verified spending guard or equivalent provider-side limit')
    if p.get('all_official_workers_zero_retry_verified') is not True:
        issues.append('Not all official workers have verified zero-retry behavior')
    if p.get('e8_scope_decision') not in ('FULL_E1_E7_ABLATION','RESTRICTED_E1_E4_WITH_EXPLICIT_LIMITATION'):
        issues.append('E8 final method scope has not been explicitly decided')
    for field in ('e1_independence_researcher_attested', 'e9_independence_researcher_attested',
                  'methods_frozen_researcher_attested'):
        if p.get(field) is not True:
            issues.append(field + ' not attested')
    return issues


def evaluate(*, global_record: dict, e1_plan: dict, e1_status: dict,
             dev_report: dict, default_retries: int, policy: dict | None = None) -> dict:
    """Pure decision evaluator: callers must validate external hashes first."""
    e9 = global_record.get('e9_plan_previews', {})
    full = e9.get('fullmap_jobs', -1)
    partial = e9.get('limited_fov_jobs', -1)
    count = len(e1_plan.get('jobs', []))
    pending = e1_status.get('counts', {}).get('pending', 0)
    problems = e1_status.get('problems', [])
    if default_retries < 0:
        raise ValueError('Invalid backend retry configuration')
    blocked = []
    if full != 96 or partial != 48:
        blocked.append('E9 official inventory not 96 Full-map + 48 Limited-FOV')
    if count != 40 or pending != 40 or problems:
        blocked.append('E1 test must have exactly 40 untouched pending jobs and no problems')
    if e1_plan.get('config', {}).get('model_alias') != global_record.get('method_settings', {}).get('model_alias'):
        blocked.append('E1 and global protocol reference different models')
    if dev_report.get('missing_experiments'):
        blocked.append('Development E1-E7 evidence missing')
    if dev_report.get('jobs_completed') != 17:
        blocked.append('Expected 17 development jobs in frozen unified evidence')
    if len(dev_report.get('e8_executed_prompt_pairs', [])) != 4:
        blocked.append('Expected four E8 E1-E4 prompt pair records')
    if default_retries:
        blocked.append(f'HTTPVisionClient default automatic retry = {default_retries}; official E5-E7/E9 remote workers do not enforce zero retry across all paths')
    blocked += [
        'E8 E5-E7 prompt/model ablations have not been evidenced in attached development plans',
        'E1/E9 independent holdout status needs researcher attestation beyond repository scan',
        'E9 Full-map and Limited-FOV release gates are not yet unified',
        'USD expenditure cannot be guaranteed by logical-call reservation counts',
        'Historical E5-E7 HTTP/tokens/verified USD usage has missing fields; report as null',
        'Official main Notebook 05/06 has not been integration-qualified',
    ]
    global_sha = global_record['protocol_sha256']
    e1_sha = e1_plan['plan_sha256']
    policy_issues = check_policy(policy, global_sha, e1_sha) if policy is not None else ['Researcher budget/method policy not drafted']
    blocked.extend(policy_issues)
    return {
        'schema': SCHEMA, 'technical_preflight_pass': not bool(problems) and count == 40 and pending == 40 and full == 96 and partial == 48,
        'development_jobs_completed': dev_report.get('jobs_completed'),
        'unique_development_records': dev_report.get('scientific_unique_records'),
        'e1_pending_jobs': pending, 'e9_fullmap_jobs': full,
        'e9_limited_fov_jobs': partial, 'e9_independent_map_clusters': e9.get('unique_map_clusters'),
        'planned_e1_e9_logical_reservations': count + full + partial,
        'http_backend_default_retries': default_retries,
        'e8_observed_pairs': len(dev_report.get('e8_executed_prompt_pairs', [])),
        'e1_plan_sha256': e1_sha, 'global_protocol_sha256': global_sha,
        'scientific_release_blockers': blocked,
        'http_attempt_ceiling_enforced': False,
        'hard_usd_ceiling_enforced': False,
        'holdout_test_executed_by_this_tool': False,
        'remote_requests_by_this_tool': 0,
        'official_main_ready': False,
        'release_prohibited': True,
    }


def inspect(repo: Path, global_dir, e1_dir, unified_dir, policy_file=None):
    """Read and verify previously generated artifacts. Do NOT read held-out labels/maps."""
    repo = Path(repo).resolve()
    from src.experiments import p5_global_protocol_freeze as gp
    from src.experiments import p5_e1_official_execution as e1
    from src.experiments import p5_unified_control as dev
    from src.vlm.api_client import ModelRegistry
    gfolder, efolder, ufolder = (_path(repo, x) for x in (global_dir, e1_dir, unified_dir))
    check = gp.verify(repo, gfolder)
    if check.get('technical_pass') is not True:
        raise ValueError('Global protocol verification did not pass')
    grecord = _load(gfolder / 'GLOBAL_PROTOCOL_DRAFT.json')
    eplan = e1.check(repo, efolder)
    estat = e1.status(repo, efolder)
    dev.check(repo, ufolder)
    report = dev.report_data(repo, ufolder)
    cfg = ModelRegistry(repo / 'configs/models.yaml')
    retries = min(5, max(0, int(cfg.defaults.get('max_retries', 2))))
    p = _load(_path(repo, policy_file)) if policy_file else None
    result = evaluate(global_record=grecord, e1_plan=eplan, e1_status=estat,
                      dev_report=report, default_retries=retries, policy=p)
    result['source_pins_verified'] = True
    return result
