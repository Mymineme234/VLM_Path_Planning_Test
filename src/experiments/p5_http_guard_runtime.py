"""Process-local request guard for explicitly launched P5 official workers.

Does NOT provide a monetary ceiling and is not a release authority.
Activates only with P5_HTTP_GUARD_REQUIRED=1 and is inherited by subprocesses
when the launcher forwards PYTHONPATH and environment.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
import time
import uuid

_INSTALLED = False
_ORIGINAL = None
_ATTEMPTS = 0
_CAP = 0
_FILE = None
BOOTSTRAP = ("import runpy,sys; "
             "from src.experiments.p5_http_guard_runtime import install; "
             "install(); target=sys.argv[1]; sys.argv=sys.argv[1:]; "
             "runpy.run_path(target,run_name='__main__')")

class GuardLimitExceeded(RuntimeError):
    pass


def install():
    global _INSTALLED, _ORIGINAL, _ATTEMPTS, _CAP, _FILE
    if _INSTALLED:
        return
    if os.getenv('P5_HTTP_GUARD_REQUIRED') != '1':
        raise RuntimeError('Guard activation requires explicit P5_HTTP_GUARD_REQUIRED=1')
    cap_text = os.getenv('P5_HTTP_POST_CAP', '')
    if not cap_text.isdecimal() or not 0 <= int(cap_text) <= 100:
        raise RuntimeError('P5_HTTP_POST_CAP must be an integer from 0 to 100')
    _CAP = int(cap_text)
    audit_dir = Path(os.environ['P5_HTTP_AUDIT_DIR']).resolve()
    repo = Path(os.environ['P5_HTTP_GUARD_REPO']).resolve()
    if not audit_dir.is_relative_to(repo) or not repo.is_dir():
        raise RuntimeError('Guard audit directory must be inside repository')
    audit_dir.mkdir(parents=True, exist_ok=True)
    _FILE = audit_dir / ('http_guard_' + str(os.getpid()) + '_' + uuid.uuid4().hex[:12] + '.jsonl')
    _ATTEMPTS = 0
    import requests
    from src.vlm.backends.http_api import HTTPVisionClient
    original_init = HTTPVisionClient.__init__

    def no_retry_init(self, config, *, defaults=None, session=None):
        # Force zero automatic retries for every HTTPVisionClient instance;
        # no modification to the frozen configs/models.yaml or hashed sources.
        values = dict(defaults or {})
        values['max_retries'] = 0
        original_init(self, config, defaults=values, session=session)
        if self.max_retries != 0:
            raise RuntimeError('HTTP retry guard failed')

    _ORIGINAL = requests.sessions.Session.request

    def guarded_request(self, method, url, *args, **kwargs):
        global _ATTEMPTS
        if str(method).upper() != 'POST':
            return _ORIGINAL(self, method, url, *args, **kwargs)
        if _ATTEMPTS >= _CAP:
            raise GuardLimitExceeded('P5 HTTP POST attempt cap exhausted; never auto-retry uncertain calls')
        _ATTEMPTS += 1
        # Durable pre-request evidence. A crash leaves an attempt reserved.
        record = {'event':'POST_RESERVED', 'ordinal':_ATTEMPTS, 'pid':os.getpid(),
                  'time_ns':time.time_ns(), 'billing_status':'unknown'}
        with _FILE.open('a', encoding='utf-8') as output:
            output.write(json.dumps(record, sort_keys=True) + '\n')
            output.flush();os.fsync(output.fileno())
        return _ORIGINAL(self, method, url, *args, **kwargs)

    HTTPVisionClient.__init__ = no_retry_init
    requests.sessions.Session.request = guarded_request
    original_popen = subprocess.Popen

    class GuardedPopen(original_popen):
        def __init__(self, args, *posargs, **kwargs):
            # Official P5 subprocess workers invoke sys.executable [-B] <script>.py.
            # Rewrite Python children so they install the guard before loading target code.
            if not kwargs.get('shell', False) and isinstance(args, (list, tuple)) and args:
                items = [str(x) for x in args]
                if Path(items[0]).resolve() == Path(sys.executable).resolve():
                    rest = items[1:]
                    while rest and rest[0] in ('-B', '-u'):
                        rest = rest[1:]
                    if not rest or not rest[0].endswith('.py'):
                        raise GuardLimitExceeded('Unrecognized Python subprocess entrypoint: fail closed')
                    child_env = dict(kwargs.get('env') or os.environ)
                    for name in ('P5_HTTP_GUARD_REQUIRED', 'P5_HTTP_POST_CAP',
                                 'P5_HTTP_AUDIT_DIR', 'P5_HTTP_GUARD_REPO'):
                        if child_env.get(name) != os.environ.get(name):
                            raise GuardLimitExceeded('Python subprocess altered P5 guard environment')
                    args = [sys.executable, '-B', '-c', BOOTSTRAP, rest[0], *rest[1:]]
            elif kwargs.get('shell', False):
                # Python's platform._syscmd_ver() uses shell=True to run Windows 'ver'.
                # The command is constant and cannot reach an API. Deny EVERYTHING else.
                if (sys.platform == 'win32' and isinstance(args, str) and
                    args.strip().lower() in ('ver', 'command /c ver', 'cmd /c ver')):
                    with _FILE.open('a', encoding='utf-8') as audit:
                        audit.write(json.dumps({'event': 'WINDOWS_VERSION_SHELL_ALLOWLIST',
                                                'command': args.strip().lower()}, sort_keys=True) + '\n')
                else:
                    raise GuardLimitExceeded('Shell subprocess not allowed under P5 HTTP guard; '
                                             'command=' + repr(args)[:160])
            super().__init__(args, *posargs, **kwargs)

    subprocess.Popen = GuardedPopen
    _INSTALLED = True


def evidence():
    return {'installed':_INSTALLED,'process_http_post_cap':_CAP,'reserved_in_process':_ATTEMPTS,
            'automatic_retries_forced_to_zero':_INSTALLED,
            'usd_hard_ceiling_enforced':False,'audit_file':str(_FILE) if _FILE else None}
