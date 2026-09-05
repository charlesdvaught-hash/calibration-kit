# -*- coding: utf-8 -*-
"""Python-level execution sandbox for model-generated code.

WHAT IT BLOCKS:
  - Network access (socket, create_connection)
  - Process spawning (subprocess.run/call/Popen, os.system/popen/exec/spawn)
  - File writes outside the allowed directory
  - ctypes (direct C function calls)
  - Dangerous os operations (chmod, chown, symlink, link, kill, fork)
  - Imports of ctypes, multiprocessing, signal, pickle, marshal

WHAT IT DOES NOT BLOCK (be honest):
  - Escape via __subclasses__ introspection tricks.
    A determined adversary can walk ()  .__class__.__bases__[0].__subclasses__()
    to find subprocess.Popen, os.system, etc. and call them directly.
  - C extensions that bypass Python-level restrictions.
  - Memory exhaustion (use resource.setrlimit on Unix for that).
  - CPU exhaustion beyond the wall-clock timeout.

THREAT MODEL:
  Accidental damage from a local model's generated code — a 2-9B model
  producing code that makes network calls, writes outside the temp dir,
  or spawns processes. NOT a determined adversary trying to escape.

  For hard sandboxing, run the calibrator inside a container, VM, or
  firejail. This sandbox is defense-in-depth for the common case.

USAGE:
  The test harness calls get_prelude(allowed_dir) and prepends the result
  to every model-generated file. When that file runs (as a subprocess or
  via import), the prelude activates and restricts the process.

  To use manually:
    import _sandbox
    _sandbox.install_restrictions("/path/to/allowed/dir")
    # ... run untrusted code ...
"""

import os
import sys
import json


# Modules that are blocked entirely
_BLOCKED_MODULES = {
    "ctypes", "ctypes.wintypes", "ctypes.util", "ctypes.macholib",
    "multiprocessing", "signal", "pickle", "marshal",
}

# os functions that are blocked entirely (no safe version)
_BLOCKED_OS = {
    "system", "popen", "execv", "execve", "execvp", "execvpe",
    "spawnl", "spawnle", "spawnlp", "spawnlpe",
    "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "fork", "kill", "killpg",
    "chmod", "chown", "lchmod", "lchown",
    "symlink", "link",
}

# os functions restricted to allowed_dir (delete/rename within allowed dir only)
_RESTRICTED_OS = {
    "remove", "unlink", "rmdir", "removedirs", "renames",
    "rename", "replace", "mkdir", "makedirs",
}


def install_restrictions(allowed_dir):
    """Install Python-level execution restrictions in the current process.

    Blocks network, subprocess, ctypes, dangerous os functions, and file
    writes outside allowed_dir. See module docstring for limitations.
    """
    import builtins
    import socket
    import subprocess

    allowed = os.path.realpath(allowed_dir)
    _orig_open = builtins.open

    def _restricted_open(file, mode="r", *args, **kwargs):
        path = os.path.realpath(file)
        if any(c in mode for c in "wax+"):
            cwd = os.path.realpath(os.getcwd())
            if not (path.startswith(allowed) or path.startswith(cwd)):
                raise PermissionError(
                    "sandbox: write blocked outside allowed dir: " + str(file)
                )
        return _orig_open(file, mode, *args, **kwargs)

    builtins.open = _restricted_open

    # Block network
    def _blocked(*a, **k):
        raise PermissionError("sandbox: network access blocked")

    socket.socket = _blocked
    socket.socketpair = _blocked
    socket.create_connection = _blocked

    # Block subprocess
    for name in ("run", "call", "check_call", "check_output", "Popen"):
        setattr(subprocess, name, _blocked)

    # Block dangerous os functions
    import os as _os
    for name in _BLOCKED_OS:
        if hasattr(_os, name):
            setattr(_os, name, _blocked)

    # Restrict os functions to allowed_dir
    for name in _RESTRICTED_OS:
        if hasattr(_os, name):
            orig = getattr(_os, name)
            setattr(_os, name, _make_restricted(orig, allowed, name))

    # Block dangerous imports
    _orig_import = builtins.__import__

    def _restricted_import(name, *args, **kwargs):
        root = name.split(".")[0]
        if root in _BLOCKED_MODULES:
            raise ImportError("sandbox: import blocked: " + name)
        return _orig_import(name, *args, **kwargs)

    builtins.__import__ = _restricted_import

    # importlib.import_module does NOT route through builtins.__import__,
    # so blocking __import__ alone leaves a trivial bypass. Patch it too.
    import importlib
    _orig_import_module = importlib.import_module

    def _restricted_import_module(name, package=None):
        root = name.lstrip(".").split(".")[0]
        if root in _BLOCKED_MODULES:
            raise ImportError("sandbox: import blocked: " + name)
        return _orig_import_module(name, package)

    importlib.import_module = _restricted_import_module


def _make_restricted(orig_func, allowed_dir, name):
    """Wrap an os function so it only operates within allowed_dir."""
    def wrapper(path, *args, **kwargs):
        p = os.path.realpath(path)
        if not p.startswith(allowed_dir):
            raise PermissionError(
                f"sandbox: os.{name} blocked outside allowed dir: {path}"
            )
        return orig_func(path, *args, **kwargs)
    return wrapper


def get_prelude(allowed_dir):
    """Return self-contained sandbox prelude code as a string.

    This is prepended to model-generated files. When the file runs
    (as a subprocess or via import), the prelude activates and
    restricts the process. No import of _sandbox needed — the prelude
    is self-contained.
    """
    # Use json.dumps to get a properly escaped string literal
    dir_literal = json.dumps(str(allowed_dir))

    return f'''# --- CALIBRATION SANDBOX PRELUDE ---
# Auto-injected by _sandbox.py - do not remove.
# Blocks: network, subprocess, ctypes, writes outside {dir_literal} or cwd,
# dangerous os functions.
# Threat model: accidental damage from model output, not determined adversary.
# For hard sandboxing use container/VM/firejail.
import os as _sb_os, builtins as _sb_b, socket as _sb_sock
_sb_allowed = _sb_os.path.realpath({dir_literal})
_sb_open = _sb_b.open
def _sb_ropen(f, m='r', *a, **k):
    p = _sb_os.path.realpath(f)
    if any(c in m for c in 'wax+'):
        _sb_cwd = _sb_os.path.realpath(_sb_os.getcwd())
        if not (p.startswith(_sb_allowed) or p.startswith(_sb_cwd)):
            raise PermissionError("sandbox: write blocked: " + str(f))
    return _sb_open(f, m, *a, **k)
_sb_b.open = _sb_ropen
def _sb_blk(*a, **k):
    raise PermissionError("sandbox: blocked")
_sb_sock.socket = _sb_blk
_sb_sock.socketpair = _sb_blk
_sb_sock.create_connection = _sb_blk
import subprocess as _sb_sp
for _sb_n in ('run','call','check_call','check_output','Popen'):
    setattr(_sb_sp, _sb_n, _sb_blk)
for _sb_n in ('system','popen','execv','execve','execvp','execvpe',
              'spawnl','spawnle','spawnlp','spawnlpe','spawnv','spawnve',
              'spawnvp','spawnvpe','fork','kill','killpg',
              'chmod','chown','lchmod','lchown','symlink','link'):
    if hasattr(_sb_os, _sb_n):
        setattr(_sb_os, _sb_n, _sb_blk)
for _sb_n in ('remove','unlink','rmdir','removedirs','rename','replace','mkdir','makedirs'):
    if hasattr(_sb_os, _sb_n):
        _sb_orig = getattr(_sb_os, _sb_n)
        def _sb_wrap(_o=_sb_orig, _n=_sb_n):
            def _w(p, *a, **k):
                if not _sb_os.path.realpath(p).startswith(_sb_allowed):
                    raise PermissionError("sandbox: os." + _n + " blocked: " + str(p))
                return _o(p, *a, **k)
            return _w
        setattr(_sb_os, _sb_n, _sb_wrap())
_sb_oi = _sb_b.__import__
def _sb_ri(n, *a, **k):
    if n.split('.')[0] in ('ctypes','multiprocessing','signal','pickle','marshal'):
        raise ImportError("sandbox: import blocked: " + n)
    return _sb_oi(n, *a, **k)
_sb_b.__import__ = _sb_ri
import importlib as _sb_il
_sb_oim = _sb_il.import_module
def _sb_rim(n, package=None):
    if n.lstrip('.').split('.')[0] in ('ctypes','multiprocessing','signal','pickle','marshal'):
        raise ImportError("sandbox: import blocked: " + n)
    return _sb_oim(n, package)
_sb_il.import_module = _sb_rim
# NOTE: do NOT del _sb_os, _sb_oi, _sb_b, _sb_open - closures reference them.
# Deleting them breaks the restricted functions at call time.
# --- END SANDBOX ---
'''
