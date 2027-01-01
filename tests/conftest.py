"""Shared pytest fixtures for BookRecon."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_local_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from reading a developer's real `.env` file in the workspace."""
    monkeypatch.setenv("BOOKRECON_ENV_FILE", "")


@pytest.fixture
def assert_private():
    def check(path):
        import ctypes as ct
        import os

        if os.name != "nt":
            assert not path.stat().st_mode & 0o077
            assert path.stat().st_mode & 0o600 == 0o600
            return
        security = ct.WinDLL("advapi32", use_last_error=True)
        size = ct.c_ulong()
        security.GetFileSecurityW(str(path), 4, None, 0, ct.byref(size))
        assert size.value > 0
        descriptor = ct.create_string_buffer(size.value)
        assert security.GetFileSecurityW(str(path), 4, descriptor, size, ct.byref(size))
        text = ct.c_wchar_p()
        assert security.ConvertSecurityDescriptorToStringSecurityDescriptorW(
            descriptor, 1, 4, ct.byref(text), None
        )
        try:
            assert text.value in ("D:P(A;;FA;;;OW)", "D:P(A;;FA;;;S-1-3-4)")
        finally:
            ct.WinDLL("kernel32").LocalFree(text)

    return check
