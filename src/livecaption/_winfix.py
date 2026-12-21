"""Work around outdated MSVC C++ runtimes shipped with some Python distributions.

Conda/Miniforge put an old ``msvcp140.dll`` next to ``python.exe``. Windows
loads it before the system copy, and CTranslate2 (built with a newer MSVC)
then crashes with an access violation inside ``std::mutex`` as soon as a model
is loaded. Preloading the newer system runtime makes every later by-name load
of ``msvcp140.dll`` resolve to it.
"""

from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

_done = False


def _file_version(path: str) -> Optional[Tuple[int, int, int, int]]:
    import ctypes
    from ctypes import wintypes

    version = ctypes.WinDLL("version")
    size = version.GetFileVersionInfoSizeW(path, None)
    if not size:
        return None
    buf = ctypes.create_string_buffer(size)
    if not version.GetFileVersionInfoW(path, 0, size, buf):
        return None
    ptr = ctypes.c_void_p()
    length = wintypes.UINT()
    if not version.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(length)):
        return None
    words = ctypes.cast(ptr, ctypes.POINTER(wintypes.DWORD * 4)).contents
    ms, ls = words[2], words[3]  # dwFileVersionMS / dwFileVersionLS
    return ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF


def ensure_msvc_runtime() -> None:
    global _done
    if _done or sys.platform != "win32":
        return
    _done = True
    try:
        import ctypes

        system_dll = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "msvcp140.dll")
        bundled = [
            os.path.join(d, "msvcp140.dll")
            for d in {sys.base_prefix, os.path.dirname(sys.executable)}
        ]
        bundled = [p for p in bundled if os.path.isfile(p)]
        if not bundled or not os.path.isfile(system_dll):
            return
        system_version = _file_version(system_dll)
        if system_version and any((_file_version(p) or (0,)) < system_version for p in bundled):
            ctypes.WinDLL(system_dll)
    except Exception:
        pass
