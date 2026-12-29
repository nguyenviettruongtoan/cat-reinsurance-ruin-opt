"""Cross-platform build helper for the native C++17 computational kernel."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CPP_SRC = ROOT / "src" / "cpp" / "core.cpp"
OUT_DIR = Path(__file__).resolve().parent


def library_path() -> Path:
    if sys.platform == "win32":
        return OUT_DIR / "catre_core.dll"
    if sys.platform == "darwin":
        return OUT_DIR / "libcatre_core.dylib"
    return OUT_DIR / "libcatre_core.so"


def _find_vcvars64() -> Path | None:
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        res = subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        install = res.stdout.strip()
        if install:
            cand = Path(install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if cand.exists():
                return cand
    vs_root = Path(pf86) / "Microsoft Visual Studio"
    if vs_root.exists():
        matches = sorted(vs_root.glob("**/VC/Auxiliary/Build/vcvars64.bat"), reverse=True)
        if matches:
            return matches[0]
    return None


def build() -> Path:
    out = library_path()
    if not CPP_SRC.exists():
        raise FileNotFoundError(f"Missing C++ source: {CPP_SRC}")

    if sys.platform == "win32":
        cl = shutil.which("cl")
        if cl:
            cmd = [
                "cl",
                "/nologo",
                "/O2",
                "/std:c++17",
                "/EHsc",
                "/LD",
                str(CPP_SRC),
                f"/Fe:{out}",
            ]
            subprocess.run(cmd, cwd=OUT_DIR, check=True)
        else:
            vcvars = _find_vcvars64()
            if vcvars is None:
                raise RuntimeError("No MSVC cl.exe or vcvars64.bat found on Windows.")
            import tempfile

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".cmd", dir=OUT_DIR, delete=False, encoding="ascii"
            ) as tf:
                tf.write("@echo off\r\n")
                tf.write(f'call "{vcvars}" >nul\r\n')
                tf.write(
                    f'cl /nologo /O2 /std:c++17 /EHsc /LD "{CPP_SRC}" "/Fe:{out}"\r\n'
                )
                bat_path = Path(tf.name)
            try:
                subprocess.run(["cmd", "/c", str(bat_path)], cwd=OUT_DIR, check=True)
            finally:
                if bat_path.exists():
                    bat_path.unlink()
        # Clean stray build artifacts beside DLL
        for ext in (".obj", ".exp", ".lib"):
            p = OUT_DIR / f"core{ext}"
            if p.exists():
                p.unlink()
            p2 = out.with_suffix(ext)
            if p2.exists():
                p2.unlink()
    else:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            raise RuntimeError("No g++ or clang++ found.")
        cmd = [
            cxx,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            str(CPP_SRC),
            "-o",
            str(out),
        ]
        subprocess.run(cmd, check=True)

    print(f"Built native C++17 core: {out} ({out.stat().st_size:,} bytes)")
    return out


if __name__ == "__main__":
    build()
