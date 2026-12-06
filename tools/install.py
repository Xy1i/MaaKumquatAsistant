from pathlib import Path

import ctypes
import importlib
import os
import platform
import re
import shutil
import sys
from typing import Any, cast

try:
    jsonc: Any = importlib.import_module("jsonc")
except ModuleNotFoundError as e:
    raise ImportError(
        "Missing dependency 'json-with-comments' (imported as 'jsonc').\n"
        f"Install it with:\n  {sys.executable} -m pip install json-with-comments\n"
        "Or add it to your project's requirements."
    ) from e

from configure import configure_ocr_model
from generate_shop_options import generate_shop_options


working_dir = Path(__file__).parent.parent.resolve()
install_path = working_dir / Path("install")
version = len(sys.argv) > 1 and sys.argv[1] or "v0.0.1"

# the first parameter is self name
if sys.argv.__len__() < 4:
    print("Usage: python install.py <version> <os> <arch>")
    print("Example: python install.py v1.0.0 win x86_64")
    sys.exit(1)

os_name = sys.argv[2]
arch = sys.argv[3]


def get_dotnet_platform_tag():
    """自动检测当前平台并返回对应的dotnet平台标签"""
    if os_name == "win" and arch == "x86_64":
        platform_tag = "win-x64"
    elif os_name == "win" and arch == "aarch64":
        platform_tag = "win-arm64"
    elif os_name == "macos" and arch == "x86_64":
        platform_tag = "osx-x64"
    elif os_name == "macos" and arch == "aarch64":
        platform_tag = "osx-arm64"
    elif os_name == "linux" and arch == "x86_64":
        platform_tag = "linux-x64"
    elif os_name == "linux" and arch == "aarch64":
        platform_tag = "linux-arm64"
    else:
        print("Unsupported OS or architecture.")
        print("available parameters:")
        print("version: e.g., v1.0.0")
        print("os: [win, macos, linux, android]")
        print("arch: [aarch64, x86_64]")
        sys.exit(1)

    return platform_tag


def install_deps():
    if not (working_dir / "deps" / "bin").exists():
        print('Please download the MaaFramework to "deps" first.')
        print('请先下载 MaaFramework 到 "deps"。')
        sys.exit(1)

    if os_name == "android":
        shutil.copytree(
            working_dir / "deps" / "bin",
            install_path,
            dirs_exist_ok=True,
        )
        shutil.copytree(
            working_dir / "deps" / "share" / "MaaAgentBinary",
            install_path / "MaaAgentBinary",
            dirs_exist_ok=True,
        )
    else:
        shutil.copytree(
            working_dir / "deps" / "bin",
            install_path / "runtimes" / get_dotnet_platform_tag() / "native",
            ignore=shutil.ignore_patterns(
                "*MaaDbgControlUnit*",
                "*MaaThriftControlUnit*",
                "*MaaRpc*",
                "*MaaHttp*",
                "plugins",
                "*.node",
                "*MaaPiCli*",
            ),
            dirs_exist_ok=True,
        )
        shutil.copytree(
            working_dir / "deps" / "share" / "MaaAgentBinary",
            install_path / "libs" / "MaaAgentBinary",
            dirs_exist_ok=True,
        )
        shutil.copytree(
            working_dir / "deps" / "bin" / "plugins",
            install_path / "plugins" / get_dotnet_platform_tag(),
            dirs_exist_ok=True,
        )



def install_resource():

    generate_shop_options(working_dir)
    configure_ocr_model()

    shutil.copytree(
        working_dir / "assets" / "resource",
        install_path / "resource",
        dirs_exist_ok=True,
    )
    shutil.copy2(
        working_dir / "assets" / "interface.json",
        install_path,
    )
    shutil.copytree(
        working_dir / "assets" / "options",
        install_path / "options",
        dirs_exist_ok=True,
    )

    with open(install_path / "interface.json", "r", encoding="utf-8") as f:
        interface = cast(dict[str, Any], jsonc.load(f))

    interface["version"] = version
    if isinstance(interface.get("agent"), dict):
        # 源码 interface 位于 assets，安装后的 interface 位于安装包根目录。
        interface["agent"]["child_args"] = ["-u", "./agent/main.py"]

    with open(install_path / "interface.json", "w", encoding="utf-8") as f:
        jsonc.dump(interface, f, ensure_ascii=False, indent=4)


def install_chores():
    shutil.copy2(
        working_dir / "README.md",
        install_path,
    )
    shutil.copy2(
        working_dir / "LICENSE",
        install_path,
    )


def python_framework_version(native_version: str) -> str:
    """将下载的 Maa 版本转换成对应的 PyPI maafw 版本。"""
    match = re.fullmatch(r"v?(\d+\.\d+\.\d+)(?:-(alpha|beta|rc)\.?([0-9]+))?(?:\+[\w.-]+)?", native_version)
    if not match:
        raise ValueError(f"无法生成 Python SDK 版本：{native_version}")
    suffix = {"alpha": "a", "beta": "b", "rc": "rc"}.get(match[2], "")
    return match[1] + suffix + (match[3] or "")


def agent_framework_version():
    """优先读 CI 保留的下载包名，跨平台打包时也不加载目标平台库。"""
    resolved_version = os.environ.get("MAAFW_RESOLVED_VERSION")
    if resolved_version:
        python_framework_version(resolved_version)
        return resolved_version
    archive_versions = {
        archive.name.removeprefix(f"MAA-{os_name}-{arch}-").removesuffix(".zip")
        for archive in (working_dir / "deps").glob(f"MAA-{os_name}-{arch}-*.zip")
    }
    if len(archive_versions) == 1:
        result = archive_versions.pop()
        python_framework_version(result)
        return result
    if len(archive_versions) > 1:
        raise RuntimeError("deps 中存在多个 MaaFramework 下载版本，请只保留本次打包使用的压缩包。")

    # 手动解压后可能不保留压缩包；仅在同系统、同架构下读取 native 的真实版本。
    local_os = {"Windows": "win", "Darwin": "macos", "Linux": "linux"}.get(platform.system())
    local_arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}.get(platform.machine().lower())
    if (os_name, arch) != (local_os, local_arch):
        raise RuntimeError("跨平台打包 Agent 时请在 deps 保留对应的 MAA-<os>-<arch>-<version>.zip。")
    library_name = {"win": "MaaFramework.dll", "macos": "libMaaFramework.dylib", "linux": "libMaaFramework.so"}[os_name]
    native_dir = working_dir / "deps" / "bin"
    dll_directory = os.add_dll_directory(str(native_dir)) if os_name == "win" else None
    try:
        library = ctypes.CDLL(str(native_dir / library_name))
        library.MaaVersion.argtypes = []
        library.MaaVersion.restype = ctypes.c_char_p
        result = library.MaaVersion().decode("utf-8")
    finally:
        if dll_directory:
            dll_directory.close()
    python_framework_version(result)
    return result


def install_agent():
    framework_version = agent_framework_version()
    shutil.copytree(
        working_dir / "agent",
        install_path / "agent",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        dirs_exist_ok=True,
    )
    requirements_path = install_path / "agent" / "requirements.txt"
    requirements = requirements_path.read_text(encoding="utf-8")
    requirements = re.sub(r"(?m)^maafw==[^\r\n]+", f"maafw=={python_framework_version(framework_version)}", requirements)
    requirements_path.write_text(requirements, encoding="utf-8")
    (install_path / "agent" / "framework-version.txt").write_text(framework_version + "\n", encoding="utf-8")


if __name__ == "__main__":
    install_deps()
    install_resource()
    install_chores()
    install_agent()

    print(f"Install to {install_path} successfully.")
