"""启动自定义任务；--check 只检查依赖和注册，不连接控制器。"""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import sys


AGENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = AGENT_DIR.parent


def normalized_version(value: str) -> str:
    """兼容 Maa 的 v5.16.1 / v6.0.0-beta.3 与 PyPI 版本写法。"""
    value = value.strip().removeprefix("v").split("+", 1)[0]
    return re.sub(r"-(alpha|beta|rc)\.?([0-9]+)",
                  lambda match: {"alpha": "a", "beta": "b", "rc": "rc"}[match[1]] + match[2],
                  value)


def configure_native_dir(explicit_dir: str | None) -> Path | None:
    """安装包共用 UI 的 native；源码开发使用 pip 自带的配套 native。"""
    configured = explicit_dir or os.environ.get("MAAFW_BINARY_PATH")
    if configured:
        native_dir = Path(configured).expanduser().resolve()
    else:
        system = {"Windows": "win", "Darwin": "osx", "Linux": "linux"}.get(platform.system())
        machine = platform.machine().lower()
        architecture = "arm64" if machine in ("arm64", "aarch64") else "x64"
        candidate = PROJECT_DIR / "runtimes" / f"{system}-{architecture}" / "native"
        native_dir = candidate if candidate.is_dir() else PROJECT_DIR
        if not any(native_dir.glob("*MaaAgentServer*")):
            return None

    if not native_dir.is_dir() or not any(native_dir.glob("*MaaAgentServer*")):
        raise ValueError(f"native 目录缺少 MaaAgentServer：{native_dir}")
    # 必须在首次 import maa 前设置，避免 Python SDK 先加载另一套库。
    os.environ["MAAFW_BINARY_PATH"] = str(native_dir)
    return native_dir


def load_agent(native_dir: Path | None):
    from maa.agent.agent_server import AgentServer
    from maa.library import Library
    from maa.tasker import Tasker
    import cv2

    sdk_version = version("maafw")
    native_version = Library.version()
    expected = [sdk_version, native_version]
    if os.environ.get("PI_CLIENT_MAAFW_VERSION"):
        expected.append(os.environ["PI_CLIENT_MAAFW_VERSION"])
    version_file = AGENT_DIR / "framework-version.txt"
    if version_file.is_file():
        expected.append(version_file.read_text(encoding="utf-8").strip())
    if len({normalized_version(item) for item in expected}) != 1:
        raise RuntimeError(f"MaaFramework 版本不一致（SDK / native / UI）：{expected}")

    # 导入模块时执行装饰器，保留模板示例并注册实际任务。
    import my_action  # noqa: F401
    import my_reco  # noqa: F401
    import shop_action  # noqa: F401
    AgentServer.add_tasker_sink(shop_action.ShopTaskCleanup())

    print(json.dumps({
        "agent": "ready",
        "python": sys.executable,
        "sdk_version": sdk_version,
        "native_version": native_version,
        "native_dir": str(native_dir) if native_dir else "maafw package/bin",
        "opencv_version": cv2.__version__,
        "modules": ["my_action", "my_reco", "shop_action"],
    }, ensure_ascii=False), flush=True)
    return AgentServer, Tasker


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket_id", nargs="?", help="由通用 UI 自动附加的 Agent socket id")
    parser.add_argument("--check", action="store_true", help="仅自检，不启动 Agent 或控制器")
    parser.add_argument("--native-dir", help="指定与宿主一致的 MaaFramework native 目录")
    args = parser.parse_args()
    if not args.check and not args.socket_id:
        parser.error("需要 UI 提供 socket_id；只检查环境时请加 --check")

    try:
        native_dir = configure_native_dir(args.native_dir)
        agent_server, tasker = load_agent(native_dir)
        if args.check:
            import onnxruntime
            print(f"候选比对依赖已就绪：onnxruntime {onnxruntime.__version__}", flush=True)
            return 0
        data_dir = Path(os.environ.get("PI_USER_DATA_DIR") or PROJECT_DIR)
        log_dir = data_dir / "debug" / "agent"
        log_dir.mkdir(parents=True, exist_ok=True)
        tasker.set_log_dir(str(log_dir))
        if not agent_server.start_up(args.socket_id):
            raise RuntimeError("Agent socket 启动失败")
        try:
            agent_server.join()
        finally:
            try:
                agent_server.shut_down()
            finally:
                from shop_action import close_sessions
                close_sessions()
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Agent 启动检查失败：{error}", file=sys.stderr)
        print(f'请确认 agent 文件齐全，并安装配套依赖：\n  "{sys.executable}" -m pip install -r "{AGENT_DIR / "requirements.txt"}"', file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
