"""验证 Agent 运行接入和版本配套；不连接模拟器，不写已有安装目录。"""

import ctypes
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class AgentRuntimeTests(unittest.TestCase):
    def run_agent(self, *arguments, **environment):
        env = os.environ.copy()
        env.pop("MAAFW_BINARY_PATH", None)
        env.pop("PI_CLIENT_MAAFW_VERSION", None)
        env.update(environment)
        return subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "agent/main.py"), *arguments],
            cwd=ROOT / "assets", env=env, capture_output=True,
            encoding="utf-8", timeout=20,
        )

    def test_check_registers_existing_extensions(self):
        result = self.run_agent("--check")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        ready = json.loads(result.stdout.splitlines()[0])
        self.assertEqual(ready["agent"], "ready")
        self.assertTrue({"my_action", "my_reco", "shop_action"}.issubset(ready["modules"]))

    def test_mismatched_client_version_fails_before_connection(self):
        result = self.run_agent("--check", PI_CLIENT_MAAFW_VERSION="v0.0.0")
        self.assertEqual(result.returncode, 1)
        self.assertIn("版本不一致", result.stderr)

    def test_missing_native_directory_has_a_readable_error(self):
        result = self.run_agent("--check", "--native-dir", str(ROOT / "missing-native"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("缺少 MaaAgentServer", result.stderr)

    def test_start_requires_the_client_identifier(self):
        result = self.run_agent()
        self.assertEqual(result.returncode, 2)
        self.assertIn("socket_id", result.stderr)

    def test_separate_agent_process_connects_and_exits(self):
        script = textwrap.dedent("""
            import json, os, subprocess, sys
            from pathlib import Path
            from maa.library import Library
            Library.version()  # 宿主保持 Framework 模式，Agent 使用独立进程。
            from maa.agent_client import AgentClient
            from maa.resource import Resource
            root = Path(sys.argv[1])
            client = AgentClient()
            assert client.bind(Resource())
            client.set_timeout(10000)
            env = os.environ.copy()
            env.pop('MAAFW_BINARY_PATH', None)
            env['PI_CLIENT_MAAFW_VERSION'] = Library.version()
            command = [sys.executable, '-X', 'utf8', '-u', str(root/'agent/main.py'),
                       '--native-dir', str(Library.framework_libpath.parent), client.identifier]
            process = subprocess.Popen(command, cwd=root/'assets', env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       encoding='utf-8', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            try:
                assert client.connect(), 'Agent connection failed'
                assert 'click_target' in client.custom_action_list
                assert 'find_smallest_number' in client.custom_recognition_list
                assert 'budget_shop' in client.custom_action_list
                assert 'budget_shop_branch' in client.custom_recognition_list
            finally:
                client.disconnect()
                try:
                    output, _ = process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.communicate(timeout=5)
                    raise AssertionError('Agent did not exit after disconnect')
            assert process.returncode == 0, output
            print(json.dumps({'connected': True, 'agent_exit_code': process.returncode}))
        """)
        result = subprocess.run([sys.executable, "-X", "utf8", "-c", script, str(ROOT)],
                                capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(json.loads(result.stdout)["connected"])


class AgentPackagingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            with patch.object(sys, "argv", ["install.py", "v0.0.0-test", "win", "x86_64"]):
                cls.installer = runpy.run_path(str(ROOT / "tools/install.py"), run_name="runtime_test")
        finally:
            sys.path.pop(0)
        cls.namespace = cls.installer["install_agent"].__globals__

    def test_version_conversion_and_rejection(self):
        convert = self.installer["python_framework_version"]
        for native, expected in [("v5.16.1", "5.16.1"), ("v6.0.0-beta.3", "6.0.0b3"),
                                 ("v6.0.0-rc.2", "6.0.0rc2")]:
            with self.subTest(native=native):
                self.assertEqual(convert(native), expected)
        with self.assertRaises(ValueError):
            convert("invalid")

    def test_download_version_works_for_all_targets_without_loading_native(self):
        resolve = self.installer["agent_framework_version"]
        with patch.dict(os.environ, {"MAAFW_RESOLVED_VERSION": "v5.16.1"}), \
             patch.object(ctypes, "CDLL", side_effect=AssertionError("Must not load target native")):
            for target in ("win", "macos", "linux", "android"):
                for architecture in ("aarch64", "x86_64"):
                    with self.subTest(target=target, architecture=architecture), \
                         patch.dict(self.namespace, os_name=target, arch=architecture):
                        self.assertEqual(resolve(), "v5.16.1")

    def test_agent_copy_pins_sdk_to_package_and_ignores_cache(self):
        debug = ROOT / "debug"
        debug.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="runtime-package-", dir=debug) as temporary:
            project = Path(temporary).resolve()
            self.assertTrue(project.is_relative_to(debug.resolve()))
            (project / "agent/__pycache__").mkdir(parents=True)
            (project / "agent/main.py").write_text("# agent entry\n", encoding="utf-8")
            (project / "agent/__pycache__/cached.pyc").write_bytes(b"cache")
            (project / "agent/requirements.txt").write_text("maafw==0.0.0\n", encoding="utf-8")
            destination = project / "package"
            with patch.dict(self.namespace, working_dir=project, install_path=destination), \
                 patch.dict(os.environ, {"MAAFW_RESOLVED_VERSION": "v5.16.1"}):
                self.installer["install_agent"]()
            self.assertTrue((destination / "agent/main.py").is_file())
            self.assertFalse((destination / "agent/__pycache__").exists())
            self.assertEqual((destination / "agent/requirements.txt").read_text(encoding="utf-8"), "maafw==5.16.1\n")
            self.assertEqual((destination / "agent/framework-version.txt").read_text(encoding="utf-8"), "v5.16.1\n")

    def test_installed_interface_points_to_the_packaged_agent(self):
        debug = ROOT / "debug"
        debug.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="runtime-interface-", dir=debug) as temporary:
            project = Path(temporary).resolve()
            self.assertTrue(project.is_relative_to(debug.resolve()))
            (project / "assets/resource").mkdir(parents=True)
            (project / "assets/interface.json").write_text(json.dumps({
                "version": "old", "agent": {"child_exec": "python", "child_args": ["-u", "../agent/main.py"]}
            }), encoding="utf-8")
            destination = project / "package"
            with patch.dict(self.namespace, working_dir=project, install_path=destination, version="v1.2.3", configure_ocr_model=lambda: None):
                self.installer["install_resource"]()
            interface = json.loads((destination / "interface.json").read_text(encoding="utf-8"))
            self.assertEqual(interface["agent"]["child_args"], ["-u", "./agent/main.py"])
            self.assertEqual(interface["version"], "v1.2.3")


if __name__ == "__main__":
    unittest.main()
