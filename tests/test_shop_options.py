"""验证下拉选项与 catalogue 同步，并且不会自动选中首位弈子。"""

import csv
import json
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

from tools.generate_shop_options import CATALOGUE_PATH, OPTIONS_PATH, build_options, generate_shop_options


ROOT = Path(__file__).resolve().parents[1]


class ShopOptionsTests(unittest.TestCase):
    def test_all_catalogue_heroes_are_in_their_own_cost_group(self) -> None:
        with (ROOT / CATALOGUE_PATH).open(encoding="utf-8-sig", newline="") as stream:
            heroes = list(csv.DictReader(stream))
        options = build_options(ROOT / CATALOGUE_PATH)["option"]
        costs = sorted({int(row["基础费用"]) for row in heroes})
        self.assertEqual([case["name"] for case in options["BudgetShopCost"]["cases"][1:]],
                         [f"{cost}费" for cost in costs])
        for cost in costs:
            group = options[f"BudgetShopHeroCost{cost}"]
            actual = {case["name"]: case["label"] for case in group["cases"][1:]}
            expected = {row["官网编号"]: row["名称"] for row in heroes if int(row["基础费用"]) == cost}
            self.assertEqual(actual, expected)
            for case in group["cases"][1:]:
                self.assertEqual(case["pipeline_override"]["BudgetShop"]["attach"]["target_name"], case["label"])
        for option in options.values():
            self.assertEqual(option["default_case"], "未选择")
            self.assertEqual(option["cases"][0]["pipeline_override"]["BudgetShop"]["attach"]["target_name"], "")

    def test_generated_file_matches_current_csv(self) -> None:
        generate_shop_options(ROOT, check=True)

    def test_catalogue_change_requires_regeneration_and_can_add_new_cost(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / CATALOGUE_PATH
            path.parent.mkdir(parents=True)
            def write(rows: list[dict[str, str]]) -> None:
                with path.open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["官网编号", "名称", "基础费用"])
                    writer.writeheader()
                    writer.writerows(rows)
            rows = [{"官网编号": "1", "名称": "测试弈子", "基础费用": "2"}]
            write(rows)
            with self.assertRaises(ValueError):
                generate_shop_options(root, check=True)
            generate_shop_options(root)
            generate_shop_options(root, check=True)
            rows.append({"官网编号": "2", "名称": "新弈子", "基础费用": "8"})
            write(rows)
            with self.assertRaises(ValueError):
                generate_shop_options(root, check=True)
            generate_shop_options(root)
            generated = json.loads((root / OPTIONS_PATH).read_text(encoding="utf-8"))
            self.assertEqual(generated["option"]["BudgetShopHeroCost8"]["cases"][1]["label"], "新弈子")
            generate_shop_options(root, check=True)

    def test_duplicate_ids_are_not_silently_replaced(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "英雄.csv"
            path.write_text("官网编号,名称,基础费用\n1,英雄甲,2\n1,英雄乙,3\n", encoding="utf-8-sig")
            with self.assertRaises(ValueError):
                build_options(path)

    def test_incomplete_catalogue_rows_fail_with_a_readable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "英雄.csv"
            path.write_text("官网编号,名称,基础费用\n1,英雄甲\n", encoding="utf-8-sig")
            with self.assertRaisesRegex(ValueError, "英雄资料不完整"):
                build_options(path)

    def test_ui_keeps_target_separate_from_budget_and_clears_each_method(self) -> None:
        interface: dict[str, Any] = json.loads((ROOT / "assets/interface.json").read_text(encoding="utf-8"))
        options = interface["option"]
        self.assertIn("options/大橘大利_budget_shop_heroes.json", interface["import"])
        self.assertEqual(options["BudgetShopTargetMethod"]["default_case"], "手动填写")
        for case in options["BudgetShopTargetMethod"]["cases"]:
            self.assertEqual(case["pipeline_override"]["BudgetShop"]["attach"]["target_name"], "")
        budget = options["BudgetShopParameters"]["pipeline_override"]["BudgetShop"]["custom_action_param"]
        self.assertNotIn("target_name", budget)
        self.assertEqual((budget["budget"], budget["quantity"]), ("{budget}", "{quantity}"))
        manual = options["BudgetShopManualTarget"]["pipeline_override"]["BudgetShop"]
        self.assertEqual(manual["attach"]["target_name"], "{target_name}")

    def test_install_resource_copies_the_imported_options(self) -> None:
        debug = ROOT / "debug"
        debug.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="dropdown-package-", dir=debug) as temporary:
            project = Path(temporary).resolve()
            self.assertTrue(project.is_relative_to(debug.resolve()))
            (project / "assets/resource").mkdir(parents=True)
            shutil.copy2(ROOT / "assets/interface.json", project / "assets/interface.json")
            shutil.copytree(ROOT / "assets/options", project / "assets/options")
            sys.path.insert(0, str(ROOT / "tools"))
            try:
                with patch.object(sys, "argv", ["install.py", "v0.0.0-test", "win", "x86_64"]):
                    namespace = runpy.run_path(str(ROOT / "tools/install.py"), run_name="dropdown_package_test")
            finally:
                sys.path.pop(0)
            install = namespace["install_resource"]
            output = project / "package"
            with patch.dict(install.__globals__, working_dir=project, install_path=output,
                            configure_ocr_model=lambda: None):
                install()
            interface: dict[str, Any] = json.loads((output / "interface.json").read_text(encoding="utf-8"))
            for relative in interface["import"]:
                self.assertTrue((output / relative).is_file())
            self.assertEqual(json.loads((output / "options/大橘大利_budget_shop_heroes.json").read_text(encoding="utf-8")),
                             generate_shop_options(ROOT, check=True))


if __name__ == "__main__":
    unittest.main()
