"""从 catalogue 生成费用、弈子名称下拉选项；不连接游戏。"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[1]
CATALOGUE_PATH = Path("assets/resource/catalogue/大橘大利_英雄.csv")
OPTIONS_PATH = Path("assets/options/大橘大利_budget_shop_heroes.json")


def target_override(name: str) -> dict[str, Any]:
    # 名称与预算放在不同字段，避免多个选项覆盖同一块 custom_action_param。
    return {"BudgetShop": {"attach": {"target_name": name}}}


def build_options(catalogue_path: Path) -> dict[str, Any]:
    groups: dict[int, list[tuple[str, str]]] = {}
    seen: set[str] = set()
    with Path(catalogue_path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"官网编号", "名称", "基础费用"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("英雄资料表需要官网编号、名称和基础费用三列")
        for row in reader:
            hero_id = row.get("官网编号")
            name = row.get("名称")
            cost_text = row.get("基础费用")
            if not isinstance(hero_id, str) or not isinstance(name, str) or not isinstance(cost_text, str):
                raise ValueError(f"英雄资料不完整：{row}")
            hero_id, name, cost_text = hero_id.strip(), name.strip(), cost_text.strip()
            if not hero_id or not name or not cost_text.isascii() or not cost_text.isdecimal():
                raise ValueError(f"英雄资料不完整：{row}")
            cost = int(cost_text)
            if cost < 1 or hero_id in seen:
                raise ValueError(f"英雄费用无效或编号重复：{hero_id}")
            seen.add(hero_id)
            groups.setdefault(cost, []).append((hero_id, name))
    if not groups:
        raise ValueError("英雄资料表没有可供选择的弈子")

    options: dict[str, Any] = {
        "BudgetShopCost": {
            "type": "select",
            "label": "弈子基础费用",
            "description": "先选费用，再选弈子名字；商店实际购买价仍以画面为准。",
            "default_case": "未选择",
            "cases": [{
                "name": "未选择",
                "label": "请选择费用",
                "pipeline_override": target_override(""),
            }],
        },
    }
    for cost in sorted(groups):
        option_key = f"BudgetShopHeroCost{cost}"
        options["BudgetShopCost"]["cases"].append({
            "name": f"{cost}费",
            "option": [option_key],
        })
        cases = [{
            "name": "未选择",
            "label": "请选择弈子",
            "pipeline_override": target_override(""),
        }]
        for hero_id, name in groups[cost]:
            cases.append({
                "name": hero_id,
                "label": name,
                "pipeline_override": target_override(name),
            })
        options[option_key] = {
            "type": "select",
            "label": "弈子名称",
            "default_case": "未选择",
            "cases": cases,
        }
    return {"option": options}


def generate_shop_options(project_dir: Path = PROJECT_DIR, *, check: bool = False) -> dict[str, Any]:
    project_dir = Path(project_dir)
    result = build_options(project_dir / CATALOGUE_PATH)
    destination = project_dir / OPTIONS_PATH
    if check:
        if not destination.is_file() or json.loads(destination.read_text(encoding="utf-8-sig")) != result:
            raise ValueError("弈子下拉选项未同步，请运行 python tools/generate_shop_options.py")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只检查下拉选项是否与 CSV 一致")
    args = parser.parse_args()
    try:
        result = generate_shop_options(check=args.check)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    options = result["option"]
    heroes = sum(len(option["cases"]) - 1 for key, option in options.items() if key != "BudgetShopCost")
    print(f"{'检查通过' if args.check else '已生成'}：{len(options) - 1} 个费用分组，{heroes} 位弈子。")


if __name__ == "__main__":
    main()
