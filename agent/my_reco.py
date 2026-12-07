# 未覆盖的 SDK 模块仍保留声明缺失警告，其他严格检查不变。
# pyright: reportMissingTypeStubs=warning

import json
from typing import TypeAlias

from maa.agent.agent_server import AgentServer
from maa.custom_recognition import CustomRecognition
from maa.context import Context


JsonValue: TypeAlias = (
    str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
)


@AgentServer.custom_recognition("find_smallest_number")
class SmallestNumberRecognition(CustomRecognition):
    def analyze(
        self,
        context: Context,
        argv: CustomRecognition.AnalyzeArg,
    ) -> CustomRecognition.AnalyzeResult:

        try:
            param: JsonValue = json.loads(argv.custom_recognition_param or "{}")
        except json.JSONDecodeError:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"error": "custom_recognition_param 必须是合法 JSON"},
            )

        if not isinstance(param, dict):
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"error": "custom_recognition_param 必须是 JSON 对象"},
            )

        candidate_rois = param.get("candidate_rois")
        if not isinstance(candidate_rois, list) or not candidate_rois:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"error": "candidate_rois 不能为空"},
            )

        rois: list[list[int]] = []
        for roi in candidate_rois:
            if not isinstance(roi, list) or len(roi) != 4:
                return CustomRecognition.AnalyzeResult(
                    box=None,
                    detail={"error": "每个 ROI 必须包含 x、y、width、height 四个整数"},
                )

            x, y, width, height = roi
            if not (
                isinstance(x, int)
                and isinstance(y, int)
                and isinstance(width, int)
                and isinstance(height, int)
            ):
                return CustomRecognition.AnalyzeResult(
                    box=None,
                    detail={"error": "每个 ROI 必须包含 x、y、width、height 四个整数"},
                )

            rois.append([x, y, width, height])

        res: list[float | None] = []

        for roi in rois:
            # 找到 pipeline 中名为 "RecognizeNumber" 的节点，并执行它的识别逻辑
            reco_detail = context.run_recognition(
                "RecognizeNumber",
                argv.image,  # 使用当前获取到的图片
                pipeline_override={  # 临时覆盖节点参数
                    "RecognizeNumber": {  # 要覆盖的节点的名称
                        "roi": roi,  # 覆盖识别区域
                        "only_rec": True,  # 不进行文本检测，直接进行识别
                    }
                },
            )

            if reco_detail is None or not reco_detail.hit:
                print(f"无法读取到内容 {roi}")
                res.append(None)
                continue

            best_result = getattr(reco_detail, "best_result", None)
            text_value = getattr(best_result, "text", None)
            if not isinstance(text_value, str):
                print(f"无法读取到内容 {roi}")
                res.append(None)
                continue

            text = text_value
            try:
                number = float(text)
            except ValueError:
                print(f"{text} 不是数字!")
                res.append(None)
                continue

            res.append(number)

        if not res or None in res:
            return CustomRecognition.AnalyzeResult(
                box=None,
                detail={"error": "存在无法读取到内容"},
            )

        numbers = [value for value in res if value is not None]
        min_index = numbers.index(min(numbers))
        return CustomRecognition.AnalyzeResult(
            box=rois[min_index],
            detail={"smallest_number": numbers[min_index]},
        )
