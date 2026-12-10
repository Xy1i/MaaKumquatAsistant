"""把模拟的逐项结果包装成 Maa And/Or 的原生返回结构。"""

from types import SimpleNamespace


def batch_response(params, recognize):
    rows = []
    for wrapper in params["all_of"]:
        spec = wrapper["any_of"][0]
        result = recognize(spec)
        if result is None:
            return None
        raw = result.raw_detail
        if isinstance(raw, dict) and "all" in raw:
            raw = dict(raw)
            best = vars(result.best_result) if result.hit and result.best_result is not None else None
            raw["best"] = best
            raw["filtered"] = [best] if best is not None else []
        children = [{"algorithm": "OCR", "detail": raw}]
        if not result.hit:
            children.append({"algorithm": "DirectHit", "detail": {}})
        rows.append({"algorithm": "Or", "detail": children})
    return SimpleNamespace(hit=True, raw_detail=rows)
