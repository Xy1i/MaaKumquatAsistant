"""候选识别实际使用的 ONNX Runtime 接口；按 1.24.4 核对。"""

from collections.abc import Sequence


class SessionOptions:
    intra_op_num_threads: int
    inter_op_num_threads: int


class NodeArg:
    @property
    def name(self) -> str: ...


class InferenceSession:
    def __init__(
        self,
        path_or_bytes: str,
        sess_options: SessionOptions | None = None,
        providers: Sequence[str] | None = None,
    ) -> None: ...

    def get_inputs(self) -> Sequence[NodeArg]: ...

    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: dict[str, object],
    ) -> Sequence[object]: ...
