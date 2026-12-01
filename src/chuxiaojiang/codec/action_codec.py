"""2086 维 UCCI 动作字典的稳定编解码与 180° 镜像映射。"""

import hashlib
import json
import operator
from pathlib import Path

from chuxiaojiang.core.move import Move
from chuxiaojiang.notation.iccs import iccs_move, mirror_index

ACTION_FORMAT = "xiangqi-action-v1"
EXPECTED_SIZE = 2086


def _default_actions_path() -> Path:
    """按 __file__ 定位仓库根目录下的字典文件，不依赖进程 cwd。"""
    root = Path(__file__).resolve().parents[3]
    return root / "assets" / "action_map" / "actions.json"


def _canonical_sha256(actions: list[str]) -> str:
    """按构建脚本同一规范重算 SHA-256：动作串逐行拼接并保留末尾换行。"""
    canonical = "\n".join(actions) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ActionCodec:
    """UCCI 动作字典编解码器：动作 ID 即 (from, to) 稳定排序后的下标。"""

    def __init__(self, path: Path | None = None) -> None:
        actions_path = path or _default_actions_path()
        payload = json.loads(actions_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"动作字典 JSON 顶层必须为对象：{actions_path}")
        if payload.get("format") != ACTION_FORMAT:
            raise ValueError(
                f"动作字典 format={payload.get('format')!r}，应为 {ACTION_FORMAT!r}：{actions_path}"
            )
        actions = payload.get("actions")
        if not isinstance(actions, list):
            raise ValueError(f"动作字典 actions 字段缺失或非列表：{actions_path}")
        for index, text in enumerate(actions):
            if not isinstance(text, str):
                raise ValueError(
                    f"动作字典 actions[{index}] 不是字符串：{text!r}：{actions_path}"
                )
        size = payload.get("size")
        if size != len(actions):
            raise ValueError(
                f"动作字典 size={size} 与 actions 长度 {len(actions)} 不一致：{actions_path}"
            )
        if size != EXPECTED_SIZE:
            raise ValueError(
                f"动作字典 size={size}，与冻结基线 {EXPECTED_SIZE} 不一致：{actions_path}"
            )
        recorded_sha = payload.get("sha256")
        actual_sha = _canonical_sha256(actions)
        if recorded_sha != actual_sha:
            raise ValueError(
                f"动作字典 SHA-256 校验失败：记录值 {recorded_sha}，"
                f"实算值 {actual_sha}：{actions_path}"
            )

        try:
            moves = [Move.from_iccs(text) for text in actions]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"动作字典包含非法 ICCS 动作串：{actions_path}：{exc}") from exc
        action_ids: dict[tuple[int, int], int] = {}
        duplicate: Move | None = None
        for action_id, move in enumerate(moves):
            key = (move.from_sq, move.to_sq)
            if key in action_ids:
                if duplicate is None:
                    duplicate = move
                continue
            action_ids[key] = action_id
        if duplicate is not None:
            raise ValueError(
                f"动作字典存在重复走法 {duplicate.iccs()}，"
                f"违反动作 ID 唯一约束：{actions_path}"
            )

        self._size = size
        self._moves = moves
        self._action_ids = action_ids

    @property
    def size(self) -> int:
        return self._size

    def get_action_size(self) -> int:
        return self._size

    def encode(self, move: Move) -> int:
        """走法 → 动作 ID；未知走法抛 KeyError（提示字典版本不一致）。"""
        try:
            return self._action_ids[(move.from_sq, move.to_sq)]
        except KeyError as exc:
            raise KeyError(
                f"走法 {move.iccs()} 不在动作字典中（size={self._size}），请确认动作字典版本一致"
            ) from exc

    def decode(self, action_id: int) -> Move:
        """动作 ID → 走法；类型非法或越界抛 ValueError。"""
        if isinstance(action_id, bool):
            raise ValueError(f"动作 ID 类型非法：{action_id!r}（不得为 bool）")
        try:
            action_id = operator.index(action_id)
        except TypeError as exc:
            raise ValueError(f"动作 ID 类型非法：{action_id!r}（须为整数类型）") from exc
        if not 0 <= action_id < self._size:
            raise ValueError(f"动作 ID 越界：{action_id}，有效范围为 [0, {self._size})")
        return self._moves[action_id]

    def mirror(self, action_id: int) -> int:
        """180° 旋转 + 换色对应的动作 ID；查不中说明字典未满足镜像封闭。"""
        move = self.decode(action_id)
        mirrored_from = mirror_index(move.from_sq)
        mirrored_to = mirror_index(move.to_sq)
        try:
            return self._action_ids[(mirrored_from, mirrored_to)]
        except KeyError as exc:
            raise ValueError(
                f"镜像走法 {iccs_move(mirrored_from, mirrored_to)}（动作 {action_id}）"
                f"不在动作字典中，字典未满足镜像封闭"
            ) from exc
