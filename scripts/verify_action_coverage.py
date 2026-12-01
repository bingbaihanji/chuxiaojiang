"""动作字典完整性、合法着法覆盖、镜像往返与配置 SHA 校验（自检脚本）。"""

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

from chuxiaojiang.codec.action_codec import ActionCodec
from chuxiaojiang.core.game_state import GameState
from chuxiaojiang.core.move import Move
from chuxiaojiang.notation.iccs import mirror_index

ROOT = Path(__file__).resolve().parents[1]
ACTIONS_PATH = ROOT / "assets" / "action_map" / "actions.json"
MANIFEST_PATH = ROOT / "assets" / "action_map" / "manifest.json"
CONFIG_PATH = ROOT / "configs" / "default.yaml"
EXPECTED_SIZE = 2086
SEED = 42
MAX_PLIES = 200


def check_all_actions(codec: ActionCodec, failures: list[str]) -> None:
    """逐 id 校验 decode→encode 往返、双重镜像与镜像坐标语义。"""
    for action_id in range(codec.size):
        try:
            move = codec.decode(action_id)
            if codec.encode(move) != action_id:
                failures.append(f"动作 {action_id}（{move.iccs()}）encode 往返不一致")
            mirrored_id = codec.mirror(action_id)
            if codec.mirror(mirrored_id) != action_id:
                failures.append(f"动作 {action_id}（{move.iccs()}）双重镜像未回到原 id")
            expected = Move(mirror_index(move.from_sq), mirror_index(move.to_sq))
            if codec.decode(mirrored_id) != expected:
                failures.append(f"动作 {action_id} 镜像 id {mirrored_id} 解码不是 180° 镜像走法")
        except (KeyError, ValueError) as exc:
            failures.append(f"动作 {action_id} 校验异常：{exc}")


def check_random_games(
    codec: ActionCodec, games: int, failures: list[str]
) -> tuple[int, int]:
    """随机合法对局中逐局面校验全部合法着法可编码且可还原。"""
    rng = random.Random(SEED)
    covered_actions: set[int] = set()
    total_plies = 0
    for game_index in range(games):
        game = GameState()
        ply = 0
        while ply < MAX_PLIES:
            legal = game.legal_moves()
            if not legal:
                break
            for move in legal:
                try:
                    action_id = codec.encode(move)
                except KeyError as exc:
                    failures.append(f"对局 {game_index} 第 {ply} 手 {move.iccs()} 无法编码：{exc}")
                    continue
                if codec.decode(action_id) != move:
                    failures.append(f"对局 {game_index} 第 {ply} 手 {move.iccs()} 解码不一致")
                covered_actions.add(action_id)
            game.make_move(rng.choice(legal))
            ply += 1
            total_plies += 1
    return len(covered_actions), total_plies


def check_manifest(manifest: object, sha256: str, failures: list[str]) -> None:
    """校验 manifest.json 的 size 与 sha256 和 actions.json 一致。"""
    if not isinstance(manifest, dict):
        failures.append("manifest.json 根节点不是 JSON 对象")
        return
    if manifest.get("size") != EXPECTED_SIZE:
        failures.append(
            f"manifest.json 的 size={manifest.get('size')!r}，与冻结基线 {EXPECTED_SIZE} 不一致"
        )
    if manifest.get("sha256") != sha256:
        failures.append(
            f"manifest.json 的 sha256={manifest.get('sha256')} 与 actions.json 不一致"
        )


def check_config_size(manifest: dict, failures: list[str]) -> None:
    """校验 configs/default.yaml 的 action.size 与 manifest 一致。"""
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    configured = (config.get("action") or {}).get("size")
    if configured != manifest.get("size"):
        failures.append(
            f"configs/default.yaml 的 action.size={configured!r} "
            f"与 manifest.json 的 size={manifest.get('size')!r} 不一致"
        )


def check_config_sha(manifest: dict, failures: list[str]) -> bool:
    """配置已填字典指纹时与 manifest 比对；为 null 时打印待填充提示。"""
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    configured = (config.get("action") or {}).get("dictionary_sha256")
    if configured is None:
        print("提示：configs/default.yaml 的 action.dictionary_sha256 为 null，配置级 SHA 比对跳过")
        return False
    if str(configured) != manifest.get("sha256"):
        failures.append(
            f"configs/default.yaml 的 action.dictionary_sha256={configured} 与 manifest.json 不一致"
        )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="动作字典完整性、覆盖率、镜像往返与 SHA 校验")
    parser.add_argument("--games", type=int, default=20, help="随机对局数量（默认 20）")
    args = parser.parse_args()
    if args.games < 1:
        parser.error(f"--games 必须为正整数，当前为 {args.games}")

    try:
        codec = ActionCodec()
    except (OSError, ValueError) as exc:
        print(f"动作字典加载失败：{exc}")
        return 1
    payload = json.loads(ACTIONS_PATH.read_text(encoding="utf-8"))
    sha256 = payload["sha256"]
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"动作清单加载失败：{exc}")
        return 1
    if not isinstance(manifest, dict):
        print(f"动作清单格式非法：根节点须为 JSON 对象，实际为 {type(manifest).__name__}")
        return 1
    print(f"动作字典: size={codec.size} sha256={sha256}")

    failures: list[str] = []
    if codec.size != EXPECTED_SIZE:
        failures.append(f"动作字典 size={codec.size}，与冻结基线 {EXPECTED_SIZE} 不一致")

    before = len(failures)
    check_manifest(manifest, sha256, failures)
    print("manifest size/SHA 一致性:", "PASS" if len(failures) == before else "FAIL")

    before = len(failures)
    check_all_actions(codec, failures)
    print("动作往返/双重镜像/镜像坐标:", "PASS" if len(failures) == before else "FAIL")

    before = len(failures)
    covered, plies = check_random_games(codec, args.games, failures)
    print(
        f"随机对局合法着法覆盖: {'PASS' if len(failures) == before else 'FAIL'}"
        f"（对局 {args.games}，覆盖动作 {covered}，总手数 {plies}）"
    )

    before = len(failures)
    check_config_size(manifest, failures)
    print("配置 action.size 比对:", "PASS" if len(failures) == before else "FAIL")

    before = len(failures)
    compared = check_config_sha(manifest, failures)
    if not compared:
        print("配置 SHA-256 比对: SKIP（dictionary_sha256 为 null）")
    else:
        print("配置 SHA-256 比对:", "PASS" if len(failures) == before else "FAIL")

    if failures:
        print(f"共 {len(failures)} 项失败：")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print(f"ActionCodec 覆盖率验证 PASS（size={codec.size}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
