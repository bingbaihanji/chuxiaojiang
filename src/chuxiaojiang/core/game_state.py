"""对局状态：在棋盘原语之上维护走子历史、重复局面与终局判定。"""

from dataclasses import dataclass
from enum import Enum

from chuxiaojiang.core.board import BoardState, UndoState
from chuxiaojiang.core.fen import START_FEN, parse_fen, serialize_fen
from chuxiaojiang.core.move import Move
from chuxiaojiang.core.move_generator import generate_legal
from chuxiaojiang.core.piece import BLACK, RED
from chuxiaojiang.core.repetition import (
    VERDICT_DRAW,
    VERDICT_PERPETUAL_CHECK_LOSS,
    classify_repetition,
)
from chuxiaojiang.core.rule_validator import is_in_check


class GameResult(Enum):
    """对局结果；值固定为字符串，便于日志与训练数据落盘。"""

    ONGOING = "ongoing"
    RED_WIN = "red_win"
    BLACK_WIN = "black_win"
    DRAW = "draw"


@dataclass(frozen=True)
class GameStatus:
    """终局判定结果；reason 为空串表示对局仍在进行。"""

    result: GameResult
    reason: str  # "checkmate" / "stalemate" / "threefold_repetition" / "perpetual_check" / ""


def _result_for_loser(loser: int) -> GameResult:
    """败方为 loser（+1 红 / -1 黑）时对应的胜负结果。"""
    if loser == RED:
        return GameResult.BLACK_WIN
    if loser == BLACK:
        return GameResult.RED_WIN
    raise ValueError(f"败方阵营非法: {loser!r}")


class GameState:
    """一盘对局：棋盘 + 着法历史 + 重复/长将判定所需的历史键。

    ``keys[0]`` 为初始局面键；``keys[i]``、``check_flags[i]``、``mover_sides[i]``
    分别对应第 i 手后的局面键、该手是否将军、该手走子方。
    """

    board: BoardState
    moves: list[Move]
    keys: list[int]
    check_flags: list[bool]
    mover_sides: list[int]
    undo_stack: list[tuple[Move, UndoState]]

    def __init__(self, fen: str = START_FEN) -> None:
        self.board = parse_fen(fen)
        self.moves = []
        self.keys = [self.board.zobrist_key]
        self.check_flags = []
        self.mover_sides = []
        self.undo_stack = []

    def legal_moves(self) -> list[Move]:
        """当前局面的全部合法着法。"""
        return generate_legal(self.board)

    def is_legal(self, move: Move) -> bool:
        """判断走法是否为当前合法着法之一（线性扫描，MVP 够用）。"""
        return move in self.legal_moves()

    @property
    def side_in_check(self) -> bool:
        """当前走子方是否被将军。

        走子后 ``make_move`` 已记录同一判定，搜索叶子直接复用，避免重复
        扫描全盘；尚未走子时按棋盘现算。
        """
        if self.check_flags:
            return self.check_flags[-1]
        return is_in_check(self.board)

    def make_move(self, move: Move) -> None:
        """走子并记录历史；不校验合法性，调用方须先经 legal_moves/is_legal 校验。"""
        undo = self.board.make_move_unchecked(move)
        self.undo_stack.append((move, undo))
        self.moves.append(move)
        # 走子后 board.side_to_move 已翻转为对方，对方被将军即表示走子方将军。
        self.check_flags.append(is_in_check(self.board))
        self.mover_sides.append(undo.prev_side)
        self.keys.append(self.board.zobrist_key)

    def unmake_move(self) -> None:
        """撤销最后一手，恢复到走子前的完整状态。"""
        if not self.undo_stack:
            raise ValueError("没有可撤销的着法")
        move, undo = self.undo_stack.pop()
        self.board.unmake_move_unchecked(move, undo)
        self.moves.pop()
        self.check_flags.pop()
        self.mover_sides.pop()
        self.keys.pop()

    def game_status(self) -> GameStatus:
        """终局判定：无合法着法 → 重复/长将 → 对局继续。"""
        if not self.legal_moves():
            # 无合法着法时走子方判负：被将军为将死，未被将军为困毙（中国象棋同样判负）。
            reason = "checkmate" if is_in_check(self.board) else "stalemate"
            return GameStatus(_result_for_loser(self.board.side_to_move), reason)

        verdict = classify_repetition(
            self.keys, self.check_flags, self.mover_sides, self.board.zobrist_key
        )
        if verdict.kind == VERDICT_PERPETUAL_CHECK_LOSS:
            return GameStatus(_result_for_loser(verdict.losing_side), "perpetual_check")
        if verdict.kind == VERDICT_DRAW:
            return GameStatus(GameResult.DRAW, "threefold_repetition")
        return GameStatus(GameResult.ONGOING, "")

    def fen(self) -> str:
        """当前局面的 FEN 字符串。"""
        return serialize_fen(self.board)

    def iccs_moves(self) -> list[str]:
        """已走着法的 ICCS 字符串列表。"""
        return [move.iccs() for move in self.moves]
