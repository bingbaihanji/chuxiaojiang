"""CBL 解析全目录校验脚本。

扫描 ``data/chessmanual`` 全部 ``.cbl``，统计文件/棋局成功与失败，并与
``assets/golden/cbl_scan_reference.txt``（App 仓库参考扫描结果，GB18030）
按文件名逐文件对照；同一次运行内扫描两遍以确认统计确定。

验收：
- 成功文件 ≥ 146、总局数 ≥ 12,700；
- 已知失败 ``河殇.cbl``、``蕉窗逸品.cbl`` 稳定失败；
- 参考对照差异列表输出；两次扫描统计一致；
- 任一断言失败时退出码非 0。
"""

from __future__ import annotations

import re
from pathlib import Path

from chuxiaojiang.data.parsers.cbl import scan_cbl_directory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "chessmanual"
REFERENCE_PATH = PROJECT_ROOT / "assets" / "golden" / "cbl_scan_reference.txt"

KNOWN_FAILURES = {"河殇.cbl", "蕉窗逸品.cbl"}
# 参考扫描因 zlib 失败跳过该文件；本解析按计划回退裸数据，稳定解析出 33 局。
KNOWN_REFERENCE_DIFF = {"2012年合力杯全国象棋冠军邀请赛.cbl": 33}
MIN_OK_FILES = 146
MIN_TOTAL_GAMES = 12_700

_REF_OK_RE = re.compile(r"\[OK\]\s+(.+?\.cbl)\s+games=(\d+)\s+plies=\d+\.\.\d+")
_REF_FAIL_RE = re.compile(r"\[FAIL\]\s+(.+?\.cbl)\s*:\s*(.+)")


def _load_reference(path: Path) -> tuple[dict[str, int], dict[str, str]]:
    """解析参考扫描文本，返回 (按文件名的 ok 局数, 失败原因)。"""
    text = path.read_bytes().decode("gb18030")
    ok_files: dict[str, int] = {}
    fail_files: dict[str, str] = {}
    for line in text.splitlines():
        match = _REF_OK_RE.match(line)
        if match is not None:
            ok_files[match.group(1)] = int(match.group(2))
            continue
        match = _REF_FAIL_RE.match(line)
        if match is not None:
            fail_files[match.group(1)] = match.group(2).strip()
    return ok_files, fail_files


def _summary(
    records: list, failures: list[tuple[str, str]]
) -> tuple[int, int, dict[str, int], tuple[str, ...]]:
    """把一次扫描压缩成确定性的统计元组（供两次运行比较）。"""
    counts: dict[str, int] = {}
    for record in records:
        counts[record.file_path] = counts.get(record.file_path, 0) + 1
    failed_paths = tuple(path for path, _ in failures)
    return len(counts), len(records), counts, failed_paths


def _compare_reference(
    ours_ok: dict[str, int],
    ours_fail: dict[str, str],
    ref_ok: dict[str, int],
    ref_fail: dict[str, str],
) -> list[str]:
    """按文件名对照两套扫描结果，返回差异描述列表。"""
    differences: list[str] = []
    for name in sorted(set(ours_ok) | set(ours_fail) | set(ref_ok) | set(ref_fail)):
        if name in ours_ok and name in ref_ok:
            if ours_ok[name] != ref_ok[name]:
                differences.append(f"[COUNT] {name}: 本解析={ours_ok[name]} 参考={ref_ok[name]}")
        elif name in ours_ok and name in ref_fail:
            message = (
                f"[REF_FAIL_OURS_OK] {name}: 本解析={ours_ok[name]} 局，"
                f"参考失败（{ref_fail[name]}）"
            )
            differences.append(message)
        elif name in ours_ok:
            differences.append(f"[REF_MISSING] {name}: 本解析={ours_ok[name]} 局，参考无记录")
        elif name in ref_ok and name in ours_fail:
            message = (
                f"[REF_OK_OURS_FAIL] {name}: 参考={ref_ok[name]} 局，"
                f"本解析失败（{ours_fail[name]}）"
            )
            differences.append(message)
        elif name in ours_fail and name not in ref_fail:
            differences.append(f"[REF_MISSING] {name}: 本解析失败（{ours_fail[name]}），参考无记录")
        elif name in ref_ok and name not in ours_fail:
            differences.append(f"[REF_ONLY] {name}: 参考={ref_ok[name]} 局，本解析无记录")
        elif name in ref_fail and name not in ours_fail:
            differences.append(f"[REF_ONLY] {name}: 参考失败（{ref_fail[name]}），本解析无记录")
    return differences


def main() -> int:
    records, failures = scan_cbl_directory(DATA_ROOT)
    first = _summary(records, failures)
    ok_files_count, total_games, counts, _ = first

    ref_ok, ref_fail = _load_reference(REFERENCE_PATH)
    # 参考扫描只记录文件名（无目录），对照统一按 basename（当前数据无重名文件）。
    ours_ok = {path.rsplit("/", 1)[-1]: count for path, count in counts.items()}
    ours_fail = {path.rsplit("/", 1)[-1]: reason for path, reason in failures}

    print(f"参考扫描: {REFERENCE_PATH}")
    print(
        f"  参考: ok_files={len(ref_ok)} fail_files={len(ref_fail)} "
        f"games={sum(ref_ok.values())}"
    )
    print(f"解析扫描: {DATA_ROOT}")
    print(f"  解析: ok_files={ok_files_count} fail_files={len(failures)} games={total_games}")
    print()
    print("每文件统计：")
    for path, count in sorted(counts.items()):
        print(f"  games={count}\t{path}")
    if failures:
        print("失败文件：")
        for path, reason in failures:
            print(f"  [FAIL] {path} : {reason}")
    print()

    differences = _compare_reference(ours_ok, ours_fail, ref_ok, ref_fail)
    print(f"参考对照差异: {len(differences)} 项")
    for line in differences:
        print(f"  {line}")
    print()

    records_again, failures_again = scan_cbl_directory(DATA_ROOT)
    second = _summary(records_again, failures_again)
    deterministic = first == second

    failed_names = {path.rsplit("/", 1)[-1] for path, _ in failures}
    unexpected_diffs = [
        line
        for line in differences
        if not any(name in line for name in KNOWN_REFERENCE_DIFF)
    ]
    known_counts_ok = all(
        ours_ok.get(name) == count for name, count in KNOWN_REFERENCE_DIFF.items()
    )
    checks = (
        ("成功文件数 >= 146", ok_files_count >= MIN_OK_FILES),
        (f"总局数 >= {MIN_TOTAL_GAMES}", total_games >= MIN_TOTAL_GAMES),
        (
            "已知失败文件稳定失败（河殇.cbl、蕉窗逸品.cbl）",
            KNOWN_FAILURES <= failed_names,
        ),
        ("已知参考差异文件局数稳定", known_counts_ok),
        ("参考差异仅限已知白名单", not unexpected_diffs),
        ("参考扫描文件已解析", bool(ref_ok) and bool(ref_fail)),
        ("两次扫描统计一致", deterministic),
    )
    failed_checks = 0
    for label, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'} {label}")
        failed_checks += 0 if passed else 1
    if failed_checks == 0:
        print("PASS CBL 解析校验")
        return 0
    print(f"FAIL CBL 解析校验（{failed_checks} 项未通过）")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
