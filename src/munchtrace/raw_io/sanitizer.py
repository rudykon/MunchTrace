"""Repair malformed sensor rows on a temporary copy."""

import math
import re
from pathlib import Path

import numpy as np

from .signals import COLUMNS, numeric_chunks

_NUMBER = re.compile("^[+-]?(?:(?:[0-9]+(?:\\.[0-9]*)?)|(?:\\.[0-9]+))(?:[eE][+-]?[0-9]+)?$")
_HEADER = "\t".join(COLUMNS)
_SENSORS = (("acc", 0, range(47, 50)), ("gyro", 2, range(50, 53)), ("ppg", 1, range(3, 47)))


def _finite(text: str) -> bool:
    text = text.strip()
    if not _NUMBER.fullmatch(text):
        return False
    try:
        return math.isfinite(float(text))
    except (OverflowError, ValueError):
        return False


def _check(path: Path) -> None:
    for rows in numeric_chunks(path):
        for col in (0, 2):
            t = rows[:, col]
            active = (t > 946684800000) & (t < 4102444800000)
            if np.any(active & (t != np.floor(t))):
                raise ValueError("non-integer sensor timestamp")


def sanitize_if_needed(path: Path) -> dict:
    path = Path(path)
    try:
        _check(path)
        return {
            "modified": False,
            "dropped_rows": 0,
            "masked_acc": 0,
            "masked_gyro": 0,
            "masked_ppg": 0,
        }
    except ValueError:
        stats = {
            "modified": True,
            "dropped_rows": 0,
            "masked_acc": 0,
            "masked_gyro": 0,
            "masked_ppg": 0,
        }
        replacement = path.with_suffix(".sanitized")
        found = False
        try:
            with (
                path.open("r", encoding="utf-8", newline="") as src,
                replacement.open("w", encoding="utf-8", newline="") as out,
            ):
                for line in src:
                    if not found:
                        pos = line.find(_HEADER)
                        if pos >= 0:
                            found = True
                        out.write(line)
                        continue
                    if not line.strip() or line.startswith("ACC_TIME\t"):
                        out.write(line)
                        continue
                    body = line.rstrip("\r\n")
                    fields = body.split("\t")
                    if len(fields) != len(COLUMNS):
                        stats["dropped_rows"] += 1
                        continue
                    changed = False
                    for name, ti, indices in _SENSORS:
                        valid = _finite(fields[ti]) and all((_finite(fields[j]) for j in indices))
                        if valid and name != "ppg":
                            stamp = float(fields[ti])
                            if 946684800000 < stamp < 4102444800000 and (not stamp.is_integer()):
                                valid = False
                        if not valid:
                            fields[ti] = "0"
                            for j in indices:
                                fields[j] = "0"
                            stats["masked_" + name] += 1
                            changed = True
                    if changed:
                        ending = line[len(body) :] or "\n"
                        out.write("\t".join(fields) + ending)
                    else:
                        out.write(line)
            if not found:
                raise ValueError("缺少完整的53列表头")
            _check(replacement)
            replacement.replace(path)
            return stats
        finally:
            replacement.unlink(missing_ok=True)
