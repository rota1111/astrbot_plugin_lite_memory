"""Validated strength policy; no model can override these values."""

import math

DEFAULTS = {
    "mid_initial": 50.0,
    "long_initial": 80.0,
    "mid_decay_per_day": 2.0,
    "long_decay_per_day": 0.2,
    "mid_support_gain": 15.0,
    "long_support_gain": 10.0,
    "archive_threshold": 10.0,
    "promotion_threshold": 80.0,
    "promotion_min_days": 2.0,
}


def policy(config=None):
    result = dict(DEFAULTS)
    for key in result:
        if config and key in config:
            value = float(config[key])
            if not math.isfinite(value):
                raise ValueError(f"{key} 必须是有限数字")
            result[key] = value
    if not 0 <= result["archive_threshold"] < result["promotion_threshold"] <= 100:
        raise ValueError("需要 0 <= 归档阈值 < 晋升阈值 <= 100")
    for key in ("mid_initial", "long_initial"):
        if not result["archive_threshold"] < result[key] <= 100:
            raise ValueError(f"{key} 必须大于归档阈值且不超过100")
    for key in (
        "mid_decay_per_day",
        "long_decay_per_day",
        "mid_support_gain",
        "long_support_gain",
    ):
        if result[key] < 0:
            raise ValueError(f"{key} 不能小于0")
    if (
        result["promotion_min_days"] < 2
        or not result["promotion_min_days"].is_integer()
    ):
        raise ValueError("晋升至少需要两个不同日期的用户证据")
    return result
