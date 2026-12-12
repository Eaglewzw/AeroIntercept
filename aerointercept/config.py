"""YAML 配置加载，支持点号访问（cfg.camera.focal_length）"""
import os
import yaml

DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")


class DotDict(dict):
    """支持属性访问的 dict（递归）"""

    def __getattr__(self, key):
        try:
            v = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        return DotDict(v) if isinstance(v, dict) else v

    __setattr__ = dict.__setitem__


def load_config(path=None) -> DotDict:
    path = DEFAULT_CONFIG if path is None else path
    with open(path, "r", encoding="utf-8") as f:
        values = yaml.safe_load(f)
    if not isinstance(values, dict):
        raise ValueError(f"{path}: configuration must be a YAML mapping")
    return DotDict(values)
