#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Description: 加载并更新YAML配置文件
Author: he.cl
Date: 2025-07-08
"""

import yaml
from pathlib import Path
import numpy as np
import re


class NumpyArrayEncoder(yaml.SafeDumper):
    def represent_data(self, data):
        if isinstance(data, np.ndarray):
            return self.represent_list(data.tolist())
        return super(NumpyArrayEncoder, self).represent_data(data)


def save_config(update_data: dict, config_path: str = "config.yaml"):
    """
    更新YAML文件中的特定配置项，同时保留文件的原始结构、注释和空白行。

    Args:
        update_data (dict): 包含要更新的键值对的字典。
        config_path (str, optional): YAML配置文件的路径. 默认为 "config.yaml".
    """
    config_file = Path(config_path)
    if not config_file.is_file():
        print(f"警告：配置文件未找到，无法更新：{config_path}")
        return

    try:
        with open(config_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # 将要更新的字典展平为 'parent_key.child_key' 的格式
        def flatten_dict(d, parent_key="", sep="."):
            items = []
            for k, v in d.items():
                new_key = parent_key + sep + k if parent_key else k
                if isinstance(v, dict):
                    items.extend(flatten_dict(v, new_key, sep=sep).items())
                else:
                    items.append((new_key, v))
            return dict(items)

        flat_update_data = flatten_dict(update_data)
        updated_lines = []
        updated_keys = set()

        for line in lines:
            line_stripped = line.strip()
            # 检查行是否是有效的键值对
            if ":" in line_stripped and not line_stripped.startswith("#"):
                parts = line_stripped.split(":", 1)
                key = parts[0].strip()
                # 遍历更新数据以找到匹配的键
                for full_key, new_value in flat_update_data.items():
                    # 使用正则表达式匹配 key，考虑到缩进和父级 key
                    # 例如，匹配 '  mean: ' 或 'mean: '
                    match = re.search(r"^\s*" + re.escape(key) + r"\s*:", line)
                    if match and full_key.endswith(key):
                        # 找到匹配的键，更新该行
                        # 保留原始的缩进和键，只替换值
                        indent = line.find(key)
                        formatted_value = yaml.dump(
                            new_value, Dumper=NumpyArrayEncoder, default_flow_style=True
                        ).strip()
                        new_line = line[:indent] + key + ": " + formatted_value
                        updated_lines.append(new_line + "\n")
                        updated_keys.add(full_key)
                        break  # 找到并更新后，跳出内层循环
                else:
                    # 如果内层循环正常结束（即没有找到匹配的键），则保留原行
                    updated_lines.append(line)
            else:
                # 保留所有注释行、空白行等
                updated_lines.append(line)

        # 检查是否有未更新的键（不应该发生，但作为安全措施）
        if len(updated_keys) != len(flat_update_data):
            print("警告：部分配置项未找到或未更新。")

        with open(config_file, "w", encoding="utf-8") as f:
            f.writelines(updated_lines)

        print(f"配置已成功更新并保存至: {config_path}")
    except Exception as e:
        print(f"错误：更新配置文件时发生异常: {e}")


def load_config(config_path: str = "config.yaml"):
    """
    加载并解析YAML配置文件。
    """
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"Config file not found at the project root: {config_path}")

    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


# --- 创建一个全局配置对象 ---
try:
    global_config = load_config()
except FileNotFoundError as e:
    print(f"Error: {e}. Please make sure 'config.yaml' exists in the project root directory.")
    global_config = {}
