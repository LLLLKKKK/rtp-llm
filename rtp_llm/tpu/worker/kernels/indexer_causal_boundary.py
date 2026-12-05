# SPDX-License-Identifier: Apache-2.0
"""indexer 因果压缩边界——两 vendored 血统共用的单源决策面（U-A1 修复）。"""


def causal_group_limit(token_pos, compression_ratio):
    """token 可见压缩组数的 exclusive 上界。"""
    return (token_pos + 1) // compression_ratio
