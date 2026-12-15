"""Generic GPU ranking for dispatching deep-learning work (cluster-independent).

The order is by approximate sustained training throughput. It is driven mostly by dense BF16/FP16 tensor throughput
with FP32 accumulate and by memory bandwidth, with memory size breaking ties. Datacenter parts come before consumer
parts of similar compute, because GeForce cards halve the FP32-accumulate tensor rate. MIG slices are not ranked.

Measured anchor (DiT-XL/2 fine-tune, batch 64): H200 is about 1.55x an RTX PRO 6000 Blackwell.
Measure your own workload and override the order with config "acquire": {"gpu_priority": [...]} if it differs.

Each entry: (canonical name, memory GiB, aliases). Matching normalizes case and drops non-alphanumerics, so the
Slurm gres names "PRO6000", "rtx_pro_6000" and "RTX-PRO-6000" all match. An unknown type ranks last, with 16 GiB.
"""
import re

RANK = [
    ("B200", 180, ["b200", "gb200"]),
    ("H200", 141, ["h200", "h200nvl", "h200sxm", "gh200"]),
    ("H100", 80, ["h100", "h100sxm", "h100nvl", "h100pcie", "h10080gb"]),
    ("PRO6000", 96, ["pro6000", "rtxpro6000", "rtxpro6000blackwell", "rtx6000pro"]),
    ("L40S", 48, ["l40s"]),
    ("A100-80GB", 80, ["a10080gb", "a100sxm480gb", "a100pcie80gb", "a100x80"]),
    ("A100", 40, ["a100", "a10040gb", "a100sxm440gb", "a100pcie40gb"]),
    ("L40", 48, ["l40"]),
    ("6000ADA", 48, ["6000ada", "rtx6000ada", "rtx6000adageneration"]),
    ("RTX5090", 32, ["rtx5090", "5090", "geforcertx5090"]),
    ("A6000", 48, ["a6000", "rtxa6000"]),
    ("A40", 48, ["a40"]),
    ("RTX4090", 24, ["rtx4090", "4090", "geforcertx4090"]),
    ("A10", 24, ["a10", "a10g"]),
    ("L4", 24, ["l4"]),
    ("A5000", 24, ["a5000", "rtxa5000"]),
    ("RTX3090", 24, ["rtx3090", "3090", "geforcertx3090"]),
    ("V100", 16, ["v100", "v10016gb", "v10032gb", "teslav100"]),
    ("A4000", 16, ["a4000", "rtxa4000"]),
    ("T4", 16, ["t4", "teslat4"]),
    ("2080ti", 11, ["2080ti", "rtx2080ti", "geforcertx2080ti"]),
    ("TITANRTX", 24, ["titanrtx"]),
    ("TITANXP", 12, ["titanxp", "titanx"]),
    ("1080ti", 11, ["1080ti", "gtx1080ti"]),
]
_NORM = re.compile(r"[^a-z0-9]")


def norm(name):
    return _NORM.sub("", (name or "").lower())


def lookup(gtype):
    """(rank index, memory GiB, canonical name) for a Slurm gres GPU type; unknown -> (len(RANK), 16, gtype)."""
    n = norm(gtype)
    for i, (canon, mem, aliases) in enumerate(RANK):
        if n == norm(canon) or n in aliases:
            return i, mem, canon
    return len(RANK), 16, gtype


def rank(gtype, override=None):
    """Position for dispatching: the config override list first (in its order), then the generic RANK."""
    g = lookup(gtype)
    if override:
        for i, name in enumerate(override):
            if norm(name) == norm(gtype) or (g[0] < len(RANK) and lookup(name)[2] == g[2]):
                return i
        return len(override) + g[0]
    return g[0]


def mem_gib(gtype, override=None):
    return (override or {}).get(gtype) or lookup(gtype)[1]
