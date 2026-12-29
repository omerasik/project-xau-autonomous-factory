"""Safe typed Symbolic Regression / Genetic Programming AST for autonomous mathematical signal discovery.

All operators are element-wise causal operations over precomputed causal FeatureBank series,
guaranteeing zero lookahead by construction! Generates symmetric long/short signals from
newly evolved mathematical formulas: e.g. `tanh(z(kalman_vel) - z(ou_z)) * (1 - perm_ent)`.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

FEATURE_TERMINALS: tuple[str, ...] = (
    "ret1_z", "ret5_z", "ret20_z", "ou_z", "ou_theta", "jump_ratio",
    "skew", "kurt", "ecdf", "fft_low", "fft_dom", "wav_tr",
    "hurst", "hfd", "er", "perm_ent", "mi", "te_dxy",
    "kalman_vel_z", "kalman_iz", "bocpd_cp", "fpt_up_c",
    "curv", "levy_area", "rqa_rr", "lyap", "wasserstein",
    "ols_dfii10_z", "ols_dxy_z", "gk_vol_z", "cs_spread_z", "clv", "wick_asym",
    "rsi_c", "macd_h_z", "adx_c", "stoch_c", "bb_pctb_c", "vol_z", "htf_trend_z",
    "vpin_toxicity_z", "kyle_lambda_z", "forced_liq_pressure",
    "algo_crowding_sync", "gamma_pin_magnet", "carry_funding_crowding",
)

UNARY_OPS: tuple[str, ...] = ("neg", "abs", "tanh", "sign", "clip2", "sq_signed")
BINARY_OPS: tuple[str, ...] = ("add", "sub", "mul", "safe_div", "min", "max")


@dataclass(slots=True)
class ExprNode:
    kind: str                  # "feat", "const", "unary", "binary"
    value: Any                 # feature name, float, or op name
    left: "ExprNode | None" = None
    right: "ExprNode | None" = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"k": self.kind, "v": self.value}
        if self.left is not None:
            d["l"] = self.left.to_dict()
        if self.right is not None:
            d["r"] = self.right.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExprNode":
        return cls(
            kind=d["k"],
            value=d["v"],
            left=cls.from_dict(d["l"]) if "l" in d else None,
            right=cls.from_dict(d["r"]) if "r" in d else None,
        )

    def to_formula(self) -> str:
        if self.kind == "feat":
            return str(self.value)
        if self.kind == "const":
            return f"{float(self.value):.3f}"
        if self.kind == "unary":
            assert self.left is not None
            return f"{self.value}({self.left.to_formula()})"
        assert self.left is not None and self.right is not None
        sym = {"add": "+", "sub": "-", "mul": "*", "safe_div": "/", "min": "min", "max": "max"}[self.value]
        if sym in ("min", "max"):
            return f"{sym}({self.left.to_formula()}, {self.right.to_formula()})"
        return f"({self.left.to_formula()} {sym} {self.right.to_formula()})"

    def depth(self) -> int:
        if self.kind in ("feat", "const"):
            return 1
        ld = self.left.depth() if self.left else 0
        rd = self.right.depth() if self.right else 0
        return 1 + max(ld, rd)

    def size(self) -> int:
        if self.kind in ("feat", "const"):
            return 1
        return 1 + (self.left.size() if self.left else 0) + (self.right.size() if self.right else 0)

    def clone(self) -> "ExprNode":
        return ExprNode(
            self.kind,
            self.value,
            self.left.clone() if self.left else None,
            self.right.clone() if self.right else None,
        )


def eval_expr(node: ExprNode, feats: dict[str, np.ndarray], n: int) -> np.ndarray:
    """Evaluate symbolic AST causally over precomputed FeatureBank dict."""
    if node.kind == "feat":
        arr = feats.get(node.value)
        if arr is None:
            return np.zeros(n, dtype=np.float64)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if node.kind == "const":
        return np.full(n, float(node.value), dtype=np.float64)
    if node.kind == "unary":
        assert node.left is not None
        x = eval_expr(node.left, feats, n)
        op = node.value
        if op == "neg":
            return -x
        if op == "abs":
            return np.abs(x)
        if op == "tanh":
            return np.tanh(x)
        if op == "sign":
            return np.sign(x)
        if op == "clip2":
            return np.clip(x, -2.0, 2.0)
        if op == "sq_signed":
            return np.sign(x) * np.minimum(x * x, 16.0)
        return x
    assert node.left is not None and node.right is not None
    a = eval_expr(node.left, feats, n)
    b = eval_expr(node.right, feats, n)
    op = node.value
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return np.clip(a * b, -100.0, 100.0)
    if op == "safe_div":
        return np.clip(a / (np.where(np.abs(b) > 0.15, b, np.sign(b + 1e-9) * 0.15)), -10.0, 10.0)
    if op == "min":
        return np.minimum(a, b)
    if op == "max":
        return np.maximum(a, b)
    return a + b


def random_expr(rng: random.Random, max_depth: int = 3, terminals: tuple[str, ...] = FEATURE_TERMINALS) -> ExprNode:
    if max_depth <= 1 or (max_depth < 3 and rng.random() < 0.35):
        if rng.random() < 0.85:
            return ExprNode("feat", rng.choice(terminals))
        return ExprNode("const", round(rng.uniform(-1.5, 1.5), 2))
    if rng.random() < 0.30:
        return ExprNode("unary", rng.choice(UNARY_OPS), left=random_expr(rng, max_depth - 1, terminals))
    return ExprNode(
        "binary",
        rng.choice(BINARY_OPS),
        left=random_expr(rng, max_depth - 1, terminals),
        right=random_expr(rng, max_depth - 1, terminals),
    )


def _collect_nodes(root: ExprNode, parent: ExprNode | None = None, side: str = "") -> list[tuple[ExprNode, ExprNode | None, str]]:
    out = [(root, parent, side)]
    if root.left is not None:
        out.extend(_collect_nodes(root.left, root, "l"))
    if root.right is not None:
        out.extend(_collect_nodes(root.right, root, "r"))
    return out


def mutate_expr(root: ExprNode, rng: random.Random, max_depth: int = 4) -> ExprNode:
    tree = root.clone()
    nodes = _collect_nodes(tree)
    target, parent, side = rng.choice(nodes)
    new_sub = random_expr(rng, max_depth=max(1, min(2, max_depth - 1)))
    if parent is None:
        return new_sub
    if side == "l":
        parent.left = new_sub
    else:
        parent.right = new_sub
    return tree if tree.depth() <= max_depth else root.clone()


def crossover_expr(a: ExprNode, b: ExprNode, rng: random.Random, max_depth: int = 4) -> ExprNode:
    ta = a.clone()
    tb = b.clone()
    na = _collect_nodes(ta)
    nb = _collect_nodes(tb)
    _, parent_a, side_a = rng.choice(na)
    sub_b, _, _ = rng.choice(nb)
    if parent_a is None:
        return sub_b.clone()
    if side_a == "l":
        parent_a.left = sub_b.clone()
    else:
        parent_a.right = sub_b.clone()
    return ta if ta.depth() <= max_depth else a.clone()
