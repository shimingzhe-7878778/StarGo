#!/usr/bin/env python3
# Copyright (c) 2026 STARGO Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Guided training master script for the STARGO module pipelines (paper §4.3).

Lists the trainable pipelines, lets the user pick one, fill in the checkpoint
path, and launch — or run a hermetic CPU smoke check (one batch of forward +
backward on the tiny config, asserting finite loss and gradient-level
isolation; touches no data files and no checkpoints).

Usage:
    python train_modules.py --list                     # enumerate all pipelines
    python train_modules.py                            # guided interactive mode
    python train_modules.py --module f_theta --smoke   # hermetic smoke check
    python train_modules.py --module g_phi \\
        --modules-from ../checkpoints/gpu_run/best.pt \\
        --data-dir ../data --epochs 1                  # restricted training launch

Pipeline status (paper §4.3):
    TRAINABLE  — a real EI implementation exists in `stargo.trainer`
                 (joint = Pipeline 1; f_theta/g_phi/style_proxy/d_psi =
                 Pipelines 2/3/3a/4 on the frozen trunk).
    EMPTY      — interface retained per the scope decision: the paper specs
                 the module, but the npz prototype path lacks its training
                 data / live-MCTS dependency. The Rust side keeps these as
                 pass-through stubs in `engine/src/modules/pipeline.rs` so the
                 §3.1 data flow never blocks; the full implementations remain
                 in `engine/src/modules/` for when their pipelines land.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from stargo.config import TrainConfig
from stargo.i18n import T, set_lang
from stargo.losses import hybrid_value_loss, policy_kl_loss, total_loss
from stargo.models import (
    STARGO,
    DecisionNet,
    LookaheadValue,
    ModelConfig,
    OpponentProxy,
    SearchPolicy,
    StyleEncoder,
    search_aggregates,
)
from stargo.trainer import train, train_decoupled

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Pipeline registry (paper §4.3).
# ---------------------------------------------------------------------------

PIPELINES: dict[str, dict] = {
    "joint": {
        "paper": "Pipeline 1 (§4.3)",
        "desc": "frozen-backbone warmup: backbone+Titans+heads as one model",
        "zh": "冻结主干热身：backbone+Titans+三头作为单一模型训练",
        "status": "TRAINABLE",
        "stage": "joint",
    },
    "f_theta": {
        "paper": "Pipeline 2 (§3.4, §4.3)",
        "desc": "search policy f_θ — KL on the normalised visit distribution",
        "zh": "搜索策略 f_θ——对归一化访问分布做 KL",
        "status": "TRAINABLE",
        "stage": "modules",
    },
    "g_phi": {
        "paper": "Pipeline 3 (§3.4.2, §4.3)",
        "desc": "look-ahead evaluator g_φ — hybrid supervision (outcome+frozen+anchor)",
        "zh": "前瞻评估 g_φ——混合监督（结果+冻结+锚点）",
        "status": "TRAINABLE",
        "stage": "modules",
    },
    "style_proxy": {
        "paper": "Pipeline 3a (§3.4.1, §4.3)",
        "desc": "style encoder + opponent proxy pre-training (KL on C1 + value term)",
        "zh": "风格编码器+对手代理预训练（对 C1 做 KL + 价值项）",
        "status": "TRAINABLE",
        "stage": "modules",
    },
    "d_psi": {
        "paper": "Pipeline 4 (§3.4, §4.3)",
        "desc": "decision network d_ψ — aggregated decision input, KL on C0",
        "zh": "决策网络 d_ψ——聚合决策输入，对 C0 做 KL",
        "status": "TRAINABLE",
        "stage": "modules",
    },
    "lora": {
        "paper": "Pipeline 5 (§3.5, §4.4)",
        "desc": "LoRA×5 style branches",
        "zh": "LoRA×5 风格分支",
        "status": "EMPTY",
        "note": "no self-play evolution data yet — identity F_adapt in the Rust pipeline",
        "note_zh": "尚无自博弈进化数据——Rust 管线中 F_adapt 为恒等",
    },
    "titans": {
        "paper": "Pipeline 6 (§3.2, Algorithm 1)",
        "desc": "Titans memory non-saturated-neuron updates",
        "zh": "Titans 记忆非饱和神经元更新",
        "status": "EMPTY",
        "note": "Titans itself trains inside Pipeline 1 (joint); the neuron-level pipeline is deferred",
        "note_zh": "Titans 本身在 Pipeline 1（joint）内训练；神经元级管线延后",
    },
    "routing": {
        "paper": "Pipeline 7 (§3.6, Algorithm 2)",
        "desc": "federated router (offline base + online adaptation)",
        "zh": "联邦路由器（离线基+在线适配）",
        "status": "EMPTY",
        "note": "no branch win-rate data yet — uniform weights in the Rust pipeline",
        "note_zh": "尚无分支胜率数据——Rust 管线中使用均匀权重",
    },
    "meta": {
        "paper": "Pipeline 8 (§3.11, Algorithm 8)",
        "desc": "meta-controller over randomized hardware tasks",
        "zh": "随机化硬件任务上的元控制器",
        "status": "EMPTY",
        "note": "no randomized hardware tasks yet — approve-all in the Rust pipeline",
        "note_zh": "尚无随机化硬件任务——Rust 管线中为全部放行",
    },
    "rule_expert": {
        "paper": "Pipeline 9 (§3.5.2, Algorithm 3)",
        "desc": "rule-expert compliance gate (offline synthetic-data training)",
        "zh": "规则专家合规门（离线合成数据训练）",
        "status": "EMPTY",
        "note": "no synthetic rule data yet — the Rule Engine hard check carries the guarantee",
        "note_zh": "尚无合成规则数据——由规则引擎硬检查承担保证",
    },
    "cognition": {
        "paper": "§3.8–§3.10 (Algorithm 9/10)",
        "desc": "cognitive calibration + sparsity awareness + drift monitoring",
        "zh": "认知校准+稀疏度感知+漂移监测",
        "status": "EMPTY",
        "note": "auxiliary mechanisms — pass-through in the Rust pipeline",
        "note_zh": "辅助机制——Rust 管线中透传",
    },
}

# Which nn.Module objects each decoupled pipeline owns (for the smoke check's
# gradient-isolation assertions).
PIPELINE_MODULES = {
    "f_theta": ("f_theta",),
    "g_phi": ("g_phi",),
    "style_proxy": ("style_encoder", "opponent_proxy"),
    "d_psi": ("d_psi",),
}


def print_table() -> None:
    print(
        T(
            "=== STARGO training pipelines (paper §4.3) ===",
            "=== STARGO 训练管线（论文 §4.3） ===",
        )
    )
    print(
        T(
            f"{'key':<12} {'paper':<26} {'status':<10} description",
            f"{'管线键':<10} {'论文':<24} {'状态':<8} 描述",
        )
    )
    for name, info in PIPELINES.items():
        print(
            f"{name:<12} {info['paper']:<26} {info['status']:<10} "
            f"{T(info['desc'], info['zh'])}"
        )
        if info["status"] == "EMPTY":
            print(
                f"{'':<12} {'':<26} {'':<10} └─ "
                + T(
                    f"retained empty interface: {info['note']}",
                    f"保留空接口：{info['note_zh']}",
                )
            )


# ---------------------------------------------------------------------------
# Hermetic smoke check — no data files, no checkpoints.
# ---------------------------------------------------------------------------


def _synthetic_batch(cfg: ModelConfig, b: int = 2, seed: int = 0):
    """Synthetic batch in the dataset's sample shape (no npz reads)."""
    g = torch.Generator().manual_seed(seed)
    planes = torch.randn(b, cfg.num_planes, cfg.board, cfg.board, generator=g)
    globals_t = torch.randn(b, cfg.global_dim, generator=g)
    c0 = torch.softmax(torch.randn(b, cfg.num_moves, generator=g), dim=-1)
    c1 = torch.softmax(torch.randn(b, cfg.num_moves, generator=g), dim=-1)
    v_tgt = torch.randn(b, generator=g).clamp(-1.0, 1.0)
    a_tgt = torch.randn(b, generator=g).clamp(-1.0, 1.0)
    a_mask = torch.ones(b)
    score_tgt = torch.full((b, cfg.score_dim), 1.0 / cfg.score_dim)
    return planes, globals_t, c0, c1, v_tgt, a_tgt, a_mask, score_tgt


def smoke_check(name: str) -> int:
    """One batch of forward + backward on the tiny config.

    Asserts: the loss is finite; the frozen trunk receives no gradients; the
    non-selected pipelines receive no gradients (gradient-level isolation,
    paper §4.1); the selected pipeline's parameters do receive finite
    gradients. Prints the evidence line and returns 0.
    """
    cfg = ModelConfig.smoke()
    torch.manual_seed(0)
    planes, globals_t, c0, c1, v_tgt, a_tgt, a_mask, score_tgt = _synthetic_batch(cfg)
    b = planes.shape[0]

    if name == "joint":
        model = STARGO(cfg)
        out = model(planes, globals_t)
        loss, parts = total_loss(
            out["policy_logits"], out["value"], out["score_logits"],
            c0, v_tgt, score_tgt,
        )
        assert torch.isfinite(loss), f"joint smoke: loss not finite ({loss.item()})"
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.grad is None]
        assert not missing, f"joint smoke: parameters without gradient: {missing[:5]}"
        print(
            T(
                f"[smoke] joint: loss={loss.item():.4f} finite ✓ "
                f"(pol={parts['policy']:.3f} val={parts['value']:.3f} scr={parts['score']:.3f}) | "
                f"all {len(list(model.parameters()))} param tensors trained ✓",
                f"[冒烟] joint：loss={loss.item():.4f} 有限 ✓ "
                f"(pol={parts['policy']:.3f} val={parts['value']:.3f} scr={parts['score']:.3f}) | "
                f"全部 {len(list(model.parameters()))} 个参数张量均参与训练 ✓",
            )
        )
        return 0

    if name not in PIPELINE_MODULES:
        raise SystemExit(
            T(
                f"--smoke covers the trainable decoupled pipelines "
                f"({', '.join(PIPELINE_MODULES)}); '{name}' is an empty interface",
                f"--smoke 仅覆盖可训练的解耦管线（{', '.join(PIPELINE_MODULES)}）；"
                f"'{name}' 是保留的空接口",
            )
        )

    # Frozen tiny trunk (Pipeline-1 output stand-in) + all five modules.
    trunk = STARGO(cfg).eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    mods = {
        "f_theta": SearchPolicy(cfg),
        "style_encoder": StyleEncoder(cfg),
        "opponent_proxy": OpponentProxy(cfg),
        "g_phi": LookaheadValue(cfg),
        "d_psi": DecisionNet(cfg),
    }
    tree = torch.zeros(b, cfg.tree_state_dim)
    with torch.no_grad():
        f_final = trunk.titans(trunk.backbone(planes))

    # Every pipeline runs forward (the d_ψ aggregates consume f_θ/g_φ outputs);
    # only the selected pipeline's loss enters the backward graph.
    logits_f = mods["f_theta"](f_final, tree)
    v_g = mods["g_phi"](f_final)
    z = mods["style_encoder"](planes)
    pi_p, v_p = mods["opponent_proxy"](f_final, z)
    agg = search_aggregates(torch.softmax(logits_f, dim=-1), v_g)
    logits_d = mods["d_psi"](f_final, tree, agg)

    loss_map = {
        "f_theta": policy_kl_loss(logits_f, c0),
        "g_phi": hybrid_value_loss(
            v_g, v_tgt, anchor_target=a_tgt, anchor_mask=a_mask
        )[0],
        "style_proxy": policy_kl_loss(pi_p, c1)
        + 0.25 * torch.nn.functional.mse_loss(v_p, -v_tgt),
        "d_psi": policy_kl_loss(logits_d, c0),
    }
    loss = loss_map[name]
    assert torch.isfinite(loss), f"{name} smoke: loss not finite ({loss.item()})"
    loss.backward()

    # --- gradient-isolation assertions (paper §4.1) ---
    trunk_grad = [n for n, p in trunk.named_parameters() if p.grad is not None]
    assert not trunk_grad, f"frozen trunk received gradients: {trunk_grad[:5]}"
    own = PIPELINE_MODULES[name]
    other_grad = [
        f"{k}.{n}"
        for k, m in mods.items()
        if k not in own
        for n, p in m.named_parameters()
        if p.grad is not None
    ]
    assert not other_grad, f"cross-module gradient leak: {other_grad[:5]}"
    own_missing = [
        f"{k}.{n}" for k in own for n, p in mods[k].named_parameters() if p.grad is None
    ]
    assert not own_missing, f"selected pipeline has parameters without gradient: {own_missing[:5]}"
    own_nonfinite = [
        f"{k}.{n}"
        for k in own
        for n, p in mods[k].named_parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not own_nonfinite, f"non-finite gradients in selected pipeline: {own_nonfinite[:5]}"

    print(
        T(
            f"[smoke] {name}: loss={loss.item():.4f} finite ✓ | "
            f"trunk grads: none ✓ | other-module grads: none ✓ | "
            f"{name} grads: present & finite ✓ (gradient isolation, §4.1)",
            f"[冒烟] {name}：loss={loss.item():.4f} 有限 ✓ | "
            f"主干梯度：无 ✓ | 其它模块梯度：无 ✓ | "
            f"{name} 梯度：存在且有限 ✓（梯度级隔离，§4.1）",
        )
    )
    return 0


# ---------------------------------------------------------------------------
# Training launch.
# ---------------------------------------------------------------------------


def build_cfg(args, stage: str) -> TrainConfig:
    return TrainConfig(
        data_dir=args.data_dir,
        max_files=args.max_files,
        max_npz=args.max_npz,
        val_fraction=0.1,
        val_max_npz=args.val_max_npz,
        cache_dir=getattr(args, "cache_dir", None),
        prefetch_window=getattr(args, "prefetch_window", 2),
        cache_keep=getattr(args, "cache_keep", False),
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        device=args.device,
        num_workers=args.num_workers,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_interval=1,
        log_interval=args.log_interval,
        stage=stage,
        modules_from=args.modules_from,
        gphi_snapshot=args.gphi_snapshot,
        lambda_frozen=args.lambda_frozen,
        lambda_anchor=args.lambda_anchor,
    )


def launch(args, name: str) -> int:
    info = PIPELINES[name]
    mc = {"smoke": ModelConfig.smoke, "mini": ModelConfig.mini, "full": ModelConfig}[
        args.variant
    ]()
    cfg = build_cfg(args, info["stage"])
    print(
        T(
            f"[wizard] launching pipeline '{name}' ({info['paper']}) — {info['desc']}",
            f"[向导] 正在启动管线 '{name}'（{info['paper']}）—— {info['zh']}",
        )
    )
    if info["stage"] == "joint":
        train(cfg, resume_from=args.resume, model_cfg=mc)
    else:
        if not args.modules_from:
            raise SystemExit(
                T(
                    f"pipeline '{name}' needs --modules-from <joint checkpoint> "
                    "(the frozen trunk source, paper §4.3 Pipeline 1 output)",
                    f"管线 '{name}' 需要 --modules-from <joint 检查点>"
                    "（冻结主干来源，论文 §4.3 Pipeline 1 的产物）",
                )
            )
        # Fail fast on the single coupling point: the frozen trunk checkpoint
        # must exist before any module training starts. Full validation
        # (joint-stage check + model-contract load) happens at trunk load.
        if not Path(args.modules_from).is_file():
            raise SystemExit(
                T(
                    f"pipeline '{name}' needs an existing frozen-trunk checkpoint, but "
                    f"--modules-from points to a missing file: {args.modules_from}",
                    f"管线 '{name}' 需要一个已存在的冻结主干检查点，但 "
                    f"--modules-from 指向的文件不存在：{args.modules_from}",
                )
            )
        train_decoupled(cfg, resume_from=args.resume, model_cfg=mc, only={name})
    return 0


# ---------------------------------------------------------------------------
# Guided interactive mode.
# ---------------------------------------------------------------------------


def _prompt_path(question: str, must_exist: bool) -> str:
    while True:
        raw = input(f"{question}: ").strip()
        if not raw:
            print(T("  (empty — please provide a path)", "  （为空——请提供一个路径）"))
            continue
        p = Path(raw).expanduser()
        if must_exist and not p.is_file():
            print(T(f"  file not found: {p}", f"  找不到文件：{p}"))
            continue
        return str(p)


def guided(args) -> int:
    # Ask for the output language at the very start (unless it was already
    # fixed via --lang / STARGO_LANG) — the user's requested entry point.
    if args.lang is None and sys.stdin.isatty():
        ans = input(
            T("语言 Language [en/zh] (default en): ", "语言 Language [en/zh]（默认 en）：")
        ).strip().lower()
        set_lang(ans if ans in ("en", "zh") else "en")
    print(
        T(
            "=== STARGO guided training (paper §4.3) ===",
            "=== STARGO 引导式训练（论文 §4.3） ===",
        )
    )
    if not sys.stdin.isatty():
        print_table()
        print(
            T(
                "\ninteractive prompts need a TTY — use the flags instead:\n"
                "  --list | --module NAME --smoke | --module NAME --modules-from PATH ...",
                "\n交互提示需要 TTY——请改用参数：\n"
                "  --list | --module 名称 --smoke | --module 名称 --modules-from 路径 ...",
            )
        )
        return 1
    while True:
        print_table()
        choice = input(
            T(
                "\nSelect a pipeline to train (or 'q' to quit): ",
                "\n选择要训练的管线（输入 'q' 退出）：",
            )
        ).strip()
        if choice in ("q", "quit", ""):
            return 0
        info = PIPELINES.get(choice)
        if info is None:
            print(
                T(
                    f"  unknown pipeline '{choice}' — see the table above\n",
                    f"  未知管线 '{choice}' —— 见上表\n",
                )
            )
            continue
        if info["status"] != "TRAINABLE":
            print(
                T(
                    f"  [{choice}] is a retained EMPTY interface ({info['note']}); "
                    "not trainable in this prototype.\n",
                    f"  [{choice}] 是保留的空接口（{info['note_zh']}）；"
                    "本原型中不可训练。\n",
                )
            )
            continue

        # Guided path filling.
        if info["stage"] == "modules":
            args.modules_from = _prompt_path(
                T(
                    "Frozen-trunk checkpoint (--modules-from, joint best.pt)",
                    "冻结主干检查点（--modules-from，joint best.pt）",
                ),
                must_exist=True,
            )
        args.data_dir = _prompt_path(T("Data directory", "数据目录"), must_exist=False) or args.data_dir
        epochs = input(T(f"Epochs [{args.epochs}]: ", f"训练轮数 [{args.epochs}]：")).strip()
        if epochs:
            args.epochs = int(epochs)
        confirm = input(
            T(
                f"\nLaunch '{choice}' with these settings? [y/N] ",
                f"\n用以上设置启动 '{choice}' 吗？[y/N] ",
            )
        ).strip().lower()
        if confirm != "y":
            print(T("  cancelled.\n", "  已取消。\n"))
            continue
        return launch(args, choice)


# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Guided training master script for the STARGO module pipelines (paper §4.3)"
    )
    p.add_argument("--list", action="store_true", help="enumerate all pipelines and exit")
    p.add_argument(
        "--module",
        type=str,
        choices=list(PIPELINES),
        help="pipeline to train or smoke-check (omit for guided interactive mode)",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="hermetic CPU smoke check: one batch of forward+backward on the tiny "
        "config, asserting finite loss and gradient isolation (no data, no checkpoints)",
    )
    p.add_argument("--modules-from", type=str, default=None,
                   help="joint checkpoint providing the frozen trunk (decoupled pipelines)")
    p.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data"))
    p.add_argument("--max-files", type=int, default=0, help="archives to use (0 = all)")
    p.add_argument("--max-npz", type=int, default=None)
    p.add_argument("--val-max-npz", type=int, default=None)
    p.add_argument("--cache-dir", type=str, default=None,
                   help="mmap prefetch cache directory (fast local disk recommended); "
                        "None = pure streaming")
    p.add_argument("--prefetch-window", type=int, default=2,
                   help="archives prefetched ahead per worker")
    p.add_argument("--cache-keep", action="store_true",
                   help="keep prefetched blobs across epochs (default: release after use)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--checkpoint-dir", type=str,
                   default=str(REPO_ROOT / "checkpoints" / "wizard"))
    p.add_argument("--variant", choices=["smoke", "mini", "full"], default="mini")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument(
        "--lang",
        choices=["en", "zh"],
        default=None,
        help="terminal output language: 'en' (default, English-first public repo) or "
        "'zh' (中文); also settable via STARGO_LANG. Guided mode asks at startup when unset",
    )
    p.add_argument("--gphi-snapshot", type=str, default=None)
    p.add_argument("--lambda-frozen", type=float, default=0.5)
    p.add_argument("--lambda-anchor", type=float, default=2.5)
    p.add_argument("--log-interval", type=int, default=20)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.lang:  # explicit flag overrides the STARGO_LANG env default
        set_lang(args.lang)
    if args.list:
        print_table()
        return 0
    if args.module:
        if args.smoke:
            return smoke_check(args.module)
        return launch(args, args.module)
    return guided(args)


if __name__ == "__main__":
    sys.exit(main())