"""Full frontend-backend CLI contract parity + 10 UI Iron Rules + VRAM parity tests."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shopping_grpo.cli import parser as cli_parser
from workbench.schemas import CheckRequest, EstimateRequest, EvaluateRequest, GrpoRequest, SftRequest
from workbench.specs import estimate_vram, validate_and_build_cli


def test_100_percent_cli_subcommands_and_flags_parse_with_real_cli():
    """Every command built by workbench.specs.validate_and_build_cli must parse cleanly in src/shopping_grpo/cli.py."""
    p = cli_parser()

    prep_argv = validate_and_build_cli("prepare-env")
    ns = p.parse_args(prep_argv)
    assert ns.command == "prepare-env"

    chk_argv = validate_and_build_cli("check", CheckRequest(
        model_path="./models/Qwen3-1.7B", tokenizer_backend="slow", trl_source="./trl-main",
        context_tokens=8192, turn_tokens=128, observation_tokens=1024, seed=7,
        audit_sft=True, cuda_generate=True, simulator=True,
    ))
    ns = p.parse_args(chk_argv)
    assert ns.command == "check" and ns.audit_sft and ns.cuda_generate and ns.simulator
    assert ns.tokenizer_backend == "slow" and ns.seed == 7

    sft_argv = validate_and_build_cli("sft", SftRequest(
        model_path="./models/Qwen3-1.7B", output="outputs/sft-test", epochs=2,
        learning_rate=1e-4, batch_size=1, gradient_accumulation_steps=8,
        lr_scheduler_type="cosine", warmup_ratio=0.05, weight_decay=0.01,
        max_grad_norm=0.8, max_steps=100, save_steps=25, seed=42,
        resume_from_checkpoint="outputs/sft-test/checkpoint-25",
        lora_rank=16, lora_alpha=32, validate_each_epoch=True,
        swanlab_mode="local", swanlab_project="demo-proj", run_name="sft-exp",
    ))
    ns = p.parse_args(sft_argv)
    assert ns.command == "sft" and ns.lora_rank == 16 and ns.lora_alpha == 32
    assert ns.validate and ns.max_steps == 100 and ns.lr_scheduler_type == "cosine"
    assert ns.swanlab_mode == "local" and ns.run_name == "sft-exp"

    grpo_argv = validate_and_build_cli("grpo", GrpoRequest(
        model_path="./models/Qwen3-1.7B", sft_adapter="outputs/sft-17b/final",
        output="outputs/grpo-test", max_turns=32, temperature=0.85,
        batch_size=1, gradient_accumulation_steps=8, num_generations=8,
        learning_rate=1e-5, epochs=1.0, warmup_ratio=0.03, weight_decay=0.0,
        max_grad_norm=1.0, lr_scheduler_type="linear", max_steps=250,
        save_steps=10, resume_from_checkpoint="outputs/grpo-test/checkpoint-10",
        beta=0.02, epsilon=0.2, swanlab_mode="cloud", swanlab_project="rl-proj", run_name="grpo-exp",
    ))
    ns = p.parse_args(grpo_argv)
    assert ns.command == "grpo" and ns.num_generations == 8 and ns.beta == 0.02 and ns.epsilon == 0.2
    assert ns.max_turns == 32 and ns.max_steps == 250

    eval_argv = validate_and_build_cli("evaluate", EvaluateRequest(
        model_path="./models/Qwen3-1.7B", split="validation", adapter="outputs/grpo-17b/final",
        do_sample=True, temperature=0.7, max_turns=36, limit=20, output="outputs/eval/val.json",
    ))
    ns = p.parse_args(eval_argv)
    assert ns.command == "evaluate" and ns.split == "validation" and ns.do_sample and ns.limit == 20


def test_100_percent_backend_params_wired_in_frontend():
    """Every single backend CLI parameter must exist in STATE.config and have a bound UI control."""
    js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")

    # Map every Pydantic schema field across Check / SFT / GRPO / Evaluate to its frontend config key
    field_map: dict[str, str] = {
        # Global + Context
        "model_id": "model_id",
        "model_path": "model_path",
        "tokenizer_backend": "tokenizer_backend",
        "trl_source": "trl_source",
        "context_tokens": "context_tokens",
        "observation_tokens": "observation_tokens",
        "turn_tokens": "turn_tokens",
        "max_turns": "max_turns",
        "seed": "seed",
        # Check
        "audit_sft": "audit_sft",
        "cuda_generate": "cuda_generate",
        "simulator": "simulator",
        # SFT
        "lora_rank": "lora_rank",
        "lora_alpha": "lora_alpha",
        "validate_each_epoch": "validate_each_epoch",
        "sft_epochs": "sft_epochs",
        "sft_learning_rate": "sft_learning_rate",
        "sft_batch_size": "sft_batch_size",
        "sft_gradient_accumulation_steps": "sft_gradient_accumulation_steps",
        "sft_lr_scheduler_type": "sft_lr_scheduler_type",
        "sft_warmup_ratio": "sft_warmup_ratio",
        "sft_weight_decay": "sft_weight_decay",
        "sft_max_grad_norm": "sft_max_grad_norm",
        "sft_max_steps": "sft_max_steps",
        "sft_save_steps": "sft_save_steps",
        "sft_output": "sft_output",
        "sft_resume_from_checkpoint": "sft_resume_from_checkpoint",
        "sft_swanlab_mode": "sft_swanlab_mode",
        "sft_swanlab_project": "sft_swanlab_project",
        "sft_run_name": "sft_run_name",
        # GRPO
        "sft_adapter": "sft_adapter",
        "num_generations": "num_generations",
        "grpo_learning_rate": "grpo_learning_rate",
        "grpo_epochs": "grpo_epochs",
        "grpo_max_steps": "grpo_max_steps",
        "grpo_temperature": "grpo_temperature",
        "beta": "beta",
        "epsilon": "epsilon",
        "grpo_batch_size": "grpo_batch_size",
        "grpo_gradient_accumulation_steps": "grpo_gradient_accumulation_steps",
        "grpo_lr_scheduler_type": "grpo_lr_scheduler_type",
        "grpo_warmup_ratio": "grpo_warmup_ratio",
        "grpo_weight_decay": "grpo_weight_decay",
        "grpo_max_grad_norm": "grpo_max_grad_norm",
        "grpo_save_steps": "grpo_save_steps",
        "grpo_output": "grpo_output",
        "grpo_resume_from_checkpoint": "grpo_resume_from_checkpoint",
        "grpo_swanlab_mode": "grpo_swanlab_mode",
        "grpo_swanlab_project": "grpo_swanlab_project",
        "grpo_run_name": "grpo_run_name",
        # Evaluate
        "eval_split": "eval_split",
        "eval_adapter": "eval_adapter",
        "eval_do_sample": "eval_do_sample",
        "eval_temperature": "eval_temperature",
        "eval_limit": "eval_limit",
        "eval_output": "eval_output",
    }

    m_cfg = re.search(r"config:\s*\{([^}]+)\}", js, re.S)
    assert m_cfg, "未在 frontend/app.js 中找到 STATE.config"
    cfg_block = m_cfg.group(1)

    missing_cfg = [k for k in field_map.values() if not re.search(rf"\b{k}\s*:", cfg_block)]
    assert missing_cfg == [], f"以下参数未在 STATE.config 中声明: {missing_cfg}"

    custom_selectors = {
        "model_id": "data-model",
        "sft_lr_scheduler_type": "data-sft-sched",
        "grpo_lr_scheduler_type": "data-grpo-sched",
        "num_generations": "data-gen",
        "eval_split": "data-eval-split",
    }
    unwired = []
    for key in field_map.values():
        if key in custom_selectors:
            if custom_selectors[key] not in js:
                unwired.append(key)
        else:
            if not any(tok in js for tok in (f"ctrl-{key}", f"rng-{key}", f"num-{key}")):
                unwired.append(key)
    assert unwired == [], f"以下参数在前端缺少交互控件绑定: {unwired}"

    # Verify EstimateRequest fields are all forwarded in getEstimatePayload()
    m_est = re.search(r"function getEstimatePayload\([^\n]+\)\s*\{(.+?)^\}", js, re.S | re.M)
    assert m_est, "未找到 getEstimatePayload()"
    est_body = m_est.group(1)
    for field in EstimateRequest.model_fields.keys():
        assert re.search(rf"\b{field}\s*:", est_body), f"getEstimatePayload 未透传字段: {field}"


def test_ten_ui_rules_and_chris_skills_static_guards():
    css = (PROJECT_ROOT / "frontend" / "app.css").read_text(encoding="utf-8")
    js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    adapter = (PROJECT_ROOT / "frontend" / "adapter.js").read_text(encoding="utf-8")
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")

    # Rule #1: Zero border-left
    assert "border-left" not in css.lower(), "违反铁律 #1：CSS 中不应出现 border-left"

    # Rule #3: Zero browser native popups or modal/dialog stacking
    for bad in ("alert(", "confirm(", "prompt(", "<dialog"):
        assert bad not in html and bad not in js, f"违反铁律 #3：检测到禁用词 {bad}"
    assert not re.search(r"\bmodal\b", css + "\n" + html + "\n" + js, re.I), "违反铁律 #3：不应存在 modal 类或标识"

    # Strict 4 font sizes: 24px / 16px / 14px / 12px
    css_sizes = set(re.findall(r"font-size\s*:\s*([0-9.]+px)", css))
    assert css_sizes <= {"24px", "16px", "14px", "12px"}, f"违反 4 档字号规范: {css_sizes}"
    assert not re.search(r'style\s*=\s*"[^"]*font-size', html + js, re.I), "禁止 inline font-size"
    svg_sizes = set(re.findall(r'font-size="([^"]+)"', html + js))
    assert svg_sizes <= {"24", "16", "14", "12"}, f"SVG font-size 超出 4 档规范: {svg_sizes}"

    # Rule #7: 100vh shell + tabular-nums
    assert "height: 100vh" in css
    assert "tabular-nums" in css

    # Rule #8: Full-width core rows
    for cls in (".pipe-step", ".row-option", ".row-switch", ".traj-step-btn", ".disclosure-toggle", ".telemetry-card"):
        m = re.search(re.escape(cls) + r"\s*\{[^}]*width\s*:\s*100%", css, re.S)
        assert m, f"违反铁律 #8：{cls} 必须设置 width: 100%"

    # Rule #10: Single .skeleton definition
    skeleton_defs = re.findall(r"^\.[a-zA-Z0-9_-]*skeleton[a-zA-Z0-9_-]*\s*\{", css, re.M)
    assert skeleton_defs == [".skeleton {"], f"违反铁律 #10：存在多种骨架屏定义 {skeleton_defs}"

    # Copy hygiene: zero decorative Emoji, zero 演示模式, zero AutoDL
    combined_ui = css + "\n" + html + "\n" + js + "\n" + adapter
    for forbidden in ("演示模式", "AutoDL"):
        assert forbidden not in combined_ui, f"禁用文案残留: {forbidden}"
    assert not re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", combined_ui), "检测到装饰性 Emoji"


def test_offline_and_no_gpu_states_never_fabricate_hardware_or_curves():
    """Guard against pretending an unconnected or CPU-only host has an RTX 5090 or live curves."""
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")

    # index.html initial markup must never hardcode a consumer GPU model name
    for fake_gpu in ("RTX 5090", "RTX 4090", "RTX 4080", "RTX 4060"):
        assert fake_gpu not in html, f"index.html 初始 DOM 不应硬编码未探测的显卡型号: {fake_gpu}"

    # Must strictly separate real live GPU from hypothetical VRAM budget tier
    assert "function getLiveGpu()" in js
    assert "function getVramBudget()" in js
    assert "function getGpuProfile()" not in js, "不应将真实显卡探测与离线估算档位混为同一函数"
    assert "function resetToOfflineState(" in js, "断开/失联必须统一清空残留宿主机状态"

    # Connect sheet and theory sheet must gate hardware claims on liveGpu (not just isLive)
    assert "未检测到 NVIDIA GPU" in js
    assert "buildIdleSparkSvg" in js, "离线/无 GPU 监控卡片必须使用平底待机线，不得伪造折线"
    assert "sbArch" not in js, "禁止把 Final-200 离散基准柱图伪造成左下角监控折线"


def test_pages_workflow_and_js_python_vram_parity():
    html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    for asset in ("static/app.css", "static/static-data.js", "static/adapter.js", "static/app.js"):
        assert asset in html, f"index.html 缺少相对路径静态资源引用: {asset}"

    wf = PROJECT_ROOT / ".github" / "workflows" / "pages.yml"
    assert wf.exists(), "缺少 GitHub Pages 工作流"
    wf_txt = wf.read_text(encoding="utf-8")
    for item in ("index.html", "app.css", "static-data.js", "adapter.js", "app.js", ".nojekyll"):
        assert item in wf_txt, f"pages.yml 缺少产物 {item}"

    if shutil.which("node"):
        for js_name in ("static-data.js", "adapter.js", "app.js"):
            chk = subprocess.run(["node", "--check", str(PROJECT_ROOT / "frontend" / js_name)], capture_output=True, text=True)
            assert chk.returncode == 0, f"{js_name} 语法错误:\n{chk.stderr}"

        cases = [
            {"model_id": "qwen3-1.7b", "context_tokens": 8192, "lora_rank": 8, "batch_size": 1, "beta": 0.0, "stage": "grpo"},
            {"model_id": "qwen3-1.7b", "context_tokens": 8192, "lora_rank": 16, "batch_size": 1, "beta": 0.04, "stage": "grpo"},
            {"model_id": "qwen3-1.7b", "context_tokens": 4096, "lora_rank": 8, "batch_size": 2, "beta": 0.0, "stage": "sft"},
            {"model_id": "qwen3-0.6b", "context_tokens": 8192, "lora_rank": 8, "batch_size": 1, "beta": 0.0, "stage": "grpo"},
            {"model_id": "qwen3-0.6b", "context_tokens": 8192, "lora_rank": 32, "batch_size": 1, "beta": 0.0, "stage": "sft"},
        ]
        adapter_js = str(PROJECT_ROOT / "frontend" / "adapter.js")
        probe = (
            "global.window = {};\n"
            f"require({json.dumps(adapter_js)});\n"
            f"const cases = {json.dumps(cases)};\n"
            "const out = cases.map(c => global.window.TinyAgenticRLAdapter.estimateVram(c, 32.0));\n"
            "console.log(JSON.stringify(out));\n"
        )
        run = subprocess.run(["node", "-e", probe], capture_output=True, text=True)
        assert run.returncode == 0, f"Node 显存对比失败:\n{run.stderr}"
        js_results = json.loads(run.stdout)
        for cfg, js_est in zip(cases, js_results):
            py_est = estimate_vram(**cfg, gpu_limit_gb=32.0)
            assert js_est["total_gb"] == py_est["total_gb"], f"显存公式不一致: {cfg} JS={js_est['total_gb']} PY={py_est['total_gb']}"
            assert js_est["status"] == py_est["status"]
            assert js_est["lora"]["trainable_params"] == py_est["lora"]["trainable_params"]
