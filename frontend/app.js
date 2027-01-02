/* Tiny Agentic RL Workbench — 统一五步数据驾驶舱主应用
   特性：
   1. 统一连续 5 步工作流：01 数据与掩码 → 02 模型与显存 → 03 监督微调 (SFT) → 04 在线强化 (GRPO) → 05 监控与基准评测
   2. 100% 后端 CLI 能力覆盖（prepare-env / check / sft / grpo / evaluate 及全部超参），常用参数直出、低频与详情由单层 Sheet 卡片收纳
   3. 同源 FastAPI 自动探测实时操控 + 通用 HTTPS/SSH 远程接入 + GitHub Pages 纯静态离线浏览（真实冻结数据）
   4. 严格守卫十大 UI 铁律、4 档字号（24/16/14/12px）、chris-skills 工艺与规范化专业工程术语 */

const ADAPTER = window.TinyAgenticRLAdapter;
const TRANSPORT = new ADAPTER.WorkbenchTransport();
const LOG_LR_MIN = Math.log10(1e-6);
const LOG_LR_MAX = Math.log10(1e-3);
const THEME_KEY = 'tiny_agentic_rl_theme_v1';

const ICON = {
  sun: `<svg class="inline-svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32l1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>`,
  moon: `<svg class="inline-svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>`,
  sliders: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>`,
  terminal: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>`,
  shield: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z"/><path d="m9 12 2 2 4-4"/></svg>`,
  check: `<svg class="inline-svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6 9 17l-5-5"/></svg>`,
  arrowLeft: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M19 12H5m6 6-6-6 6-6"/></svg>`,
  arrowRight: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14m-6-6 6 6-6 6"/></svg>`,
  eye: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>`,
  copy: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>`,
  close: `<svg class="inline-svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M18 6 6 18M6 6l12 12"/></svg>`,
  link: `<svg class="inline-svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>`,
  unlock: `<svg class="inline-svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 9.9-1"/></svg>`,
  play: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polygon points="6 4 20 12 6 20 6 4"/></svg>`,
  pause: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>`,
  stop: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>`,
  skipBack: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polygon points="19 20 9 12 19 4 19 20"/><line x1="5" y1="19" x2="5" y2="5"/></svg>`,
  skipFwd: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 4 15 12 5 20 5 4"/><line x1="19" y1="5" x2="19" y2="19"/></svg>`,
  reset: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>`,
  columns: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="9" y1="4" x2="9" y2="20"/><line x1="15" y1="4" x2="15" y2="20"/></svg>`,
  upload: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>`,
  table: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><line x1="3" y1="9" x2="21" y2="9"/><line x1="3" y1="15" x2="21" y2="15"/><line x1="9" y1="3" x2="9" y2="21"/></svg>`,
  fileText: `<svg class="inline-svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="13" y2="17"/></svg>`,
};

// 规范化工程术语 + 按需解释（第一行通俗含义，第二行协议/CLI/统计原名）
const HELP_TERMS = {
  sft_mask:       { title: '动作掩码 (SFT)', tech: 'Action-only Loss · label = -100', desc: '仅对模型发出的工具调用动作计算监督损失，商店环境返回文本置 -100 屏蔽，避免背诵环境文本。' },
  grpo_mask:      { title: '环境掩码 (GRPO)', tech: 'Online Multi-Turn GRPO · env_mask = 1 / 0', desc: '在线采样保留完整多轮前缀，仅对模型生成的动作 token（env_mask=1）施加策略梯度更新。' },
  ctx_cap:        { title: '上下文预算', tech: '--context-tokens (默认 8,192)', desc: '单条多轮交互序列的最大 token 上限；超长教师轨迹自动切分为非重叠监督的滑动窗口。' },
  obs_proj:       { title: '观察投影上限', tech: '--observation-tokens (默认 1,024)', desc: 'ShopSimulator v2 投影器对单页商品列表与详情的压缩预算，避免页面冗长挤爆上下文。' },
  grad_ckpt:      { title: '梯度检查点', tech: 'gradient_checkpointing=True (后端固定)', desc: '反向传播时重算中间激活值而非驻留显存，显著降低 8K 长上下文单卡训练峰值显存。' },
  lora_r:         { title: 'LoRA 秩 (r) 与固定模块', tech: '--lora-rank / --lora-alpha · q/k/v/o 固定', desc: '冻结预训练权重，在全部 28 层注意力 q/k/v/o 投影上注入低秩旁路；r 与 α 支持自由调参。' },
  sft_gate:       { title: '前置 SFT Adapter 约束', tech: '--sft-adapter (必需)', desc: '未微调底座几乎无法稳定输出严格工具调用协议，GRPO 必须基于阶段一 SFT Adapter 热启动。' },
  grpo_g:         { title: '组采样数 (G)', tech: '--num-generations (默认 8)', desc: '对同一购物任务采样 G 条完整多轮轨迹，以组内相对奖励计算标准化优势（Group Advantage）。' },
  reward_v3:      { title: 'Reward v3 确定性规则', tech: 'ShopSimulator Reward v3 (无裁判模型)', desc: '依据预算、品类、核心功能与目标规格硬门禁给出确定性终局奖励：完全买对 +1.00，错买 -0.85。' },
  zero_var:       { title: '零方差组比例', tech: 'Zero-Variance Group Ratio (8.8%)', desc: '同一任务 G 次采样获得完全相同终局奖励时，组内优势退化为 0，该步不产生有效策略梯度。' },
  entropy:        { title: '策略熵', tech: 'Policy Entropy (0.082 → 0.099)', desc: '衡量策略分布的探索多样性；稳定微升表明未发生策略塌缩，探索状态健康。' },
  strict_rate:    { title: '严格成功率', tech: 'Strict Success (gold_purchase & reward_valid)', desc: '在 Final-200 独立测试集中，满足全部硬门禁与规格要求完成目标购买的比例。' },
  reward_delta:   { title: '平均奖励增益', tech: 'Mean Reward Δ · 1.7B GRPO vs SFT', desc: '同题配对下，在线强化相较纯 SFT 的平均终局奖励增量（Bootstrap 95% CI [+0.057, +0.229]）。' },
  union_solvable: { title: '联合可解率', tech: 'Union Solvable · 117 / 200', desc: '四组对照模型中至少有一组完全做对的题目数；1.7B GRPO 独自覆盖其中的 82.9%（97/117）。' },
  mcnemar:        { title: 'McNemar 配对检验', tech: 'Exact McNemar Test · p = 0.0033', desc: '针对同一批 200 道题统计两模型“仅 B 胜 vs 仅 A 胜”的精确显著性检验。' },
  bootstrap_ci:   { title: 'Bootstrap 95% 置信区间', tech: 'Paired Bootstrap (20,000 resamples)', desc: '置信区间完全位于零线右侧，说明平均奖励增益在 95% 置信水平下统计显著。' },
  rescue_rate:    { title: '规格修复率', tech: 'Specification Rescue Rate (partial → gold)', desc: 'SFT 阶段买成规格偏离商品的失败样本中，经 GRPO 训练后被修复为完全命中的比例。' },
  wilson_ci:      { title: 'Wilson 95% 置信区间', tech: 'Wilson Score Interval (n = 200)', desc: '二项分布成功率的 95% 置信区间，圆点为实测成功率，竖线为置信上下界。' },
  task2449:       { title: 'Task #2449 多轮回放', tech: 'Final-200 Clean · 小份装炼乳 (贪婪解码)', desc: '同一道真实独立测试题在 Base / SFT / GRPO 三阶段下的完整多轮交互对比案例。' },
};

const ALL_MODULES = [
  { id: 'q_proj', short: 'q', fixed: true },
  { id: 'k_proj', short: 'k', fixed: true },
  { id: 'v_proj', short: 'v', fixed: true },
  { id: 'o_proj', short: 'o', fixed: true },
  { id: 'gate_proj', short: 'gate', fixed: false },
  { id: 'up_proj', short: 'up', fixed: false },
  { id: 'down_proj', short: 'down', fixed: false },
];

const VRAM_TIERS = [
  { id: '32g', short: '32 GB 预算档', optionLabel: '32 GB 显存预算（参考：RTX 5090 / 32G 单卡）', limit_gb: 32 },
  { id: '24g', short: '24 GB 预算档', optionLabel: '24 GB 显存预算（参考：RTX 4090 / A10）', limit_gb: 24 },
  { id: '16g', short: '16 GB 预算档', optionLabel: '16 GB 显存预算（参考：RTX 4080 / T4）', limit_gb: 16 },
  { id: '8g',  short: '8 GB 预算档',  optionLabel: '8 GB 显存预算（参考：RTX 4060）', limit_gb: 8 },
];

const STEPS = [
  { id: '01', idx: 1, name: '数据与掩码' },
  { id: '02', idx: 2, name: '模型与显存' },
  { id: '03', idx: 3, name: '监督微调 (SFT)' },
  { id: '04', idx: 4, name: '在线强化 (GRPO)' },
  { id: '05', idx: 5, name: '监控与基准评测' },
];

const SAMPLE_TITLES = {
  1535: 'Task #1535 · 运动连衣裙',
  16063: 'Task #16063 · 白色腋下包',
  5911: 'Task #5911 · 燃脂塑形腰带',
};

const CONFIG_LABEL = {
  '0.6B SFT': '0.6B SFT',
  '0.6B GRPO': '0.6B GRPO',
  '1.7B SFT': '1.7B SFT',
  '1.7B GRPO': '1.7B GRPO',
};

const REASON_LABEL = {
  gold_purchase: '目标购买 (gold)',
  valid_alternative_purchase: '合法替代',
  partial_alternative_purchase: '规格偏离 (partial)',
  wrong_purchase: '错误购买 (wrong)',
  reward_unverifiable: '奖励未核验',
  repeat_loop: '重复动作循环',
  unterminated_tool_call: '工具调用未闭合',
  invalid_tool_call: '工具格式违规',
  rollout_context_limit: '上下文超限截断',
  max_steps: '达到最大轮数',
};

const REWARD_V3 = [
  { label: '目标购买', val: 1.0, text: '+1.00', tone: 'accent' },
  { label: '合法替代', val: 0.55, text: '+0.55', tone: 'accent-soft' },
  { label: '规格偏离', val: 0.05, text: '-0.30~+0.25', tone: 'neutral' },
  { label: '未核验', val: 0.0, text: '0.00', tone: 'neutral' },
  { label: '提前弃权', val: -0.25, text: '-0.15/-0.35', tone: 'warn' },
  { label: '超时/窗满', val: -0.5, text: '-0.50', tone: 'warn' },
  { label: '格式违规', val: -0.65, text: '-0.65', tone: 'err' },
  { label: '错误购买', val: -0.85, text: '-0.85', tone: 'err' },
];

const ARCHIVED_PRESETS = [
  {
    id: 'grpo_17b', name: 'Qwen3-1.7B 主实验方案', meta: 'SFT 2ep → GRPO 250步 · Final-200 48.5%',
    patch: {
      model_id: 'qwen3-1.7b', model_path: './models/Qwen3-1.7B',
      context_tokens: 8192, observation_tokens: 1024, turn_tokens: 128, max_turns: 36,
      lora_rank: 8, lora_alpha: 16, sft_epochs: 2, sft_learning_rate: 1e-4, sft_batch_size: 1, sft_gradient_accumulation_steps: 8, sft_lr_scheduler_type: 'linear', sft_output: 'outputs/sft-17b',
      grpo_max_steps: 250, grpo_epochs: 1, grpo_learning_rate: 1e-5, grpo_batch_size: 1, grpo_gradient_accumulation_steps: 8, num_generations: 8, grpo_temperature: 0.9, beta: 0.0, epsilon: 0.2,
      sft_adapter: 'outputs/sft-17b/final', grpo_output: 'outputs/grpo-17b', eval_adapter: 'outputs/grpo-17b/final', eval_output: 'outputs/eval/grpo-17b-final.json',
    },
  },
  {
    id: 'grpo_06b', name: 'Qwen3-0.6B 轻量对照方案', meta: 'SFT 2ep → GRPO 250步 · Final-200 39.0%',
    patch: {
      model_id: 'qwen3-0.6b', model_path: './models/Qwen3-0.6B',
      context_tokens: 8192, observation_tokens: 1024, turn_tokens: 128, max_turns: 36,
      lora_rank: 8, lora_alpha: 16, sft_epochs: 2, sft_learning_rate: 1e-4, sft_batch_size: 1, sft_gradient_accumulation_steps: 8, sft_lr_scheduler_type: 'linear', sft_output: 'outputs/sft-06b',
      grpo_max_steps: 250, grpo_epochs: 1, grpo_learning_rate: 1e-5, grpo_batch_size: 1, grpo_gradient_accumulation_steps: 8, num_generations: 8, grpo_temperature: 0.9, beta: 0.0, epsilon: 0.2,
      sft_adapter: 'outputs/sft-06b/final', grpo_output: 'outputs/grpo-06b', eval_adapter: 'outputs/grpo-06b/final', eval_output: 'outputs/eval/grpo-06b-final.json',
    },
  },
  {
    id: 'smoke', name: '快速链路冒烟方案 (1 步)', meta: '0.6B · SFT 1步 + GRPO 1步 + 5题校验',
    patch: {
      model_id: 'qwen3-0.6b', model_path: './models/Qwen3-0.6B',
      context_tokens: 8192, observation_tokens: 1024, turn_tokens: 128, max_turns: 36,
      lora_rank: 8, lora_alpha: 16, sft_epochs: 1, sft_max_steps: 1, sft_learning_rate: 1e-4, sft_batch_size: 1, sft_gradient_accumulation_steps: 8, sft_output: 'outputs/sft-smoke',
      grpo_max_steps: 1, grpo_epochs: 1, grpo_learning_rate: 1e-5, grpo_batch_size: 1, grpo_gradient_accumulation_steps: 8, num_generations: 4, grpo_temperature: 0.9, beta: 0.0, epsilon: 0.2,
      sft_adapter: 'outputs/sft-smoke/final', grpo_output: 'outputs/grpo-smoke', eval_split: 'validation', eval_limit: 5, eval_adapter: 'outputs/grpo-smoke/final', eval_output: 'outputs/eval/smoke-val.json',
    },
  },
];

const STATE = {
  stage: '01',
  completed: {},
  sheet: null,            // null | 'connect' | 'cli' | 'history' | 'theory' | 'env_check' | 'runtime_paths' | 'sft_advanced' | 'grpo_advanced' | 'run_eval' | 'import_eval' | 'mcnemar_table' | 'obs_viewer'
  sheetTrigger: null,
  sheetPayload: null,
  activeHelp: null,
  alphaLocked: true,
  vramTierId: '32g',
  cliShell: 'ps1',
  cliFocus: 'all',

  data: window.__TINY_AGENTIC_RL_STATIC__ || null,

  // 100% 后端 CLI 参数全集（受 tests/test_workbench_contract.py 动态契约守卫）
  config: {
    model_id: 'qwen3-1.7b',
    model_path: './models/Qwen3-1.7B',
    tokenizer_backend: 'fast',
    trl_source: '',
    context_tokens: 8192,
    observation_tokens: 1024,
    turn_tokens: 128,
    max_turns: 36,
    seed: 42,
    // check
    audit_sft: true,
    cuda_generate: false,
    simulator: true,
    // sft
    lora_rank: 8,
    lora_alpha: 16,
    sft_epochs: 2,
    sft_learning_rate: 1e-4,
    sft_batch_size: 1,
    sft_gradient_accumulation_steps: 8,
    sft_lr_scheduler_type: 'linear',
    sft_warmup_ratio: 0.03,
    sft_weight_decay: 0.0,
    sft_max_grad_norm: 1.0,
    sft_max_steps: '',
    sft_save_steps: 50,
    sft_output: 'outputs/sft-17b',
    sft_resume_from_checkpoint: '',
    sft_swanlab_mode: 'disabled',
    sft_swanlab_project: 'tiny-agentic-rl',
    sft_run_name: '',
    validate_each_epoch: true,
    // grpo
    sft_adapter: 'outputs/sft-17b/final',
    num_generations: 8,
    grpo_learning_rate: 1e-5,
    grpo_epochs: 1,
    grpo_max_steps: 250,
    grpo_temperature: 0.9,
    beta: 0.0,
    epsilon: 0.2,
    grpo_batch_size: 1,
    grpo_gradient_accumulation_steps: 8,
    grpo_lr_scheduler_type: 'linear',
    grpo_warmup_ratio: 0.03,
    grpo_weight_decay: 0.0,
    grpo_max_grad_norm: 1.0,
    grpo_save_steps: 10,
    grpo_output: 'outputs/grpo-17b',
    grpo_resume_from_checkpoint: '',
    grpo_swanlab_mode: 'disabled',
    grpo_swanlab_project: 'tiny-agentic-rl',
    grpo_run_name: '',
    // evaluate
    eval_split: 'final',
    eval_adapter: 'outputs/grpo-17b/final',
    eval_do_sample: false,
    eval_temperature: 0.9,
    eval_limit: '',
    eval_output: 'outputs/eval/grpo-17b-final.json',
  },

  ui: {
    s1MaskMode: 'sft',
    s1SampleIdx: 0,
    s1OpenAllTurns: false,
    s3View: 'diagram',          // 'diagram' | 'matrix' | 'trend'
    s4RightTab: 'reward',       // 'reward' | 'trend'
    s4Metric: 'reward',         // 'reward' | 'entropy' | 'length'
    s5Tab: 'benchmark',         // 'monitor' | 'compare' | 'benchmark' | 'trajectory'
    s5BenchSource: 'archived',  // 'archived' | 'custom'
    s5SelectedCfg: 3,
    s5OpenCfgDetail: false,
    s5TrajStage: 'grpo',
    s5TrajStep: 0,
    s5TrajCompare: false,
    s5Playing: false,
    s5LogAutoScroll: true,
    compareIds: ['archive-17b-grpo', 'archive-17b-sft', 'archive-06b-grpo'],
    compareFocusId: 'archive-17b-grpo',
    compareCurveFocusId: null,
    compareMetric: 'reward',    // 'reward' | 'loss' | 'entropy' | 'completion_length'
    compareDiffOnly: true,
    expConfirmDelete: false,
    connShowTok: false,
    connCmdsOpen: false,
    historyTab: 'archived',     // 'archived' | 'live'
    importError: '',
  },

  conn: {
    mode: 'offline',
    draftUrl: '',
    draftToken: '',
    testing: false,
    pollFailures: 0,
    feedback: null,
    system: null,
    localModels: [],
    localAdapters: [],
    runs: [],
    jobs: [],
    evaluations: [],
  },

  live: {
    job: { running: false, job_id: null, command: null, stage: 'idle', stage_label: '空闲', step_count: 0, last_error: null },
    logs: [],
    metrics: [],
    gpuHistory: [],
    experiments: (window.__TINY_AGENTIC_RL_STATIC__ && window.__TINY_AGENTIC_RL_STATIC__.archived_experiments) || [],
    customEval: null,           // 来自实机评测完成或本地导入 JSON
  },
};

let toastTimer = null;
let playTimer = null;
let pollTimer = null;

// ---------------- 基础工具 ----------------
function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
function esc(s) { return String(s ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch])); }
function fmtLr(lr) { const n = Number(lr); return Number.isFinite(n) && n > 0 ? n.toExponential(1) : '1.0e-5'; }
function fmtPct(r) { return `${(Number(r || 0) * 100).toFixed(1)}%`; }
function fmtP(p) { return p < 0.001 ? p.toExponential(1) : p.toFixed(4); }
function cnReason(code) { return REASON_LABEL[code] || code; }
function lrToSlider(lr) { return Math.round(((Math.log10(clamp(Number(lr) || 1e-5, 1e-6, 1e-3)) - LOG_LR_MIN) / (LOG_LR_MAX - LOG_LR_MIN)) * 1000); }
function sliderToLr(v) { return Number(Math.pow(10, LOG_LR_MIN + (clamp(+v, 0, 1000) / 1000) * (LOG_LR_MAX - LOG_LR_MIN)).toPrecision(2)); }
function optInt(v) { const s = String(v ?? '').trim(); if (!s) return null; const n = parseInt(s, 10); return Number.isFinite(n) && n >= 1 ? n : null; }
function safeZone(minV, maxV, lo, hi) {
  const span = Math.max(1e-9, maxV - minV);
  const left = clamp(((lo - minV) / span) * 100, 0, 100);
  const width = clamp(((hi - lo) / span) * 100, 2, 100 - left);
  return `left:${left.toFixed(1)}%;width:${width.toFixed(1)}%;`;
}
function smoothPath(pts) {
  if (!pts.length) return '';
  if (pts.length === 1) return `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  let d = `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)], p1 = pts[i], p2 = pts[i + 1], p3 = pts[Math.min(pts.length - 1, i + 2)];
    d += ` C ${(p1[0] + (p2[0] - p0[0]) / 6).toFixed(1)} ${(p1[1] + (p2[1] - p0[1]) / 6).toFixed(1)}, ${(p2[0] - (p3[0] - p1[0]) / 6).toFixed(1)} ${(p2[1] - (p3[1] - p1[1]) / 6).toFixed(1)}, ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
  }
  return d;
}

function bindLineHover(box, pts, coords, fmtHtml) {
  const svg = box?.querySelector('svg');
  const tip = box?.querySelector('.chart-tooltip');
  const line = svg?.querySelector('.hover-cross');
  const dot = svg?.querySelector('.hover-dot');
  if (!svg || !tip || !line || !dot || !pts.length) return;
  svg.addEventListener('mousemove', e => {
    const r = svg.getBoundingClientRect();
    const vb = svg.viewBox.baseVal;
    const mx = ((e.clientX - r.left) / Math.max(1, r.width)) * vb.width;
    let best = 0, bestD = Infinity;
    for (let i = 0; i < coords.length; i++) {
      const d = Math.abs(coords[i][0] - mx);
      if (d < bestD) { bestD = d; best = i; }
    }
    const [cx, cy] = coords[best];
    line.setAttribute('x1', cx.toFixed(1)); line.setAttribute('x2', cx.toFixed(1)); line.style.opacity = '1';
    dot.setAttribute('cx', cx.toFixed(1)); dot.setAttribute('cy', cy.toFixed(1)); dot.style.opacity = '1';
    tip.innerHTML = fmtHtml(pts[best], best);
    tip.classList.add('show');
    const px = (cx / vb.width) * r.width;
    const py = (cy / vb.height) * r.height;
    const tw = tip.offsetWidth || 130;
    tip.style.left = `${clamp(px - tw / 2, 8, Math.max(8, r.width - tw - 8))}px`;
    tip.style.top = `${Math.max(4, py - 46)}px`;
  });
  svg.addEventListener('mouseleave', () => { line.style.opacity = '0'; dot.style.opacity = '0'; tip.classList.remove('show'); });
}

function showToast(msg) {
  const el = document.getElementById('toastBox');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), 2600);
}
function copyText(text, label = '已复制到剪贴板') {
  if (!navigator.clipboard?.writeText) { showToast('当前浏览器环境不支持自动复制'); return; }
  navigator.clipboard.writeText(text).then(() => showToast(label)).catch(() => showToast('复制失败'));
}
function helpBtn(key) {
  return `<button class="help-btn" data-help="${key}" type="button" aria-label="查看术语说明" title="点击查看解释">?</button>`;
}
function closeHelp() {
  STATE.activeHelp = null;
  document.getElementById('infoPopover').classList.add('hidden');
}
function openHelp(key, anchorEl) {
  const item = HELP_TERMS[key];
  if (!item) return;
  if (STATE.activeHelp === key) { closeHelp(); return; }
  STATE.activeHelp = key;
  const pop = document.getElementById('infoPopover');
  pop.innerHTML = `
    <div class="field-head">
      <span class="txt-body" style="font-weight:600;">${esc(item.title)}</span>
      <button class="icon-btn" id="closePopBtn" type="button" aria-label="关闭说明">${ICON.close}</button>
    </div>
    <div class="txt-meta mono txt-accent">${esc(item.tech)}</div>
    <div class="txt-meta muted">${esc(item.desc)}</div>
  `;
  pop.classList.remove('hidden');
  const r = anchorEl.getBoundingClientRect();
  const pw = pop.offsetWidth || 300;
  const ph = pop.offsetHeight || 110;
  const left = clamp(r.left, 16, window.innerWidth - pw - 16);
  const top = (r.bottom + 8 + ph < window.innerHeight) ? (r.bottom + 8) : Math.max(16, r.top - ph - 8);
  pop.style.left = `${left}px`;
  pop.style.top = `${top}px`;
  pop.querySelector('#closePopBtn')?.addEventListener('click', closeHelp);
}
function stopPlayback() {
  STATE.ui.s5Playing = false;
  clearInterval(playTimer);
  playTimer = null;
}

// ---------------- 显存估算与约束校验 ----------------
function getSpec() { return ADAPTER.MODEL_SPECS[STATE.config.model_id] || ADAPTER.MODEL_SPECS['qwen3-1.7b']; }
function getLiveGpu() {
  const liveGpu = STATE.conn.system?.gpu;
  return (STATE.conn.mode === 'live' && liveGpu?.available) ? liveGpu : null;
}
function getVramBudget() {
  const liveGpu = getLiveGpu();
  if (liveGpu) {
    return { isLiveGpu: true, name: liveGpu.name, short: liveGpu.name, limit_gb: Number(liveGpu.vram_total_gb || 32), live: liveGpu };
  }
  const tier = VRAM_TIERS.find(t => t.id === STATE.vramTierId) || VRAM_TIERS[0];
  return { isLiveGpu: false, name: null, short: tier.short, limit_gb: tier.limit_gb, live: null };
}
function getEstimatePayload(forStage = (STATE.stage === '03' ? 'sft' : 'grpo')) {
  const c = STATE.config;
  const budget = getVramBudget();
  return {
    model_id: c.model_id,
    context_tokens: Number(c.context_tokens) || 8192,
    lora_rank: Number(c.lora_rank) || 8,
    batch_size: forStage === 'sft' ? (Number(c.sft_batch_size) || 1) : (Number(c.grpo_batch_size) || 1),
    beta: Number(c.beta) || 0.0,
    stage: forStage,
    gpu_limit_gb: budget.limit_gb,
  };
}
function estimateVram(forStage = (STATE.stage === '03' ? 'sft' : 'grpo'), noCkptHypothetical = false) {
  const p = getEstimatePayload(forStage);
  return ADAPTER.estimateVram(p, p.gpu_limit_gb, noCkptHypothetical);
}
function estimateVramForModel(modelId) {
  const p = getEstimatePayload('grpo');
  return ADAPTER.estimateVram({ ...p, model_id: modelId }, p.gpu_limit_gb, false);
}

function grpoErrors() {
  const c = STATE.config;
  const errs = [];
  if (!String(c.sft_adapter || '').trim()) errs.push('请填写阶段一 SFT Adapter 路径 (--sft-adapter)');
  const g = parseInt(c.num_generations, 10) || 8;
  const bs = parseInt(c.grpo_batch_size, 10) || 1;
  const ga = parseInt(c.grpo_gradient_accumulation_steps, 10) || 8;
  if (g < 2) errs.push('组采样数 G 必须 ≥ 2');
  const eff = bs * ga;
  if (eff % g !== 0) errs.push(`微批 × 梯度累积 (${eff}) 必须是组采样数 G (${g}) 的整数倍`);
  const temp = Number(c.grpo_temperature);
  if (!(temp > 0 && temp <= 2.0)) errs.push('采样温度必须满足 0 < temperature ≤ 2.0');
  return errs;
}

// ---------------- 后端请求构造（100% 透传全部 CLI 参数） ----------------
function buildCheckPayload() {
  const c = STATE.config;
  return {
    model_id: c.model_id, model_path: c.model_path, tokenizer_backend: c.tokenizer_backend, trl_source: c.trl_source,
    context_tokens: Number(c.context_tokens), turn_tokens: Number(c.turn_tokens), observation_tokens: Number(c.observation_tokens), seed: Number(c.seed),
    audit_sft: !!c.audit_sft, cuda_generate: !!c.cuda_generate, simulator: !!c.simulator,
  };
}
function buildSftPayload() {
  const c = STATE.config;
  return {
    model_id: c.model_id, model_path: c.model_path, tokenizer_backend: c.tokenizer_backend, trl_source: c.trl_source,
    context_tokens: Number(c.context_tokens), turn_tokens: Number(c.turn_tokens), observation_tokens: Number(c.observation_tokens), seed: Number(c.seed),
    output: c.sft_output, batch_size: Number(c.sft_batch_size), gradient_accumulation_steps: Number(c.sft_gradient_accumulation_steps),
    learning_rate: Number(c.sft_learning_rate), epochs: Number(c.sft_epochs), warmup_ratio: Number(c.sft_warmup_ratio),
    weight_decay: Number(c.sft_weight_decay), max_grad_norm: Number(c.sft_max_grad_norm), lr_scheduler_type: c.sft_lr_scheduler_type,
    max_steps: optInt(c.sft_max_steps), save_steps: Number(c.sft_save_steps), resume_from_checkpoint: c.sft_resume_from_checkpoint,
    swanlab_mode: c.sft_swanlab_mode, run_name: c.sft_run_name, swanlab_project: c.sft_swanlab_project,
    lora_rank: Number(c.lora_rank), lora_alpha: Number(c.lora_alpha), validate_each_epoch: !!c.validate_each_epoch,
  };
}
function buildGrpoPayload() {
  const c = STATE.config;
  return {
    model_id: c.model_id, model_path: c.model_path, tokenizer_backend: c.tokenizer_backend, trl_source: c.trl_source,
    context_tokens: Number(c.context_tokens), turn_tokens: Number(c.turn_tokens), observation_tokens: Number(c.observation_tokens), seed: Number(c.seed),
    max_turns: Number(c.max_turns), temperature: Number(c.grpo_temperature), output: c.grpo_output,
    batch_size: Number(c.grpo_batch_size), gradient_accumulation_steps: Number(c.grpo_gradient_accumulation_steps),
    learning_rate: Number(c.grpo_learning_rate), epochs: Number(c.grpo_epochs), warmup_ratio: Number(c.grpo_warmup_ratio),
    weight_decay: Number(c.grpo_weight_decay), max_grad_norm: Number(c.grpo_max_grad_norm), lr_scheduler_type: c.grpo_lr_scheduler_type,
    max_steps: optInt(c.grpo_max_steps), save_steps: Number(c.grpo_save_steps), resume_from_checkpoint: c.grpo_resume_from_checkpoint,
    swanlab_mode: c.grpo_swanlab_mode, run_name: c.grpo_run_name, swanlab_project: c.grpo_swanlab_project,
    sft_adapter: c.sft_adapter, num_generations: Number(c.num_generations), beta: Number(c.beta), epsilon: Number(c.epsilon),
  };
}
function buildEvaluatePayload() {
  const c = STATE.config;
  return {
    model_id: c.model_id, model_path: c.model_path, tokenizer_backend: c.tokenizer_backend, trl_source: c.trl_source,
    context_tokens: Number(c.context_tokens), turn_tokens: Number(c.turn_tokens), observation_tokens: Number(c.observation_tokens), seed: Number(c.seed),
    max_turns: Number(c.max_turns), temperature: Number(c.eval_temperature), do_sample: !!c.eval_do_sample,
    adapter: c.eval_adapter, split: c.eval_split, limit: optInt(c.eval_limit), output: c.eval_output,
  };
}

function buildCli(focus = STATE.cliFocus) {
  const c = STATE.config;
  const cont = STATE.cliShell === 'ps1' ? ' `' : ' \\';
  const tok = c.tokenizer_backend !== 'fast' ? ` --tokenizer-backend ${c.tokenizer_backend}` : '';
  const trl = c.trl_source.trim() ? ` --trl-source "${c.trl_source.trim()}"` : '';

  const prepBlock = `# 初始化 ShopSimulator 商品检索索引\npython -X utf8 run.py prepare-env`;
  const chkFlags = `${c.audit_sft ? ' --audit-sft' : ''}${c.cuda_generate ? ' --cuda-generate' : ''}${c.simulator ? ' --simulator' : ''}`;
  const chkBlock = [
    `# 环境依赖与数据防泄露校验`,
    `python -X utf8 run.py --model "${c.model_path}"${tok}${trl} check${cont}`,
    `  --context-tokens ${c.context_tokens} --turn-tokens ${c.turn_tokens} --observation-tokens ${c.observation_tokens} --seed ${c.seed}${chkFlags}`,
  ].join('\n');

  const sftMax = optInt(c.sft_max_steps) ? ` --max-steps ${optInt(c.sft_max_steps)}` : '';
  const sftRes = c.sft_resume_from_checkpoint.trim() ? ` --resume-from-checkpoint "${c.sft_resume_from_checkpoint.trim()}"` : '';
  const sftProj = c.sft_swanlab_mode !== 'disabled' ? ` --swanlab-project "${c.sft_swanlab_project}"` : '';
  const sftRun = c.sft_run_name.trim() ? ` --run-name "${c.sft_run_name.trim()}"` : '';
  const sftBlock = [
    `# 阶段一：监督微调 (Action-only LoRA SFT)`,
    `python -X utf8 run.py --model "${c.model_path}"${tok}${trl} sft${cont}`,
    `  --output "${c.sft_output}" --epochs ${c.sft_epochs} --learning-rate ${fmtLr(c.sft_learning_rate)}${cont}`,
    `  --batch-size ${c.sft_batch_size} --gradient-accumulation-steps ${c.sft_gradient_accumulation_steps} --lr-scheduler-type ${c.sft_lr_scheduler_type}${cont}`,
    `  --context-tokens ${c.context_tokens} --turn-tokens ${c.turn_tokens} --observation-tokens ${c.observation_tokens}${cont}`,
    `  --lora-rank ${c.lora_rank} --lora-alpha ${c.lora_alpha} --warmup-ratio ${c.sft_warmup_ratio} --weight-decay ${c.sft_weight_decay} --max-grad-norm ${c.sft_max_grad_norm}${cont}`,
    `  --save-steps ${c.sft_save_steps} --seed ${c.seed}${sftMax}${sftRes}${c.validate_each_epoch ? ' --validate' : ''} --swanlab-mode ${c.sft_swanlab_mode}${sftProj}${sftRun}`,
  ].join('\n');

  const grpoMax = optInt(c.grpo_max_steps) ? ` --max-steps ${optInt(c.grpo_max_steps)}` : '';
  const grpoRes = c.grpo_resume_from_checkpoint.trim() ? ` --resume-from-checkpoint "${c.grpo_resume_from_checkpoint.trim()}"` : '';
  const grpoProj = c.grpo_swanlab_mode !== 'disabled' ? ` --swanlab-project "${c.grpo_swanlab_project}"` : '';
  const grpoRun = c.grpo_run_name.trim() ? ` --run-name "${c.grpo_run_name.trim()}"` : '';
  const grpoBlock = [
    `# 阶段二：在线多轮强化学习 (Online Multi-Turn GRPO)`,
    `python -X utf8 run.py --model "${c.model_path}"${tok}${trl} grpo${cont}`,
    `  --sft-adapter "${c.sft_adapter}" --output "${c.grpo_output}"${cont}`,
    `  --context-tokens ${c.context_tokens} --turn-tokens ${c.turn_tokens} --max-turns ${c.max_turns} --observation-tokens ${c.observation_tokens}${cont}`,
    `  --batch-size ${c.grpo_batch_size} --gradient-accumulation-steps ${c.grpo_gradient_accumulation_steps} --num-generations ${c.num_generations}${cont}`,
    `  --learning-rate ${fmtLr(c.grpo_learning_rate)} --epochs ${c.grpo_epochs} --temperature ${c.grpo_temperature} --beta ${c.beta} --epsilon ${c.epsilon}${cont}`,
    `  --lr-scheduler-type ${c.grpo_lr_scheduler_type} --warmup-ratio ${c.grpo_warmup_ratio} --weight-decay ${c.grpo_weight_decay} --max-grad-norm ${c.grpo_max_grad_norm}${cont}`,
    `  --save-steps ${c.grpo_save_steps} --seed ${c.seed}${grpoMax}${grpoRes} --swanlab-mode ${c.grpo_swanlab_mode}${grpoProj}${grpoRun}`,
  ].join('\n');

  const evAd = c.eval_adapter.trim() ? ` --adapter "${c.eval_adapter.trim()}"` : '';
  const evLim = optInt(c.eval_limit) ? ` --limit ${optInt(c.eval_limit)}` : '';
  const evOut = c.eval_output.trim() ? ` --output "${c.eval_output.trim()}"` : '';
  const evalBlock = [
    `# 阶段三：独立基准评测 (ShopSimulator v2.1)`,
    `python -X utf8 run.py --model "${c.model_path}"${tok}${trl} evaluate${cont}`,
    `  --split ${c.eval_split}${evAd}${c.eval_do_sample ? ' --do-sample' : ''} --temperature ${c.eval_temperature}${cont}`,
    `  --context-tokens ${c.context_tokens} --turn-tokens ${c.turn_tokens} --max-turns ${c.max_turns} --observation-tokens ${c.observation_tokens}${cont}`,
    `  --seed ${c.seed}${evLim}${evOut}`,
  ].join('\n');

  if (focus === 'prepare') return prepBlock;
  if (focus === 'check') return [prepBlock, chkBlock].join('\n\n');
  if (focus === 'sft') return sftBlock;
  if (focus === 'grpo') return grpoBlock;
  if (focus === 'evaluate') return evalBlock;
  return [prepBlock, chkBlock, sftBlock, grpoBlock, evalBlock].join('\n\n');
}

// ---------------- 后端通信、SSE 实时流与任务操控 ----------------
function resetToOfflineState(feedback = null) {
  TRANSPORT.disconnect();
  clearInterval(pollTimer);
  pollTimer = null;
  STATE.conn.mode = 'offline';
  STATE.conn.pollFailures = 0;
  STATE.conn.system = null;
  STATE.conn.localModels = [];
  STATE.conn.localAdapters = [];
  STATE.conn.runs = [];
  STATE.conn.jobs = [];
  STATE.conn.evaluations = [];
  STATE.conn.feedback = feedback;
  STATE.live.job = { running: false, job_id: null, command: null, stage: 'idle', stage_label: '空闲', step_count: 0, last_error: null };
  STATE.live.logs = [];
  STATE.live.metrics = [];
  STATE.live.gpuHistory = [];
  STATE.live.experiments = (STATE.data && STATE.data.archived_experiments)
    || (window.__TINY_AGENTIC_RL_STATIC__ && window.__TINY_AGENTIC_RL_STATIC__.archived_experiments)
    || [];
}

async function syncBackendState(silent = true) {
  if (TRANSPORT.mode !== 'live') return;
  try {
    const [sys, runsData, evalsData, expData] = await Promise.all([
      TRANSPORT.request('/api/system'),
      TRANSPORT.request('/api/runs'),
      TRANSPORT.request('/api/evaluations'),
      TRANSPORT.request('/api/experiments'),
    ]);
    STATE.conn.pollFailures = 0;
    STATE.conn.system = sys;
    STATE.conn.localModels = sys.local_models || [];
    STATE.conn.localAdapters = sys.local_adapters || [];
    STATE.conn.runs = runsData.runs || [];
    STATE.conn.jobs = runsData.jobs || [];
    STATE.conn.evaluations = evalsData.evaluations || [];
    STATE.live.job = sys.job || STATE.live.job;
    if (Array.isArray(sys.gpu_history) && sys.gpu_history.length) {
      STATE.live.gpuHistory = sys.gpu_history;
    } else if (!sys.gpu?.available) {
      STATE.live.gpuHistory = [];
    }
    if (Array.isArray(expData?.experiments) && expData.experiments.length) {
      STATE.live.experiments = expData.experiments;
    }
    if (Array.isArray(runsData.live_metrics) && runsData.live_metrics.length > STATE.live.metrics.length) {
      STATE.live.metrics = runsData.live_metrics;
    }
    renderSidebar();
    renderTopbar();
    if (STATE.sheet === 'telemetry_detail' || STATE.sheet === 'connect' || STATE.sheet === 'theory') renderSheet();
    if (STATE.stage === '05' && (STATE.ui.s5Tab === 'monitor' || STATE.ui.s5Tab === 'compare')) renderMain();
  } catch (err) {
    STATE.conn.pollFailures += 1;
    if (STATE.conn.pollFailures >= 2) {
      resetToOfflineState({ type: 'warn', text: `与后端连接已中断（${err.message}），已切回未连接状态。` });
      showToast('与后端连接已中断，已切回未连接状态');
      renderAll();
    } else if (!silent) {
      showToast(`状态刷新失败：${err.message}`);
    }
  }
}

function attachSseStream() {
  TRANSPORT.openStream(ev => {
    if (ev.type === 'status' && ev.job) {
      STATE.live.job = ev.job;
    } else if (ev.type === 'log') {
      STATE.live.logs.push({ level: ev.level || 'info', message: ev.message || '' });
      if (STATE.live.logs.length > 600) STATE.live.logs.shift();
    } else if (ev.type === 'metric' && ev.metric) {
      STATE.live.metrics.push(ev.metric);
      STATE.live.job.step_count = ev.metric.step || STATE.live.metrics.length;
    } else if (ev.type === 'eval_done' && ev.result) {
      const parsed = normalizeEvalObject(ev.result, '实机评测结果', 'live');
      if (parsed) {
        STATE.live.customEval = parsed;
        STATE.ui.s5BenchSource = 'custom';
      }
      showToast('实机基准评测已完成，结果已载入驾驶舱');
      syncBackendState(true);
    } else if (ev.type === 'done') {
      STATE.live.job.running = false;
      STATE.live.job.stage = 'completed';
      STATE.live.job.stage_label = '已完成';
      showToast(`任务 ${ev.command} 已完成`);
      syncBackendState(true);
    } else if (ev.type === 'stopped') {
      STATE.live.job.running = false;
      STATE.live.job.stage = 'stopped';
      STATE.live.job.stage_label = '已手动停止';
      showToast(`任务 ${ev.command} 已停止`);
    } else if (ev.type === 'error') {
      STATE.live.job.running = false;
      STATE.live.job.stage = 'error';
      STATE.live.job.stage_label = '执行失败';
      STATE.live.job.last_error = ev.message || '执行异常';
      STATE.live.logs.push({ level: 'err', message: `[ERROR] ${ev.message || '执行失败'}` });
      showToast(`任务失败：${(ev.message || '').slice(0, 60)}`);
    }
    renderTopbar();
    renderSidebar();
    if (STATE.sheet === 'telemetry_detail') renderSheet();
    if (STATE.stage === '05') renderMain();
    else renderActionBar();
  });
}

async function activateLiveMode(sys) {
  STATE.conn.mode = 'live';
  STATE.conn.system = sys;
  STATE.conn.localModels = sys.local_models || [];
  STATE.conn.localAdapters = sys.local_adapters || [];
  STATE.live.job = sys.job || STATE.live.job;
  if (Array.isArray(sys.gpu_history)) STATE.live.gpuHistory = sys.gpu_history;
  try {
    const [wbData, runsData, evalsData, expData] = await Promise.all([
      TRANSPORT.request('/api/workbench-data'),
      TRANSPORT.request('/api/runs'),
      TRANSPORT.request('/api/evaluations'),
      TRANSPORT.request('/api/experiments'),
    ]);
    if (wbData && wbData.splits) STATE.data = wbData;
    STATE.conn.runs = runsData.runs || [];
    STATE.conn.jobs = runsData.jobs || [];
    STATE.conn.evaluations = evalsData.evaluations || [];
    if (Array.isArray(expData?.experiments) && expData.experiments.length) {
      STATE.live.experiments = expData.experiments;
    }
    if (Array.isArray(runsData.live_metrics)) STATE.live.metrics = runsData.live_metrics;
  } catch {}
  attachSseStream();
  clearInterval(pollTimer);
  pollTimer = setInterval(() => syncBackendState(true), 3000);
}

async function launchBackendJob(kind) {
  if (STATE.conn.mode !== 'live') {
    openSheet('cli', document.activeElement, { cliFocus: kind === 'prepare-env' ? 'prepare' : kind });
    showToast('当前为离线状态，已为你生成对应 CLI 命令');
    return;
  }
  const map = {
    'prepare-env': { path: '/api/jobs/prepare-env', body: {} },
    'check':       { path: '/api/jobs/check', body: buildCheckPayload() },
    'sft':         { path: '/api/jobs/sft', body: buildSftPayload() },
    'grpo':        { path: '/api/jobs/grpo', body: buildGrpoPayload() },
    'evaluate':    { path: '/api/jobs/evaluate', body: buildEvaluatePayload() },
  };
  const spec = map[kind];
  if (!spec) return;
  try {
    STATE.live.logs = [];
    STATE.live.metrics = [];
    const res = await TRANSPORT.request(spec.path, { method: 'POST', body: spec.body, timeoutMs: 12000 });
    STATE.live.job = { running: true, job_id: res.job_id, command: res.command, stage: 'running', stage_label: `运行中 · ${res.command}`, step_count: 0, last_error: null };
    STATE.completed[STATE.stage] = true;
    closeSheet();
    STATE.stage = '05';
    STATE.ui.s5Tab = 'monitor';
    showToast(`已启动后端任务：${res.command}`);
    renderAll();
  } catch (err) {
    showToast(`启动失败：${err.message}`);
  }
}

async function stopBackendJob() {
  if (STATE.conn.mode !== 'live') return;
  try {
    await TRANSPORT.request('/api/jobs/stop', { method: 'POST' });
    showToast('已发送停止信号');
    syncBackendState(true);
  } catch (err) {
    showToast(`停止失败：${err.message}`);
  }
}

async function connectRemote(rawUrl, rawToken) {
  STATE.conn.testing = true;
  STATE.conn.feedback = { type: 'ok', text: '正在探测后端服务…' };
  renderSheet();
  try {
    const sys = await TRANSPORT.connect(rawUrl, rawToken);
    STATE.conn.testing = false;
    await activateLiveMode(sys);
    if (sys.gpu?.available) {
      STATE.conn.feedback = { type: 'ok', text: `已接入实机 GPU：${sys.gpu.name}（${sys.gpu.vram_total_gb} GB）` };
      showToast(`已接入算力后端 · ${sys.gpu.name}`);
    } else {
      STATE.conn.feedback = { type: 'warn', text: `已连接后端服务，但未检测到 NVIDIA GPU（${sys.gpu?.error || 'nvidia-smi 不可用'}）。` };
      showToast('已连后端（未检测到 NVIDIA GPU）');
    }
    renderAll();
  } catch (err) {
    STATE.conn.testing = false;
    resetToOfflineState({ type: 'warn', text: `连接未成功：${err.message}。可使用 CLI 面板直接复制命令在本机运行。` });
    renderAll();
  }
}

function normalizeEvalObject(obj, label, origin) {
  if (!obj || typeof obj !== 'object') return null;
  const sum = (obj.summary && typeof obj.summary === 'object') ? obj.summary : obj;
  const episodes = Array.isArray(obj.episodes) ? obj.episodes : [];
  let tasks = Number(sum.tasks || sum.num_tasks || episodes.length || 0);
  let strictSucc = Number(sum.strict_successes ?? (episodes.length ? episodes.filter(e => e.strict_success).length : NaN));
  let strictRate = Number(sum.strict_rate ?? (tasks > 0 && Number.isFinite(strictSucc) ? strictSucc / tasks : NaN));
  let meanReward = Number(sum.mean_reward ?? (episodes.length ? episodes.reduce((a, b) => a + Number(b.reward || 0), 0) / episodes.length : NaN));
  if (!Number.isFinite(tasks) || tasks <= 0 || !Number.isFinite(strictRate)) return null;
  if (!Number.isFinite(strictSucc)) strictSucc = Math.round(strictRate * tasks);
  if (!Number.isFinite(meanReward)) meanReward = 0;
  let reasons = (sum.reasons && typeof sum.reasons === 'object') ? sum.reasons : {};
  if (!Object.keys(reasons).length && episodes.length) {
    reasons = {};
    for (const ep of episodes) { const k = ep.reason || ep.termination_reason || 'unknown'; reasons[k] = (reasons[k] || 0) + 1; }
  }
  return {
    origin,
    label,
    split: sum.split || 'final',
    adapter: sum.adapter || 'Base (未加载 Adapter)',
    tasks,
    strict_successes: strictSucc,
    strict_rate: strictRate,
    mean_reward: meanReward,
    reasons,
    episodes,
  };
}

// ---------------- 单层 Sheet 管理（全局严格唯一 .btn-primary） ----------------
function openSheet(kind, triggerEl = null, opts = {}) {
  closeHelp();
  if (opts.cliFocus) STATE.cliFocus = opts.cliFocus;
  STATE.sheetPayload = opts.payload || null;
  STATE.sheet = STATE.sheet === kind && !opts.forceOpen ? null : kind;
  STATE.sheetTrigger = STATE.sheet ? (triggerEl || document.activeElement) : null;
  renderTopbar();
  renderSheet();
  renderActionBar();
  if (STATE.sheet) document.getElementById('sheetCloseBtn')?.focus();
}
function closeSheet() {
  if (!STATE.sheet) return;
  const prev = STATE.sheetTrigger;
  STATE.sheet = null;
  STATE.sheetTrigger = null;
  STATE.sheetPayload = null;
  renderTopbar();
  renderSheet();
  renderActionBar();
  if (prev && document.body.contains(prev)) prev.focus();
}

function buildMiniSparkSvg(values, minV, maxV, idPrefix = 'sp') {
  const w = 180, h = 34, pad = 2;
  const arr = values.length >= 2 ? values : (values.length === 1 ? [values[0], values[0]] : [0, 0]);
  const span = Math.max(1e-6, maxV - minV);
  const coords = arr.map((v, i) => [
    pad + (i / Math.max(1, arr.length - 1)) * (w - pad * 2),
    pad + (1 - clamp((v - minV) / span, 0, 1)) * (h - pad * 2),
  ]);
  const lineD = smoothPath(coords);
  const areaD = `${lineD} L ${(w - pad).toFixed(1)} ${(h - pad).toFixed(1)} L ${pad.toFixed(1)} ${(h - pad).toFixed(1)} Z`;
  return `
    <svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" style="width:100%;height:100%;display:block;">
      <defs>
        <linearGradient id="${idPrefix}Grad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.26"/>
          <stop offset="100%" stop-color="var(--accent)" stop-opacity="0.02"/>
        </linearGradient>
      </defs>
      <line x1="0" y1="${(h * 0.5).toFixed(1)}" x2="${w}" y2="${(h * 0.5).toFixed(1)}" stroke="var(--divider)" stroke-width="1"/>
      <path d="${areaD}" fill="url(#${idPrefix}Grad)"/>
      <path d="${lineD}" fill="none" stroke="var(--accent)" stroke-width="1.5" stroke-linecap="round"/>
    </svg>
  `;
}

function buildIdleSparkSvg() {
  return `
    <svg viewBox="0 0 180 34" preserveAspectRatio="none" style="width:100%;height:100%;display:block;">
      <line x1="2" y1="24" x2="178" y2="24" stroke="var(--divider-strong)" stroke-width="1.2" stroke-dasharray="4 4"/>
    </svg>
  `;
}

// ---------------- 侧栏、顶栏与底栏 ----------------
function renderSidebar() {
  const rail = document.getElementById('stepRail');
  const est = estimateVram();
  const gErr = grpoErrors().length > 0;
  rail.innerHTML = STEPS.map(st => {
    const active = STATE.stage === st.id;
    const warn = (st.id === '02' && est.status === 'oom') || (st.id === '04' && gErr);
    const done = !active && !warn && !!STATE.completed[st.id];
    return `
      <button class="pipe-step ${active ? 'active' : ''} ${done ? 'done' : ''} ${warn ? 'warn' : ''}" data-step="${st.id}" type="button" title="${st.name}">
        <span class="step-dot tnum">${done ? ICON.check : st.idx}</span>
        <span class="pipe-step-name">${st.name}</span>
      </button>
    `;
  }).join('');
  rail.querySelectorAll('[data-step]').forEach(b => b.addEventListener('click', () => {
    stopPlayback();
    STATE.stage = b.dataset.step;
    document.getElementById('canvasScroll').scrollTop = 0;
    renderAll();
  }));

  const isLive = STATE.conn.mode === 'live';
  const budget = getVramBudget();
  const denom = Math.max(est.limit_gb, est.total_gb);
  const headText = budget.isLiveGpu
    ? budget.name
    : (isLive ? `无 GPU · ${budget.short}` : `显存预算 · 未连接`);
  document.getElementById('gpuLabelHead').textContent = headText;
  document.getElementById('gpuUsedVal').textContent = est.total_gb.toFixed(1);
  document.getElementById('gpuLimitVal').textContent = `/ ${est.limit_gb} GB`;

  const tag = document.getElementById('gpuStatusTag');
  if (est.status === 'oom') { tag.className = 'status-tag err'; tag.textContent = '超限'; }
  else if (est.status === 'tight') { tag.className = 'status-tag'; tag.textContent = '偏紧'; }
  else { tag.className = 'status-tag hidden'; tag.textContent = ''; }

  const bar = document.getElementById('vramBar');
  bar.classList.toggle('is-tight', est.status === 'tight');
  bar.classList.toggle('is-oom', est.status === 'oom');
  document.getElementById('segModel').style.width = `${(est.model_gb / denom) * 100}%`;
  document.getElementById('segTrain').style.width = `${((est.opt_gb + est.act_gb) / denom) * 100}%`;
  document.getElementById('segSys').style.width = `${(est.sys_gb / denom) * 100}%`;
  document.getElementById('gpuVerdict').textContent = budget.isLiveGpu
    ? `实机占用 ${budget.live.vram_used_gb} GB · ${budget.live.temp_c}°C`
    : (isLive ? `未检测到 NVIDIA GPU · 按 ${est.limit_gb} GB 档估算` : `离线按 ${est.limit_gb} GB 预算档估算 · 未连实机`);

  // 左下角任务管理器级实时显卡 & 收敛微监控卡（绝不在离线态伪造折线）
  const teleBtn = document.getElementById('sidebarMonitorBtn');
  const teleTitle = document.getElementById('teleTitle');
  const teleMetric = document.getElementById('teleMetric');
  const teleSpark = document.getElementById('teleSpark');
  const teleSub = document.getElementById('teleSub');
  const teleExtra = document.getElementById('teleExtra');
  if (!teleBtn) return;

  const metrics = STATE.live.metrics || [];
  const gpuHist = STATE.live.gpuHistory || [];
  teleBtn.classList.toggle('is-live', budget.isLiveGpu || STATE.live.job.running);

  if (metrics.length > 0) {
    const useReward = metrics.some(m => m.reward !== undefined);
    const vals = metrics.filter(m => (useReward ? m.reward !== undefined : m.loss !== undefined)).map(m => (useReward ? m.reward : m.loss));
    const last = vals.length ? vals[vals.length - 1] : 0;
    const minV = vals.length ? Math.min(...vals) - 0.05 : 0;
    const maxV = vals.length ? Math.max(...vals) + 0.05 : 1;
    teleTitle.textContent = STATE.live.job.running ? '训练收敛中' : '上次收敛曲线';
    teleMetric.textContent = useReward ? `R ${last >= 0 ? '+' : ''}${last.toFixed(2)}` : `Loss ${last.toFixed(3)}`;
    teleSpark.innerHTML = buildMiniSparkSvg(vals, minV, maxV, 'sbConv');
    teleSub.textContent = `Step ${metrics.length} · 点击展开`;
    teleExtra.textContent = budget.isLiveGpu ? `${budget.live.util_pct}%` : '';
  } else if (budget.isLiveGpu) {
    const utils = gpuHist.length ? gpuHist.map(p => Number(p.util_pct || 0)) : [Number(budget.live.util_pct || 0)];
    teleTitle.textContent = 'GPU 实时监控';
    teleMetric.textContent = `${budget.live.util_pct}%`;
    teleSpark.innerHTML = buildMiniSparkSvg(utils, 0, 100, 'sbGpu');
    teleSub.textContent = `${budget.live.vram_used_gb} / ${budget.live.vram_total_gb} GB`;
    teleExtra.textContent = `${budget.live.temp_c}°C`;
  } else if (isLive) {
    teleTitle.textContent = 'GPU 实时监控';
    teleMetric.textContent = '无 GPU';
    teleSpark.innerHTML = buildIdleSparkSvg();
    teleSub.textContent = '已连后端 · 未检测到显卡';
    teleExtra.textContent = '';
  } else {
    teleTitle.textContent = 'GPU 实时监控';
    teleMetric.textContent = '未连接';
    teleSpark.innerHTML = buildIdleSparkSvg();
    teleSub.textContent = '未连接 GPU · 点击接入';
    teleExtra.textContent = '';
  }
}

function renderTopbar() {
  const st = STEPS.find(s => s.id === STATE.stage) || STEPS[0];
  document.getElementById('topCrumb').innerHTML = `<span class="mono">${st.id}</span> · <strong>${st.name}</strong>`;

  const jobTag = document.getElementById('topJobTag');
  if (STATE.live.job.running) {
    jobTag.className = 'status-tag live';
    jobTag.textContent = STATE.live.job.stage_label || '运行中';
  } else if (STATE.live.job.stage === 'error') {
    jobTag.className = 'status-tag err';
    jobTag.textContent = '上次任务异常';
  } else {
    jobTag.className = 'status-tag hidden';
    jobTag.textContent = '';
  }

  const liveGpu = getLiveGpu();
  const connBtn = document.getElementById('topConnectBtn');
  connBtn.classList.toggle('is-live', STATE.conn.mode === 'live' && !!liveGpu);
  document.getElementById('topConnectText').textContent = STATE.conn.mode === 'live'
    ? (liveGpu ? '已连 GPU' : '已连后端 (无GPU)')
    : '连接算力';
  document.getElementById('topCliBtn').classList.toggle('active', STATE.sheet === 'cli');
  document.getElementById('topHistBtn').classList.toggle('active', STATE.sheet === 'history');

  const isDark = document.documentElement.dataset.theme === 'dark';
  const tb = document.getElementById('topThemeBtn');
  tb.innerHTML = isDark ? ICON.sun : ICON.moon;
  tb.title = isDark ? '切换浅色主题' : '切换深色主题';
}

function renderActionBar() {
  const idx = STEPS.findIndex(s => s.id === STATE.stage);
  const prev = idx > 0 ? STEPS[idx - 1] : null;
  const next = idx < STEPS.length - 1 ? STEPS[idx + 1] : null;
  const spec = getSpec();
  const est = estimateVram();
  const isLive = STATE.conn.mode === 'live';
  const running = STATE.live.job.running;

  const budget = getVramBudget();
  const left = document.getElementById('actionLeft');
  left.innerHTML = `
    ${prev ? `<button class="icon-btn" id="prevStepBtn" type="button" title="上一步：${prev.name}" aria-label="上一步">${ICON.arrowLeft}</button>` : ''}
    <span class="txt-meta mono muted">${esc(spec.label)}</span>
    <span class="txt-meta mono subtle">${budget.isLiveGpu ? `峰值估算 ${est.total_gb.toFixed(1)} / ${est.limit_gb} GB` : `离线估算 ${est.total_gb.toFixed(1)} GB (${est.limit_gb}G 档)`}</span>
  `;
  left.querySelector('#prevStepBtn')?.addEventListener('click', () => {
    stopPlayback();
    STATE.stage = prev.id;
    document.getElementById('canvasScroll').scrollTop = 0;
    renderAll();
  });

  const cta = document.getElementById('primaryCta');
  const secBtn = document.getElementById('secondaryCta');
  const primaryCls = STATE.sheet ? 'btn btn-secondary' : 'btn btn-primary';

  if (STATE.stage === '03') {
    secBtn.classList.remove('hidden');
    secBtn.disabled = running;
    secBtn.textContent = isLive ? '启动 SFT 训练' : '导出 SFT 命令';
    cta.className = primaryCls;
    cta.disabled = false;
    cta.innerHTML = `下一步：在线强化 (GRPO) ${ICON.arrowRight}`;
  } else if (STATE.stage === '04') {
    const errs = grpoErrors();
    secBtn.classList.remove('hidden');
    secBtn.disabled = false;
    secBtn.textContent = '前往监控与评测';
    cta.className = primaryCls;
    cta.disabled = errs.length > 0 || running;
    cta.innerHTML = isLive ? `${ICON.play} 启动 GRPO 训练` : `${ICON.terminal} 导出 GRPO 命令`;
  } else if (STATE.stage === '05') {
    secBtn.classList.remove('hidden');
    secBtn.disabled = false;
    secBtn.textContent = running ? '停止当前任务' : '发起基准评测';
    cta.className = primaryCls;
    cta.disabled = false;
    const nextTabLabel = STATE.ui.s5Tab === 'monitor'
      ? '进入横向实验对照'
      : (STATE.ui.s5Tab === 'compare' ? '查看 Final-200 基准' : (STATE.ui.s5Tab === 'benchmark' ? '查看 Task #2449 回放' : '返回实时监控'));
    cta.innerHTML = `${nextTabLabel} ${ICON.arrowRight}`;
  } else {
    secBtn.classList.add('hidden');
    cta.className = primaryCls;
    cta.disabled = false;
    cta.innerHTML = `下一步：${next.name} ${ICON.arrowRight}`;
  }
}

// ---------------- 单层右侧滑出面板 (Sheet) ----------------
function renderSheet() {
  const scrim = document.getElementById('sheetScrim');
  const el = document.getElementById('sideSheet');
  const open = !!STATE.sheet;
  scrim.classList.toggle('hidden', !open);
  el.classList.toggle('hidden', !open);
  if (!open) return;

  const c = STATE.config;
  const isLive = STATE.conn.mode === 'live';
  const running = STATE.live.job.running;
  const titles = {
    connect: '算力后端连接',
    cli: 'CLI 运行命令导出',
    history: '实验配方与实机记录',
    theory: '显存拆解与预算档位',
    telemetry_detail: '显卡实时遥测与收敛监控',
    compare_manage: '管理对比方案',
    exp_detail: '实验档案',
    env_check: '环境准备、自检与哈希清单',
    runtime_paths: '模型路径与运行时依赖',
    sft_advanced: 'SFT 高级优化器与追踪参数',
    grpo_advanced: 'GRPO 高级优化器与追踪参数',
    run_eval: '发起独立基准评测 (evaluate)',
    import_eval: '导入本地评测 JSON',
    mcnemar_table: '完整 McNemar 配对检验与难度分层',
    obs_viewer: STATE.sheetPayload?.title || 'Observation v2 投影原文',
  };
  let body = '';

  if (STATE.sheet === 'connect') {
    const liveGpu = getLiveGpu();
    const remoteCmd = `export TUNELAB_TOKEN="rl-$(openssl rand -hex 8)"\necho "Token: $TUNELAB_TOKEN"\npython -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765`;
    const sshCmd = `ssh -N -L 8765:127.0.0.1:8765 user@your-gpu-host`;
    const winCmd = `$env:TUNELAB_TOKEN = "rl-change-me"\npython -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765`;
    const connStateLabel = isLive ? (liveGpu ? '已连实机 GPU' : '已连后端 (无 GPU)') : '未连接后端';
    const gpuHwLabel = liveGpu
      ? `${liveGpu.name} (${liveGpu.vram_total_gb} GB)`
      : (isLive ? '未检测到 NVIDIA GPU' : '未连接');
    body = `
      <div class="stat-grid-2">
        <div class="stat-tile"><span class="txt-meta subtle">连接状态</span><span class="txt-body">${esc(connStateLabel)}</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">GPU 硬件</span><span class="txt-body">${esc(gpuHwLabel)}</span></div>
      </div>
      <div class="field-row">
        <label class="txt-meta muted" for="shUrl">后端地址（SSH 隧道填 http://127.0.0.1:8765）</label>
        <input class="input mono" id="shUrl" type="url" placeholder="http://127.0.0.1:8765 或 https://gpu.example.com" value="${esc(STATE.conn.draftUrl || TRANSPORT.baseUrl)}" />
      </div>
      <div class="field-row">
        <div class="field-head">
          <label class="txt-meta muted" for="shTok">访问口令 (TUNELAB_TOKEN)</label>
          <button class="icon-btn" id="shEyeTok" type="button" aria-label="显示或隐藏口令">${ICON.eye}</button>
        </div>
        <input class="input mono" id="shTok" type="${STATE.ui.connShowTok ? 'text' : 'password'}" placeholder="仅存于当前页面内存，不写入磁盘" value="${esc(STATE.conn.draftToken || TRANSPORT.token)}" />
      </div>
      <div style="display:flex;gap:8px;">
        <button class="btn btn-primary" id="shConnBtn" type="button" style="flex:1;" ${STATE.conn.testing ? 'disabled' : ''}>${STATE.conn.testing ? '探测中…' : '测试并连接'}</button>
        ${isLive ? `<button class="btn btn-secondary" id="shDiscBtn" type="button">断开</button>` : `<button class="btn btn-secondary" id="shToCliBtn" type="button">改用 CLI</button>`}
      </div>
      ${STATE.conn.feedback ? `<div class="feedback-box ${STATE.conn.feedback.type}">${esc(STATE.conn.feedback.text)}</div>` : ''}
      <div class="disclosure">
        <button class="disclosure-toggle" id="shCmdToggle" type="button"><span>云端 GPU 启动命令与中文部署教程</span><span>${STATE.ui.connCmdsOpen ? '收起' : '展开'}</span></button>
        ${STATE.ui.connCmdsOpen ? `
          <div class="field-row">
            <div class="field-head"><span class="txt-meta muted">1. 云端 Linux GPU 启动（配合 SSH 隧道）</span><button class="icon-btn" id="shCopyRemote" type="button" aria-label="复制启动命令">${ICON.copy}</button></div>
            <div class="obs-box">${esc(remoteCmd)}</div>
          </div>
          <div class="field-row">
            <div class="field-head"><span class="txt-meta muted">2. 本地终端建立 SSH 端口转发</span><button class="icon-btn" id="shCopySsh" type="button" aria-label="复制隧道命令">${ICON.copy}</button></div>
            <div class="obs-box">${esc(sshCmd)}</div>
          </div>
          <div class="field-row">
            <div class="field-head"><span class="txt-meta muted">Windows PowerShell 启动</span><button class="icon-btn" id="shCopyWin" type="button" aria-label="复制 Windows 命令">${ICON.copy}</button></div>
            <div class="obs-box">${esc(winCmd)}</div>
          </div>
          <a class="btn btn-secondary" href="https://github.com/nickhuuu/tiny-agentic-rl/blob/main/DEPLOY.zh-CN.md" target="_blank" rel="noopener noreferrer">查看完整中文 GPU 部署与排障手册</a>
        ` : ''}
      </div>
    `;
  } else if (STATE.sheet === 'cli') {
    const cli = buildCli();
    body = `
      <div class="field-head" style="flex-wrap:wrap;">
        <div class="seg-group">
          <button class="seg-btn ${STATE.cliFocus === 'all' ? 'active' : ''}" data-cf="all" type="button">全流程</button>
          <button class="seg-btn ${STATE.cliFocus === 'check' ? 'active' : ''}" data-cf="check" type="button">自检</button>
          <button class="seg-btn ${STATE.cliFocus === 'sft' ? 'active' : ''}" data-cf="sft" type="button">SFT</button>
          <button class="seg-btn ${STATE.cliFocus === 'grpo' ? 'active' : ''}" data-cf="grpo" type="button">GRPO</button>
          <button class="seg-btn ${STATE.cliFocus === 'evaluate' ? 'active' : ''}" data-cf="evaluate" type="button">评测</button>
        </div>
        <div class="seg-group">
          <button class="seg-btn ${STATE.cliShell === 'ps1' ? 'active' : ''}" data-sh="ps1" type="button">PS</button>
          <button class="seg-btn ${STATE.cliShell === 'bash' ? 'active' : ''}" data-sh="bash" type="button">Sh</button>
        </div>
      </div>
      <div class="obs-box" style="max-height:none;flex:1;">${esc(cli)}</div>
      <button class="btn btn-primary" id="shCopyCliBtn" type="button">${ICON.copy} 复制当前命令</button>
    `;
  } else if (STATE.sheet === 'history') {
    const runs = STATE.conn.runs || [];
    const adapters = STATE.conn.localAdapters || [];
    body = `
      <div class="seg-group" style="width:100%;">
        <button class="seg-btn ${STATE.ui.historyTab === 'archived' ? 'active' : ''}" style="flex:1;" data-htab="archived" type="button">归档实验配方</button>
        <button class="seg-btn ${STATE.ui.historyTab === 'live' ? 'active' : ''}" style="flex:1;" data-htab="live" type="button">实机产出与记录 (${runs.length})</button>
      </div>
      ${STATE.ui.historyTab === 'archived' ? `
        <div class="choice-list">
          ${ARCHIVED_PRESETS.map(p => `
            <button class="row-option" data-preset="${p.id}" type="button">
              <div class="row-option-main">
                <span>${esc(p.name)}</span>
                <span class="txt-meta subtle">${esc(p.meta)}</span>
              </div>
              <span class="row-option-right txt-meta">一键套用</span>
            </button>
          `).join('')}
        </div>
        <button class="btn btn-primary" id="shGoBench" type="button">前往 Final-200 基准驾驶舱</button>
      ` : (isLive ? `
        ${adapters.length ? `
          <div class="field-row">
            <span class="txt-meta muted">已发现本地 LoRA 权重 (${adapters.length})</span>
            <div class="choice-list">
              ${adapters.map(a => `
                <button class="row-option" data-use-ad="${esc(a.path)}" type="button">
                  <div class="row-option-main">
                    <span class="mono">${esc(a.path)}</span>
                    <span class="txt-meta subtle">${esc(a.command)} · ${esc(a.model || 'Qwen3')}</span>
                  </div>
                  <span class="row-option-right txt-meta">填入 GRPO</span>
                </button>
              `).join('')}
            </div>
          </div>
        ` : `<div class="feedback-box">当前 outputs/ 目录下暂无已保存的 LoRA Adapter。</div>`}
        <button class="btn btn-primary" id="shHistClose" type="button">关闭面板</button>
      ` : `
        <div class="feedback-box">当前未连接实机后端，无法读取本机 outputs/ 产出目录。请先连接算力后端。</div>
        <button class="btn btn-primary" id="shHistToConn" type="button">前往连接算力</button>
      `)}
    `;
  } else if (STATE.sheet === 'theory') {
    const liveGpu = getLiveGpu();
    const estOn = estimateVram('grpo', false);
    const estOff = estimateVram('grpo', true);
    body = `
      ${liveGpu ? `
        <div class="feedback-box ok">已实时读取宿主机 GPU：${esc(liveGpu.name)}（${liveGpu.vram_total_gb} GB）</div>
      ` : `
        ${isLive ? `<div class="feedback-box warn">已连接后端，但未检测到 NVIDIA GPU（${esc(STATE.conn.system?.gpu?.error || 'nvidia-smi 不可用')}）；下方仅用于离线显存规划。</div>` : `<div class="feedback-box">当前未连接实机 GPU。以下显存拆解基于你选择的目标显存预算档计算，并非本机硬件检测结果。</div>`}
        <div class="field-row">
          <span class="txt-meta muted">目标显存预算档（离线规划估算）</span>
          <select class="select" id="shGpuPick">
            ${VRAM_TIERS.map(t => `<option value="${t.id}" ${STATE.vramTierId === t.id ? 'selected' : ''}>${t.optionLabel}</option>`).join('')}
          </select>
        </div>
      `}
      <div class="stat-grid-2 tnum">
        <div class="stat-tile"><span class="txt-meta subtle">BF16 权重</span><span class="txt-body mono">${estOn.model_gb.toFixed(2)} GB</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">LoRA 优化器</span><span class="txt-body mono">${estOn.opt_gb.toFixed(2)} GB</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">激活与 KV 缓存</span><span class="txt-body mono">${estOn.act_gb.toFixed(2)} GB</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">CUDA 与商店索引</span><span class="txt-body mono">${estOn.sys_gb.toFixed(2)} GB</span></div>
      </div>
      <div class="card-divider"></div>
      <div class="mask-item">
        <div class="mask-head"><span class="txt-meta">梯度检查点</span><span class="txt-meta subtle">后端固定开启</span></div>
        <div class="txt-meta muted">开启后 8K 上下文激活约 ${estOn.act_gb.toFixed(1)} GB；若关闭则理论升至 ${estOff.act_gb.toFixed(1)} GB。</div>
      </div>
      <div class="mask-item">
        <div class="mask-head"><span class="txt-meta">LoRA 注入模块</span><span class="txt-meta subtle">后端固定 q/k/v/o</span></div>
        <div class="txt-meta muted">原仓库 cli.py 固定注入全部 28 层注意力 q_proj / k_proj / v_proj / o_proj，r 与 α 可在步骤 03 自由调节。</div>
      </div>
      <button class="btn btn-primary" id="shDoneBtn" type="button">完成</button>
    `;
  } else if (STATE.sheet === 'env_check') {
    const env = STATE.data.environment;
    const rtFiles = Object.entries(env.runtime_files_sha256 || {});
    const idxOk = STATE.conn.system?.simulator_indexed;
    body = `
      <div class="field-row">
        <span class="txt-meta muted">Step A · 初始化 ShopSimulator 商品检索索引 (prepare-env)</span>
        <div class="stat-grid-2">
          <div class="stat-tile"><span class="txt-meta subtle">环境版本</span><span class="txt-meta mono">${esc(env.environment_version)}</span></div>
          <div class="stat-tile"><span class="txt-meta subtle">本地索引状态</span><span class="txt-meta">${isLive ? (idxOk ? '已构建' : '未构建') : '未连接后端'}</span></div>
        </div>
        <button class="btn btn-secondary" id="shPrepEnvBtn" type="button" ${running ? 'disabled' : ''}>${isLive ? '运行 prepare-env 构建索引' : '导出 prepare-env 命令'}</button>
      </div>
      <div class="card-divider"></div>
      <div class="field-row">
        <span class="txt-meta muted">Step B · 运行环境与防泄露自检 (run.py check)</span>
        <label class="row-switch"><span>SFT 全量分词与滑窗审计 (--audit-sft)</span><input type="checkbox" id="ctrl-audit_sft" ${c.audit_sft ? 'checked' : ''} /></label>
        <label class="row-switch"><span>CUDA 本地短生成验证 (--cuda-generate)</span><input type="checkbox" id="ctrl-cuda_generate" ${c.cuda_generate ? 'checked' : ''} /></label>
        <label class="row-switch"><span>ShopSimulator 教师轨迹回放 (--simulator)</span><input type="checkbox" id="ctrl-simulator" ${c.simulator ? 'checked' : ''} /></label>
        <button class="btn btn-primary" id="shRunCheckBtn" type="button" ${running ? 'disabled' : ''}>${isLive ? '启动环境自检 (check)' : '导出 check 命令'}</button>
      </div>
      <div class="card-divider"></div>
      <div class="field-row">
        <span class="txt-meta muted">冻结环境 SHA-256 指纹清单</span>
        <div class="stat-grid-2">
          <div class="stat-tile"><span class="txt-meta subtle">ShopSimulator Commit</span><span class="txt-meta mono">${esc(env.shopsimulator_commit.slice(0, 12))}</span></div>
          <div class="stat-tile"><span class="txt-meta subtle">商品语料 SHA-256</span><span class="txt-meta mono">${esc(env.product_data_sha256.slice(0, 12))}</span></div>
          ${rtFiles.map(([k, v]) => `<div class="stat-tile"><span class="txt-meta subtle mono">${esc(k)}</span><span class="txt-meta mono">${esc(v.slice(0, 12))}</span></div>`).join('')}
        </div>
      </div>
    `;
  } else if (STATE.sheet === 'runtime_paths') {
    const localModels = STATE.conn.localModels || [];
    body = `
      ${localModels.length ? `
        <div class="field-row">
          <span class="txt-meta muted">已发现本机 Qwen3 权重目录</span>
          <div class="choice-list">
            ${localModels.map(m => `
              <button class="row-option ${c.model_path === m.path ? 'active' : ''}" data-pick-model="${esc(m.path)}" type="button">
                <span class="mono">${esc(m.name)}</span>
                <span class="row-option-right txt-meta mono">${esc(m.path)}</span>
              </button>
            `).join('')}
          </div>
        </div>
      ` : (isLive ? `<div class="feedback-box">当前宿主机 ./models/ 目录下暂未发现本地权重，请确认下载路径或手动填写 --model 目录。</div>` : '')}
      <div class="field-row"><span class="txt-meta muted">本地模型目录 (--model)</span><input class="input mono" id="sh-model_path" type="text" value="${esc(c.model_path)}" /></div>
      <div class="field-row">
        <span class="txt-meta muted">分词器后端 (--tokenizer-backend)</span>
        <select class="select mono" id="ctrl-tokenizer_backend">
          <option value="fast" ${c.tokenizer_backend === 'fast' ? 'selected' : ''}>fast (推荐)</option>
          <option value="slow" ${c.tokenizer_backend === 'slow' ? 'selected' : ''}>slow (Qwen2Tokenizer)</option>
        </select>
      </div>
      <div class="field-row"><span class="txt-meta muted">本地 TRL 源码目录 (--trl-source，可选)</span><input class="input mono" id="ctrl-trl_source" type="text" placeholder="留空使用环境已安装 TRL 1.14.0" value="${esc(c.trl_source)}" /></div>
      <button class="btn btn-primary" id="shDoneBtn" type="button">保存运行时设置</button>
    `;
  } else if (STATE.sheet === 'sft_advanced') {
    body = `
      <div class="stat-grid-2">
        <div class="field-row"><span class="txt-meta muted">预热比例 (warmup_ratio)</span><input class="input mono" id="ctrl-sft_warmup_ratio" type="number" min="0" max="0.99" step="0.01" value="${c.sft_warmup_ratio}" /></div>
        <div class="field-row"><span class="txt-meta muted">权重衰减 (weight_decay)</span><input class="input mono" id="ctrl-sft_weight_decay" type="number" min="0" max="0.5" step="0.01" value="${c.sft_weight_decay}" /></div>
        <div class="field-row"><span class="txt-meta muted">梯度裁剪 (max_grad_norm)</span><input class="input mono" id="ctrl-sft_max_grad_norm" type="number" min="0.1" max="10" step="0.1" value="${c.sft_max_grad_norm}" /></div>
        <div class="field-row"><span class="txt-meta muted">最大步数 (--max-steps，可选)</span><input class="input mono" id="ctrl-sft_max_steps" type="number" min="1" placeholder="按轮数自动" value="${esc(c.sft_max_steps)}" /></div>
        <div class="field-row"><span class="txt-meta muted">检查点保存间隔 (--save-steps)</span><input class="input mono" id="ctrl-sft_save_steps" type="number" min="1" max="500" value="${c.sft_save_steps}" /></div>
        <div class="field-row"><span class="txt-meta muted">随机种子 (--seed)</span><input class="input mono" id="ctrl-seed" type="number" min="0" max="99999" value="${c.seed}" /></div>
      </div>
      <div class="field-row"><span class="txt-meta muted">SFT 输出目录 (--output)</span><input class="input mono" id="ctrl-sft_output" type="text" value="${esc(c.sft_output)}" /></div>
      <div class="field-row"><span class="txt-meta muted">断点续训目录 (--resume-from-checkpoint)</span><input class="input mono" id="ctrl-sft_resume_from_checkpoint" type="text" placeholder="可选，指向 checkpoint-* 目录" value="${esc(c.sft_resume_from_checkpoint)}" /></div>
      <div class="stat-grid-2">
        <div class="field-row">
          <span class="txt-meta muted">SwanLab 追踪模式</span>
          <select class="select mono" id="ctrl-sft_swanlab_mode">
            <option value="disabled" ${c.sft_swanlab_mode === 'disabled' ? 'selected' : ''}>disabled</option>
            <option value="local" ${c.sft_swanlab_mode === 'local' ? 'selected' : ''}>local</option>
            <option value="cloud" ${c.sft_swanlab_mode === 'cloud' ? 'selected' : ''}>cloud</option>
          </select>
        </div>
        <div class="field-row"><span class="txt-meta muted">SwanLab 项目名</span><input class="input mono" id="ctrl-sft_swanlab_project" type="text" value="${esc(c.sft_swanlab_project)}" /></div>
      </div>
      <div class="field-row"><span class="txt-meta muted">自定义实验名 (--run-name)</span><input class="input mono" id="ctrl-sft_run_name" type="text" placeholder="留空自动生成" value="${esc(c.sft_run_name)}" /></div>
      <button class="btn btn-primary" id="shDoneBtn" type="button">保存 SFT 高级参数</button>
    `;
  } else if (STATE.sheet === 'grpo_advanced') {
    body = `
      <div class="stat-grid-2">
        <div class="field-row"><span class="txt-meta muted">训练轮数 (--epochs)</span><input class="input mono" id="ctrl-grpo_epochs" type="number" min="0.1" max="10" step="0.5" value="${c.grpo_epochs}" /></div>
        <div class="field-row"><span class="txt-meta muted">预热比例 (warmup_ratio)</span><input class="input mono" id="ctrl-grpo_warmup_ratio" type="number" min="0" max="0.99" step="0.01" value="${c.grpo_warmup_ratio}" /></div>
        <div class="field-row"><span class="txt-meta muted">权重衰减 (weight_decay)</span><input class="input mono" id="ctrl-grpo_weight_decay" type="number" min="0" max="0.5" step="0.01" value="${c.grpo_weight_decay}" /></div>
        <div class="field-row"><span class="txt-meta muted">梯度裁剪 (max_grad_norm)</span><input class="input mono" id="ctrl-grpo_max_grad_norm" type="number" min="0.1" max="10" step="0.1" value="${c.grpo_max_grad_norm}" /></div>
        <div class="field-row"><span class="txt-meta muted">检查点保存间隔 (--save-steps)</span><input class="input mono" id="ctrl-grpo_save_steps" type="number" min="1" max="500" value="${c.grpo_save_steps}" /></div>
        <div class="field-row"><span class="txt-meta muted">随机种子 (--seed)</span><input class="input mono" id="ctrl-seed" type="number" min="0" max="99999" value="${c.seed}" /></div>
      </div>
      <div class="field-row"><span class="txt-meta muted">GRPO 输出目录 (--output)</span><input class="input mono" id="ctrl-grpo_output" type="text" value="${esc(c.grpo_output)}" /></div>
      <div class="field-row"><span class="txt-meta muted">断点续训目录 (--resume-from-checkpoint)</span><input class="input mono" id="ctrl-grpo_resume_from_checkpoint" type="text" placeholder="可选，指向 checkpoint-* 目录" value="${esc(c.grpo_resume_from_checkpoint)}" /></div>
      <div class="stat-grid-2">
        <div class="field-row">
          <span class="txt-meta muted">SwanLab 追踪模式</span>
          <select class="select mono" id="ctrl-grpo_swanlab_mode">
            <option value="disabled" ${c.grpo_swanlab_mode === 'disabled' ? 'selected' : ''}>disabled</option>
            <option value="local" ${c.grpo_swanlab_mode === 'local' ? 'selected' : ''}>local</option>
            <option value="cloud" ${c.grpo_swanlab_mode === 'cloud' ? 'selected' : ''}>cloud</option>
          </select>
        </div>
        <div class="field-row"><span class="txt-meta muted">SwanLab 项目名</span><input class="input mono" id="ctrl-grpo_swanlab_project" type="text" value="${esc(c.grpo_swanlab_project)}" /></div>
      </div>
      <div class="field-row"><span class="txt-meta muted">自定义实验名 (--run-name)</span><input class="input mono" id="ctrl-grpo_run_name" type="text" placeholder="留空自动生成" value="${esc(c.grpo_run_name)}" /></div>
      <button class="btn btn-primary" id="shDoneBtn" type="button">保存 GRPO 高级参数</button>
    `;
  } else if (STATE.sheet === 'run_eval') {
    const adapters = STATE.conn.localAdapters || [];
    body = `
      <div class="field-row">
        <span class="txt-meta muted">评测数据集 (--split)</span>
        <div class="seg-group" style="width:100%;">
          <button class="seg-btn ${c.eval_split === 'final' ? 'active' : ''}" style="flex:1;" data-eval-split="final" type="button">Final-200 (200 题)</button>
          <button class="seg-btn ${c.eval_split === 'validation' ? 'active' : ''}" style="flex:1;" data-eval-split="validation" type="button">GRPO 验证集 (50 题)</button>
        </div>
      </div>
      <div class="field-row">
        <span class="txt-meta muted">待测 Adapter 路径 (--adapter，留空评测底座零样本)</span>
        <input class="input mono" id="ctrl-eval_adapter" type="text" placeholder="留空评测 Base 模型，或填写 outputs/grpo-17b/final" value="${esc(c.eval_adapter)}" />
        ${adapters.length ? `
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="tool-btn" data-ev-ad="" type="button">底座零样本</button>
            ${adapters.slice(0, 4).map(a => `<button class="tool-btn mono" data-ev-ad="${esc(a.path)}" type="button">${esc(a.name)}</button>`).join('')}
          </div>
        ` : ''}
      </div>
      <label class="row-switch">
        <span>启用随机采样解码 (--do-sample，关闭即确定性贪婪)</span>
        <input type="checkbox" id="ctrl-eval_do_sample" ${c.eval_do_sample ? 'checked' : ''} />
      </label>
      <div class="stat-grid-2">
        <div class="field-row"><span class="txt-meta muted">采样温度 (--temperature)</span><input class="input mono" id="ctrl-eval_temperature" type="number" min="0.1" max="2.0" step="0.1" value="${c.eval_temperature}" /></div>
        <div class="field-row"><span class="txt-meta muted">题目数量上限 (--limit)</span><input class="input mono" id="ctrl-eval_limit" type="number" min="1" max="200" placeholder="全量评测" value="${esc(c.eval_limit)}" /></div>
      </div>
      <div class="field-row"><span class="txt-meta muted">结果 JSON 输出路径 (--output)</span><input class="input mono" id="ctrl-eval_output" type="text" value="${esc(c.eval_output)}" /></div>
      <button class="btn btn-primary" id="shLaunchEvalBtn" type="button" ${running ? 'disabled' : ''}>${isLive ? `${ICON.play} 启动独立基准评测` : `${ICON.terminal} 导出 evaluate 命令`}</button>
    `;
  } else if (STATE.sheet === 'import_eval') {
    const serverEvals = STATE.conn.evaluations || [];
    const schemaText = `{\n  "summary": {\n    "tasks": 200,\n    "strict_successes": 97,\n    "mean_reward": 0.247,\n    "reasons": { "gold_purchase": 97, "wrong_purchase": 52 }\n  },\n  "episodes": []\n}`;
    body = `
      ${serverEvals.length ? `
        <div class="field-row">
          <span class="txt-meta muted">从后端 outputs/ 直接加载评测结果</span>
          <div class="choice-list">
            ${serverEvals.map(ev => `
              <button class="row-option" data-load-ev="${esc(ev.id)}" type="button">
                <div class="row-option-main">
                  <span class="mono">${esc(ev.filename)}</span>
                  <span class="txt-meta subtle">${ev.tasks} 题 · 均奖 ${ev.mean_reward >= 0 ? '+' : ''}${ev.mean_reward.toFixed(3)}</span>
                </div>
                <span class="row-option-right mono txt-accent">${fmtPct(ev.strict_rate)}</span>
              </button>
            `).join('')}
          </div>
        </div>
        <div class="card-divider"></div>
      ` : ''}
      <div class="feedback-box">支持上传 <span class="mono">run.py evaluate --output *.json</span> 生成的本地评测文件，与归档基准严格区分展示。</div>
      <input class="hidden" id="evalFileInput" type="file" accept=".json,application/json" />
      <button class="btn btn-primary" id="pickJsonBtn" type="button">${ICON.upload} 选择本地评测 JSON</button>
      ${STATE.live.customEval ? `<button class="btn btn-secondary" id="clearImportBtn" type="button">恢复归档 4 组对照</button>` : ''}
      ${STATE.ui.importError ? `<div class="feedback-box err">${esc(STATE.ui.importError)}</div>` : ''}
      <div class="obs-box">${esc(schemaText)}</div>
    `;
  } else if (STATE.sheet === 'mcnemar_table') {
    const f2 = STATE.data.final200;
    const strata = f2.difficulty_strata;
    body = `
      <div style="overflow-x:auto;">
        <table class="data-table tnum">
          <thead><tr><th>配对组合</th><th>B:A 独赢</th><th>净增</th><th>McNemar p</th><th>奖励 Δ (95% CI)</th></tr></thead>
          <tbody>
            ${f2.paired.map(p => `
              <tr>
                <td>${esc(p.a)} → ${esc(p.b)}</td>
                <td class="mono">${p.b_only} : ${p.a_only}</td>
                <td class="mono">${p.strict_delta >= 0 ? `+${p.strict_delta}` : p.strict_delta}</td>
                <td class="mono ${p.mcnemar_exact_p < 0.05 ? 'txt-accent' : 'muted'}">${fmtP(p.mcnemar_exact_p)}</td>
                <td class="mono">${p.mean_reward_delta >= 0 ? '+' : ''}${p.mean_reward_delta.toFixed(3)} [${p.mean_reward_delta_ci95[0].toFixed(2)}, ${p.mean_reward_delta_ci95[1].toFixed(2)}]</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
      <div class="card-divider"></div>
      <div class="field-row">
        <span class="txt-meta muted">200 题跨配置难度分层（0/4 ~ 4/4 解出数）</span>
        <div class="stat-grid-5 tnum">
          <div class="stat-tile"><span class="txt-meta subtle">0/4</span><span class="txt-body mono">${strata.solved_by_0_of_4}</span></div>
          <div class="stat-tile"><span class="txt-meta subtle">1/4</span><span class="txt-body mono">${strata.solved_by_1_of_4}</span></div>
          <div class="stat-tile"><span class="txt-meta subtle">2/4</span><span class="txt-body mono">${strata.solved_by_2_of_4}</span></div>
          <div class="stat-tile"><span class="txt-meta subtle">3/4</span><span class="txt-body mono">${strata.solved_by_3_of_4}</span></div>
          <div class="stat-tile"><span class="txt-meta subtle">4/4</span><span class="txt-body mono txt-accent">${strata.solved_by_4_of_4}</span></div>
        </div>
      </div>
      <button class="btn btn-primary" id="shDoneBtn" type="button">关闭详表</button>
    `;
  } else if (STATE.sheet === 'telemetry_detail') {
    const gpu = STATE.conn.system?.gpu;
    const hist = STATE.live.gpuHistory || [];
    const utils = hist.length ? hist.map(p => Number(p.util_pct || 0)) : (gpu?.available ? [Number(gpu.util_pct || 0)] : []);
    const vrams = hist.length ? hist.map(p => Number(p.vram_used_gb || 0)) : (gpu?.available ? [Number(gpu.vram_used_gb || 0)] : []);
    const metrics = STATE.live.metrics || [];
    const useReward = metrics.some(m => m.reward !== undefined);
    const mVals = metrics.filter(m => (useReward ? m.reward !== undefined : m.loss !== undefined)).map(m => (useReward ? m.reward : m.loss));

    const makeAreaChart = (arr, yMin, yMax, unit, gid) => {
      const sw = 380, sh = 128, pl = 42, pr = 10, pt = 12, pb = 20, pw = sw - pl - pr, ph = sh - pt - pb;
      const seq = arr.length >= 2 ? arr : (arr.length === 1 ? [arr[0], arr[0]] : [0, 0]);
      const span = Math.max(1e-6, yMax - yMin);
      const pts = seq.map((v, i) => [pl + (i / Math.max(1, seq.length - 1)) * pw, pt + (1 - clamp((v - yMin) / span, 0, 1)) * ph]);
      const ld = smoothPath(pts);
      const ad = `${ld} L ${(pl + pw).toFixed(1)} ${(pt + ph).toFixed(1)} L ${pl.toFixed(1)} ${(pt + ph).toFixed(1)} Z`;
      return `
        <svg viewBox="0 0 ${sw} ${sh}" style="width:100%;height:auto;display:block;">
          <defs>
            <linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.28"/>
              <stop offset="100%" stop-color="var(--accent)" stop-opacity="0.02"/>
            </linearGradient>
          </defs>
          ${[0, 0.5, 1].map(f => {
            const y = pt + (1 - f) * ph, val = yMin + span * f;
            return `<line x1="${pl}" y1="${y.toFixed(1)}" x2="${sw - pr}" y2="${y.toFixed(1)}" stroke="var(--divider)" stroke-width="1"/><text x="4" y="${(y + 4).toFixed(1)}" fill="var(--text-3)" font-size="12" font-family="var(--font-mono)">${yMax >= 10 ? Math.round(val) : val.toFixed(1)}${unit}</text>`;
          }).join('')}
          <path d="${ad}" fill="url(#${gid})"/>
          <path d="${ld}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linecap="round"/>
        </svg>
      `;
    };

    body = `
      <div class="stat-grid-2 tnum">
        <div class="stat-tile"><span class="txt-meta subtle">GPU 核心利用率</span><span class="txt-title mono ${gpu?.available ? 'txt-accent' : ''}">${gpu?.available ? `${gpu.util_pct}%` : (isLive ? '无 GPU' : '未连接')}</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">实机显存占用</span><span class="txt-title mono">${gpu?.available ? `${gpu.vram_used_gb} / ${gpu.vram_total_gb} GB` : '--'}</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">核心温度</span><span class="txt-title mono">${gpu?.available ? `${gpu.temp_c}°C` : '--'}</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">实时功耗</span><span class="txt-title mono">${gpu?.power_w != null ? `${gpu.power_w} W` : '--'}</span></div>
      </div>

      ${gpu?.available ? `
        <div class="field-row">
          <div class="field-head"><span class="txt-meta muted">GPU 利用率曲线 (最近 ${Math.max(1, utils.length)} 次采样)</span><span class="txt-meta mono subtle">${esc(gpu.name)}</span></div>
          ${makeAreaChart(utils, 0, 100, '%', 'tmUtilGrad')}
        </div>
        <div class="field-row">
          <div class="field-head"><span class="txt-meta muted">实机显存占用曲线</span><span class="txt-meta mono subtle">${gpu.vram_pct}%</span></div>
          ${makeAreaChart(vrams, 0, Math.max(1, gpu.vram_total_gb), 'G', 'tmVramGrad')}
        </div>
      ` : (isLive
        ? `<div class="feedback-box warn">已连接后端服务，但宿主机未检测到 NVIDIA GPU（${esc(gpu?.error || 'nvidia-smi 不可用')}）。</div>`
        : `<div class="feedback-box">当前未连接 GPU 后端。接入本机或云端 GPU 服务后，此处将以 3 秒频率实时刷新任务管理器级显卡曲线。</div>`)}

      <div class="card-divider"></div>
      <div class="field-row">
        <div class="field-head"><span class="txt-meta muted">当前任务收敛曲线</span><span class="txt-meta mono subtle">${STATE.live.job.stage_label || '空闲'}</span></div>
        ${mVals.length ? makeAreaChart(mVals, Math.min(...mVals) - 0.05, Math.max(...mVals) + 0.05, '', 'tmConvGrad') : `<div class="feedback-box">当前暂无运行中的训练步指标。启动 SFT 或 GRPO 后将实时绘制 Loss / Reward 收敛曲线。</div>`}
      </div>

      <div style="display:flex;gap:8px;">
        ${isLive
          ? `<button class="btn btn-primary" id="shTeleToMon" type="button" style="flex:1;">前往实时监控页</button>`
          : `<button class="btn btn-primary" id="shTeleToConn" type="button" style="flex:1;">前往连接算力</button>`}
        <button class="btn btn-secondary" id="shTeleToCmp" type="button">横向实验对照</button>
      </div>
    `;
  } else if (STATE.sheet === 'compare_manage') {
    const all = STATE.live.experiments || [];
    const liveRuns = all.filter(e => e.source === 'live');
    const archRuns = all.filter(e => e.source === 'archived');
    const renderManageGroup = (items) => items.map(e => {
      const on = STATE.ui.compareIds.includes(e.run_id);
      const badgeVal = e.summary?.strict_rate != null
        ? fmtPct(e.summary.strict_rate)
        : (e.summary?.final_loss != null ? `Loss ${e.summary.final_loss.toFixed(3)}` : (e.summary?.final_reward != null ? `R ${e.summary.final_reward >= 0 ? '+' : ''}${e.summary.final_reward.toFixed(2)}` : e.status));
      return `
        <div class="manage-row-wrap">
          <button class="row-option ${on ? 'active' : ''}" data-mgr-toggle="${esc(e.run_id)}" type="button">
            <div class="row-option-main">
              <span>${esc(e.name)}</span>
              <span class="txt-meta subtle">${(e.command || '').toUpperCase()} · ${e.summary?.steps ?? 0} 步</span>
            </div>
            <span class="row-option-right mono">${on ? ICON.check : ''} ${esc(badgeVal)}</span>
          </button>
          <button class="icon-btn" data-mgr-edit="${esc(e.run_id)}" type="button" title="查看或编辑实验档案" aria-label="编辑实验档案">${ICON.fileText}</button>
        </div>
      `;
    }).join('');
    body = `
      <div class="field-head">
        <span class="txt-meta muted">勾选 2–4 组方案进入顶部对照栏</span>
        <span class="txt-meta mono txt-accent">${STATE.ui.compareIds.length} / 4</span>
      </div>
      <div class="sheet-group-title">历史运行 (${liveRuns.length})</div>
      ${liveRuns.length ? `<div class="choice-list tnum">${renderManageGroup(liveRuns)}</div>` : `<div class="feedback-box">尚无实机运行记录。完成任意 SFT / GRPO / 评测任务后将自动保存至此。</div>`}
      <div class="sheet-group-title">归档基线 (${archRuns.length})</div>
      <div class="choice-list tnum">${renderManageGroup(archRuns)}</div>
      <button class="btn btn-primary" id="shDoneBtn" type="button">完成选择</button>
    `;
  } else if (STATE.sheet === 'exp_detail') {
    const exp = (STATE.live.experiments || []).find(e => e.run_id === STATE.ui.compareFocusId) || (STATE.live.experiments || [])[0];
    const isArch = !exp || exp.source === 'archived';
    const cfg = exp?.config || {};
    body = exp ? `
      <div class="stat-grid-2 tnum">
        <div class="stat-tile"><span class="txt-meta subtle">档案来源</span><span class="txt-body">${isArch ? '归档基线 (只读)' : '历史运行'}</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">阶段与状态</span><span class="txt-body mono">${esc((exp.command || '').toUpperCase())} · ${esc(exp.status || '')}</span></div>
      </div>
      <div class="field-row">
        <span class="txt-meta muted">运行名称</span>
        <input class="input" id="shExpName" type="text" value="${esc(exp.name || '')}" ${isArch ? 'disabled' : ''} />
      </div>
      <div class="field-row">
        <span class="txt-meta muted">改进备注</span>
        <textarea class="textarea" id="shExpNote" placeholder="记录本次超参调整思路与结论…" ${isArch ? 'disabled' : ''}>${esc(exp.note || '')}</textarea>
      </div>
      <div class="stat-grid-2 tnum">
        <div class="stat-tile"><span class="txt-meta subtle">模型与学习率</span><span class="txt-meta mono">${esc(cfg.model_id || exp.model_id || '—')} · ${cfg.learning_rate ? fmtLr(cfg.learning_rate) : '—'}</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">LoRA / 采样</span><span class="txt-meta mono">${cfg.lora_rank ? `r=${cfg.lora_rank}` : '—'} · ${cfg.num_generations ? `G=${cfg.num_generations}` : `${cfg.epochs || '—'}ep`}</span></div>
      </div>
      <div style="display:flex;gap:8px;">
        <button class="btn ${isArch ? 'btn-primary' : 'btn-secondary'}" id="shApplyExpBtn" type="button" style="flex:1;">回填到工作台</button>
        ${!isArch ? `<button class="btn btn-primary" id="shSaveExpBtn" type="button" style="flex:1;">保存更改</button>` : ''}
      </div>
      ${!isArch ? (STATE.ui.expConfirmDelete ? `
        <div class="inline-confirm">
          <span class="txt-meta txt-err">确认永久删除该运行记录「${esc(exp.name)}」？（不影响已保存的模型权重文件）</span>
          <div style="display:flex;gap:8px;">
            <button class="btn btn-danger btn-sm" id="shConfirmDelBtn" type="button" style="flex:1;">确认删除</button>
            <button class="btn btn-secondary btn-sm" id="shCancelDelBtn" type="button">取消</button>
          </div>
        </div>
      ` : `<button class="btn btn-danger btn-sm" id="shDelExpBtn" type="button">删除运行</button>`) : ''}
      <div class="card-divider"></div>
      <div class="field-row">
        <span class="txt-meta muted">运行 ID：${esc(exp.run_id)} · 完整配置快照</span>
        <div class="obs-box">${esc(JSON.stringify(cfg, null, 2))}</div>
      </div>
    ` : `<div class="feedback-box">未找到实验档案。</div>`;
  } else {
    const content = STATE.sheetPayload?.content || '';
    body = `
      <div class="obs-box" style="max-height:none;flex:1;">${esc(content)}</div>
      <button class="btn btn-primary" id="shCopyObsBtn" type="button">${ICON.copy} 复制全文</button>
    `;
  }

  el.innerHTML = `
    <div class="sheet-head">
      <span class="txt-title">${titles[STATE.sheet] || '详情面板'}</span>
      <button class="icon-btn" id="sheetCloseBtn" type="button" aria-label="关闭面板">${ICON.close}</button>
    </div>
    <div class="sheet-body">${body}</div>
  `;

  el.querySelector('#sheetCloseBtn')?.addEventListener('click', closeSheet);
  el.querySelector('#shDoneBtn')?.addEventListener('click', closeSheet);
  el.querySelector('#shCopyObsBtn')?.addEventListener('click', () => copyText(STATE.sheetPayload?.content || '', '已复制原文'));

  if (STATE.sheet === 'connect') {
    const u = el.querySelector('#shUrl'), t = el.querySelector('#shTok');
    u?.addEventListener('input', e => { STATE.conn.draftUrl = e.target.value; });
    t?.addEventListener('input', e => { STATE.conn.draftToken = e.target.value; });
    el.querySelector('#shEyeTok')?.addEventListener('click', () => { STATE.ui.connShowTok = !STATE.ui.connShowTok; renderSheet(); });
    el.querySelector('#shConnBtn')?.addEventListener('click', () => connectRemote(u?.value, t?.value));
    el.querySelector('#shDiscBtn')?.addEventListener('click', () => { resetToOfflineState(null); showToast('已断开后端连接'); renderAll(); });
    el.querySelector('#shToCliBtn')?.addEventListener('click', () => { STATE.sheet = 'cli'; renderAll(); });
    el.querySelector('#shCmdToggle')?.addEventListener('click', () => { STATE.ui.connCmdsOpen = !STATE.ui.connCmdsOpen; renderSheet(); });
    el.querySelector('#shCopyRemote')?.addEventListener('click', () => copyText(`export TUNELAB_TOKEN="rl-$(openssl rand -hex 8)"\necho "Token: $TUNELAB_TOKEN"\npython -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765`, '已复制云端启动命令'));
    el.querySelector('#shCopySsh')?.addEventListener('click', () => copyText(`ssh -N -L 8765:127.0.0.1:8765 user@your-gpu-host`, '已复制 SSH 隧道命令'));
    el.querySelector('#shCopyWin')?.addEventListener('click', () => copyText(`$env:TUNELAB_TOKEN = "rl-change-me"\npython -m uvicorn workbench.server:app --host 127.0.0.1 --port 8765`, '已复制 Windows 启动命令'));
  } else if (STATE.sheet === 'cli') {
    el.querySelectorAll('[data-cf]').forEach(b => b.addEventListener('click', () => { STATE.cliFocus = b.dataset.cf; renderSheet(); }));
    el.querySelectorAll('[data-sh]').forEach(b => b.addEventListener('click', () => { STATE.cliShell = b.dataset.sh; renderSheet(); }));
    el.querySelector('#shCopyCliBtn')?.addEventListener('click', () => copyText(buildCli(), '已复制运行命令'));
  } else if (STATE.sheet === 'history') {
    el.querySelectorAll('[data-htab]').forEach(b => b.addEventListener('click', () => { STATE.ui.historyTab = b.dataset.htab; renderSheet(); }));
    el.querySelectorAll('[data-preset]').forEach(b => b.addEventListener('click', () => {
      const p = ARCHIVED_PRESETS.find(x => x.id === b.dataset.preset);
      if (p) { Object.assign(STATE.config, JSON.parse(JSON.stringify(p.patch))); showToast(`已应用方案：${p.name}`); closeSheet(); renderAll(); }
    }));
    el.querySelectorAll('[data-use-ad]').forEach(b => b.addEventListener('click', () => {
      STATE.config.sft_adapter = b.dataset.useAd;
      STATE.config.eval_adapter = b.dataset.useAd;
      showToast(`已选用权重：${b.dataset.useAd}`);
      closeSheet(); renderAll();
    }));
    el.querySelector('#shGoBench')?.addEventListener('click', () => { STATE.stage = '05'; STATE.ui.s5Tab = 'benchmark'; closeSheet(); renderAll(); });
    el.querySelector('#shHistClose')?.addEventListener('click', closeSheet);
    el.querySelector('#shHistToConn')?.addEventListener('click', () => { STATE.sheet = 'connect'; renderAll(); });
  } else if (STATE.sheet === 'theory') {
    el.querySelector('#shGpuPick')?.addEventListener('change', e => { STATE.vramTierId = e.target.value; renderAll(); });
  } else if (STATE.sheet === 'env_check') {
    el.querySelector('#ctrl-audit_sft')?.addEventListener('change', e => { STATE.config.audit_sft = e.target.checked; });
    el.querySelector('#ctrl-cuda_generate')?.addEventListener('change', e => { STATE.config.cuda_generate = e.target.checked; });
    el.querySelector('#ctrl-simulator')?.addEventListener('change', e => { STATE.config.simulator = e.target.checked; });
    el.querySelector('#shPrepEnvBtn')?.addEventListener('click', () => launchBackendJob('prepare-env'));
    el.querySelector('#shRunCheckBtn')?.addEventListener('click', () => launchBackendJob('check'));
  } else if (STATE.sheet === 'runtime_paths') {
    el.querySelectorAll('[data-pick-model]').forEach(b => b.addEventListener('click', () => { STATE.config.model_path = b.dataset.pickModel; renderSheet(); renderMain(); }));
    el.querySelector('#sh-model_path')?.addEventListener('input', e => { STATE.config.model_path = e.target.value; });
    el.querySelector('#ctrl-tokenizer_backend')?.addEventListener('change', e => { STATE.config.tokenizer_backend = e.target.value; });
    el.querySelector('#ctrl-trl_source')?.addEventListener('input', e => { STATE.config.trl_source = e.target.value; });
  } else if (STATE.sheet === 'sft_advanced') {
    const bind = (id, key, fn) => el.querySelector(`#${id}`)?.addEventListener('change', e => { STATE.config[key] = fn(e.target.value); renderSidebar(); renderActionBar(); });
    bind('ctrl-sft_warmup_ratio', 'sft_warmup_ratio', v => clamp(parseFloat(v) || 0, 0, 0.99));
    bind('ctrl-sft_weight_decay', 'sft_weight_decay', v => Math.max(0, parseFloat(v) || 0));
    bind('ctrl-sft_max_grad_norm', 'sft_max_grad_norm', v => clamp(parseFloat(v) || 1, 0.1, 10));
    bind('ctrl-sft_max_steps', 'sft_max_steps', v => v.trim());
    bind('ctrl-sft_save_steps', 'sft_save_steps', v => Math.max(1, parseInt(v, 10) || 50));
    bind('ctrl-seed', 'seed', v => parseInt(v, 10) || 42);
    bind('ctrl-sft_output', 'sft_output', v => v.trim());
    bind('ctrl-sft_resume_from_checkpoint', 'sft_resume_from_checkpoint', v => v.trim());
    bind('ctrl-sft_swanlab_mode', 'sft_swanlab_mode', v => v);
    bind('ctrl-sft_swanlab_project', 'sft_swanlab_project', v => v.trim());
    bind('ctrl-sft_run_name', 'sft_run_name', v => v.trim());
  } else if (STATE.sheet === 'grpo_advanced') {
    const bind = (id, key, fn) => el.querySelector(`#${id}`)?.addEventListener('change', e => { STATE.config[key] = fn(e.target.value); renderSidebar(); renderActionBar(); });
    bind('ctrl-grpo_epochs', 'grpo_epochs', v => clamp(parseFloat(v) || 1, 0.1, 20));
    bind('ctrl-grpo_warmup_ratio', 'grpo_warmup_ratio', v => clamp(parseFloat(v) || 0, 0, 0.99));
    bind('ctrl-grpo_weight_decay', 'grpo_weight_decay', v => Math.max(0, parseFloat(v) || 0));
    bind('ctrl-grpo_max_grad_norm', 'grpo_max_grad_norm', v => clamp(parseFloat(v) || 1, 0.1, 10));
    bind('ctrl-grpo_save_steps', 'grpo_save_steps', v => Math.max(1, parseInt(v, 10) || 10));
    bind('ctrl-seed', 'seed', v => parseInt(v, 10) || 42);
    bind('ctrl-grpo_output', 'grpo_output', v => v.trim());
    bind('ctrl-grpo_resume_from_checkpoint', 'grpo_resume_from_checkpoint', v => v.trim());
    bind('ctrl-grpo_swanlab_mode', 'grpo_swanlab_mode', v => v);
    bind('ctrl-grpo_swanlab_project', 'grpo_swanlab_project', v => v.trim());
    bind('ctrl-grpo_run_name', 'grpo_run_name', v => v.trim());
  } else if (STATE.sheet === 'run_eval') {
    el.querySelectorAll('[data-eval-split]').forEach(b => b.addEventListener('click', () => { STATE.config.eval_split = b.dataset.evalSplit; renderSheet(); }));
    el.querySelector('#ctrl-eval_adapter')?.addEventListener('input', e => { STATE.config.eval_adapter = e.target.value; });
    el.querySelectorAll('[data-ev-ad]').forEach(b => b.addEventListener('click', () => { STATE.config.eval_adapter = b.dataset.evAd; renderSheet(); }));
    el.querySelector('#ctrl-eval_do_sample')?.addEventListener('change', e => { STATE.config.eval_do_sample = e.target.checked; });
    el.querySelector('#ctrl-eval_temperature')?.addEventListener('change', e => { STATE.config.eval_temperature = clamp(parseFloat(e.target.value) || 0.9, 0.1, 2.0); });
    el.querySelector('#ctrl-eval_limit')?.addEventListener('input', e => { STATE.config.eval_limit = e.target.value.trim(); });
    el.querySelector('#ctrl-eval_output')?.addEventListener('input', e => { STATE.config.eval_output = e.target.value.trim(); });
    el.querySelector('#shLaunchEvalBtn')?.addEventListener('click', () => launchBackendJob('evaluate'));
  } else if (STATE.sheet === 'import_eval') {
    const fileInput = el.querySelector('#evalFileInput');
    el.querySelector('#pickJsonBtn')?.addEventListener('click', () => fileInput?.click());
    fileInput?.addEventListener('change', e => {
      const f = e.target.files?.[0];
      if (!f) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const obj = JSON.parse(String(reader.result || ''));
          const parsed = normalizeEvalObject(obj, f.name, 'imported');
          if (!parsed) { STATE.ui.importError = '未识别到 tasks / strict_successes 字段，请导入 run.py evaluate --output 导出的 JSON'; renderSheet(); return; }
          STATE.ui.importError = '';
          STATE.live.customEval = parsed;
          STATE.ui.s5BenchSource = 'custom';
          closeSheet();
          showToast(`已导入评测文件：${f.name}`);
          renderAll();
        } catch {
          STATE.ui.importError = 'JSON 语法解析失败，请检查文件格式';
          renderSheet();
        }
      };
      reader.readAsText(f);
    });
    el.querySelectorAll('[data-load-ev]').forEach(b => b.addEventListener('click', async () => {
      try {
        const raw = await TRANSPORT.request(`/api/evaluations/${encodeURIComponent(b.dataset.loadEv)}`);
        const parsed = normalizeEvalObject(raw, b.dataset.loadEv.replace(/__/g, '/'), 'live');
        if (parsed) {
          STATE.live.customEval = parsed;
          STATE.ui.s5BenchSource = 'custom';
          closeSheet();
          showToast('已加载后端评测结果');
          renderAll();
        }
      } catch (err) { showToast(`加载失败：${err.message}`); }
    }));
    el.querySelector('#clearImportBtn')?.addEventListener('click', () => {
      STATE.live.customEval = null; STATE.ui.s5BenchSource = 'archived'; closeSheet(); showToast('已切回顾档 4 组对照'); renderAll();
    });
  } else if (STATE.sheet === 'telemetry_detail') {
    el.querySelector('#shTeleToMon')?.addEventListener('click', () => { STATE.stage = '05'; STATE.ui.s5Tab = 'monitor'; closeSheet(); renderAll(); });
    el.querySelector('#shTeleToConn')?.addEventListener('click', () => { STATE.sheet = 'connect'; renderAll(); });
    el.querySelector('#shTeleToCmp')?.addEventListener('click', () => { STATE.stage = '05'; STATE.ui.s5Tab = 'compare'; closeSheet(); renderAll(); });
  } else if (STATE.sheet === 'compare_manage') {
    el.querySelectorAll('[data-mgr-toggle]').forEach(b => b.addEventListener('click', () => {
      const id = b.dataset.mgrToggle;
      if (STATE.ui.compareIds.includes(id)) {
        if (STATE.ui.compareIds.length > 1) STATE.ui.compareIds = STATE.ui.compareIds.filter(x => x !== id);
        else showToast('至少保留 1 组对照方案');
      } else {
        if (STATE.ui.compareIds.length >= 4) { showToast('最多同时横向对比 4 组方案'); return; }
        STATE.ui.compareIds = [...STATE.ui.compareIds, id];
      }
      renderSheet();
      renderMain();
    }));
    el.querySelectorAll('[data-mgr-edit]').forEach(b => b.addEventListener('click', () => {
      STATE.ui.compareFocusId = b.dataset.mgrEdit;
      STATE.ui.expConfirmDelete = false;
      STATE.sheet = 'exp_detail';
      renderSheet();
    }));
  } else if (STATE.sheet === 'exp_detail') {
    const exp = (STATE.live.experiments || []).find(e => e.run_id === STATE.ui.compareFocusId) || (STATE.live.experiments || [])[0];
    el.querySelector('#shSaveExpBtn')?.addEventListener('click', async () => {
      if (!exp || exp.source === 'archived') return;
      const name = el.querySelector('#shExpName')?.value?.trim() || exp.name;
      const note = el.querySelector('#shExpNote')?.value ?? '';
      try {
        const updated = await TRANSPORT.request(`/api/experiments/${encodeURIComponent(exp.run_id)}`, { method: 'PATCH', body: { name, note } });
        const idx = STATE.live.experiments.findIndex(x => x.run_id === exp.run_id);
        if (idx >= 0) STATE.live.experiments[idx] = updated;
        showToast('运行名称与改进备注已保存');
        closeSheet();
        renderAll();
      } catch (err) { showToast(`保存失败：${err.message}`); }
    });
    el.querySelector('#shApplyExpBtn')?.addEventListener('click', () => {
      if (!exp?.config) return;
      const cfg = exp.config;
      if (cfg.model_id) STATE.config.model_id = cfg.model_id;
      if (cfg.model_path) STATE.config.model_path = cfg.model_path;
      if (cfg.context_tokens) STATE.config.context_tokens = Number(cfg.context_tokens);
      if (cfg.observation_tokens) STATE.config.observation_tokens = Number(cfg.observation_tokens);
      if (cfg.turn_tokens) STATE.config.turn_tokens = Number(cfg.turn_tokens);
      if (cfg.max_turns) STATE.config.max_turns = Number(cfg.max_turns);
      if (cfg.lora_rank) STATE.config.lora_rank = Number(cfg.lora_rank);
      if (cfg.lora_alpha) STATE.config.lora_alpha = Number(cfg.lora_alpha);
      if (exp.command === 'sft') {
        if (cfg.learning_rate) STATE.config.sft_learning_rate = Number(cfg.learning_rate);
        if (cfg.epochs) STATE.config.sft_epochs = Number(cfg.epochs);
        if (cfg.batch_size) STATE.config.sft_batch_size = Number(cfg.batch_size);
        if (cfg.gradient_accumulation_steps) STATE.config.sft_gradient_accumulation_steps = Number(cfg.gradient_accumulation_steps);
        if (cfg.lr_scheduler_type) STATE.config.sft_lr_scheduler_type = cfg.lr_scheduler_type;
      } else if (exp.command === 'grpo') {
        if (cfg.learning_rate) STATE.config.grpo_learning_rate = Number(cfg.learning_rate);
        if (cfg.num_generations) STATE.config.num_generations = Number(cfg.num_generations);
        if (cfg.temperature) STATE.config.grpo_temperature = Number(cfg.temperature);
        if (cfg.beta !== undefined) STATE.config.beta = Number(cfg.beta);
        if (cfg.epsilon !== undefined) STATE.config.epsilon = Number(cfg.epsilon);
        if (cfg.max_steps) STATE.config.grpo_max_steps = String(cfg.max_steps);
        if (cfg.batch_size) STATE.config.grpo_batch_size = Number(cfg.batch_size);
        if (cfg.gradient_accumulation_steps) STATE.config.grpo_gradient_accumulation_steps = Number(cfg.gradient_accumulation_steps);
        if (cfg.sft_adapter) STATE.config.sft_adapter = cfg.sft_adapter;
      }
      showToast(`已将「${exp.name}」参数回填到工作台`);
      closeSheet();
      renderAll();
    });
    el.querySelector('#shDelExpBtn')?.addEventListener('click', () => { STATE.ui.expConfirmDelete = true; renderSheet(); });
    el.querySelector('#shCancelDelBtn')?.addEventListener('click', () => { STATE.ui.expConfirmDelete = false; renderSheet(); });
    el.querySelector('#shConfirmDelBtn')?.addEventListener('click', async () => {
      if (!exp || exp.source === 'archived') return;
      try {
        await TRANSPORT.request(`/api/experiments/${encodeURIComponent(exp.run_id)}`, { method: 'DELETE' });
        STATE.live.experiments = STATE.live.experiments.filter(x => x.run_id !== exp.run_id);
        STATE.ui.compareIds = STATE.ui.compareIds.filter(id => id !== exp.run_id);
        STATE.ui.expConfirmDelete = false;
        showToast(`已删除运行：${exp.name}`);
        closeSheet();
        renderAll();
      } catch (err) { showToast(`删除失败：${err.message}`); }
    });
  }
}

// ==================== Step 01: 数据与掩码 ====================
function renderStep01(root) {
  const c = STATE.config, sp = STATE.data.splits, st = STATE.data.sft_token_stats;
  const sample = STATE.data.sft_samples[STATE.ui.s1SampleIdx] || STATE.data.sft_samples[0];
  const maskMode = STATE.ui.s1MaskMode;

  let running = 290, winIdx = 1;
  const turns = sample.turns.map((t, i) => {
    let split = false;
    if (running + t.action_tokens > c.context_tokens) {
      winIdx += 1; split = true;
      running = 290 + (i > 0 ? sample.turns[i - 1].action_tokens + Math.min(c.observation_tokens, sample.turns[i - 1].obs_tokens) : 0);
    }
    running += t.action_tokens;
    const obsEff = i === sample.turns.length - 1 ? 0 : Math.min(c.observation_tokens, t.obs_tokens);
    if (obsEff > 0) {
      if (running + obsEff + c.turn_tokens <= c.context_tokens) running += obsEff;
      else { winIdx += 1; running = 290 + t.action_tokens + obsEff; }
    }
    return { ...t, obsEff, split, winIdx };
  });

  const sw = 420, sh = 126, pl = 8, pr = 8, pt = 14, pb = 22, pw = sw - pl - pr, ph = sh - pt - pb;
  const maxB = Math.max(1, ...st.buckets);
  const cutX = pl + (Math.min(c.context_tokens, 10240) / 10240) * pw;
  const bars = st.buckets.map((cnt, i) => {
    if (!cnt) return '';
    const x = pl + ((i * st.bucket_step + st.bucket_step / 2) / 10240) * pw - 6;
    const bh = Math.max(4, (cnt / maxB) * ph);
    const isCut = (i + 1) * st.bucket_step > c.context_tokens;
    return `<rect class="hist-bar" data-bi="${i}" x="${x.toFixed(1)}" y="${(pt + ph - bh).toFixed(1)}" width="12" height="${bh.toFixed(1)}" rx="3" fill="${isCut ? 'url(#h1)' : 'var(--accent)'}" opacity="${isCut ? '0.9' : '0.82'}" style="cursor:pointer;"/>`;
  }).join('');
  const shown = STATE.ui.s1OpenAllTurns ? turns : turns.slice(0, 3);

  root.innerHTML = `
    <div class="view-head">
      <div class="view-title-group">
        <h1 class="view-title">数据与掩码</h1>
        <span class="txt-meta subtle">五份严格防泄露切分 · 2,250 题零重叠</span>
      </div>
      <div class="view-tools">
        <div class="seg-group" role="tablist">
          <button class="seg-btn ${maskMode === 'sft' ? 'active' : ''}" data-mask="sft" type="button">动作掩码 (SFT)</button>
          <button class="seg-btn ${maskMode === 'grpo' ? 'active' : ''}" data-mask="grpo" type="button">环境掩码 (GRPO)</button>
        </div>
        <button class="tool-btn" id="s1EnvBtn" type="button">${ICON.shield} 环境自检与索引</button>
      </div>
    </div>

    <div class="grid-3 tnum">
      <div class="kpi-card">
        <span class="txt-meta subtle">SFT 训练集</span>
        <div class="kpi-val-row"><span class="txt-display">${sp.sft_train}</span><span class="txt-meta muted">验证集 ${sp.sft_val}</span></div>
      </div>
      <div class="kpi-card">
        <span class="txt-meta subtle">GRPO 交互训练集</span>
        <div class="kpi-val-row"><span class="txt-display">${sp.grpo_train.toLocaleString()}</span><span class="txt-meta muted">验证集 ${sp.grpo_val}</span></div>
      </div>
      <div class="kpi-card">
        <span class="txt-meta subtle">Final-200 独立测试集</span>
        <div class="kpi-val-row"><span class="txt-display txt-accent">${sp.eval_final200}</span><span class="txt-meta muted">零泄露校验</span></div>
      </div>
    </div>

    <div class="grid-2">
      <section class="vis-card">
        <div class="card-head">
          <h2 class="card-title">教师轨迹与长度分布</h2>
          <span class="label-with-help txt-meta mono subtle">上限 ${c.context_tokens} ${helpBtn('ctx_cap')}</span>
        </div>

        <div class="choice-list">
          ${STATE.data.sft_samples.map((s, idx) => `
            <button class="row-option ${STATE.ui.s1SampleIdx === idx ? 'active' : ''}" data-sample="${idx}" type="button">
              <div class="row-option-main">
                <span>${SAMPLE_TITLES[s.task_id] || `Task #${s.task_id}`}</span>
                <span class="txt-meta subtle">${esc(s.instruction.replace(/^Instruction:\s*/, '').slice(0, 30))}…</span>
              </div>
              <span class="row-option-right txt-meta mono">${STATE.ui.s1SampleIdx === idx ? ICON.check : ''} ${s.turns_count} 轮</span>
            </button>
          `).join('')}
        </div>

        <div class="chart-box" id="s1HistBox">
          <div class="chart-tooltip"></div>
          <div class="chart-legend" style="margin-bottom:8px;">
            <span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>单窗完整覆盖 (${sp.sft_train - st.over_8192} 条)</span>
            <span class="legend-item"><span class="legend-dot" style="background:var(--warn-text)"></span>滑窗切分 (${st.over_8192} 条)</span>
          </div>
          <svg viewBox="0 0 ${sw} ${sh}" style="width:100%;height:auto;display:block;">
            <defs>
              <pattern id="h1" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <line x1="0" y1="0" x2="0" y2="6" stroke="var(--warn-text)" stroke-width="2" stroke-opacity="0.72"/>
              </pattern>
            </defs>
            ${cutX < sw - pr ? `<rect x="${cutX.toFixed(1)}" y="${pt}" width="${(sw - pr - cutX).toFixed(1)}" height="${ph}" fill="url(#h1)" opacity="0.2" rx="4"/>` : ''}
            <line x1="${pl}" y1="${pt + ph}" x2="${sw - pr}" y2="${pt + ph}" stroke="var(--divider-strong)" stroke-width="1"/>
            ${bars}
            <line x1="${cutX.toFixed(1)}" y1="${pt - 4}" x2="${cutX.toFixed(1)}" y2="${pt + ph}" stroke="var(--accent)" stroke-width="1.5" stroke-dasharray="3 3"/>
            ${[0, 4096, 8192, 10240].map(t => `<text x="${(pl + (t / 10240) * pw).toFixed(1)}" y="${sh - 4}" fill="var(--text-3)" font-size="12" text-anchor="${t === 0 ? 'start' : (t === 10240 ? 'end' : 'middle')}" font-family="var(--font-mono)">${t === 10240 ? '10K+' : t}</text>`).join('')}
          </svg>
        </div>
      </section>

      <section class="vis-card">
        <div class="card-head">
          <span class="label-with-help">
            <h2 class="card-title">${maskMode === 'sft' ? '动作掩码 (SFT)' : '环境掩码 (GRPO)'}</h2>
            ${helpBtn(maskMode === 'sft' ? 'sft_mask' : 'grpo_mask')}
          </span>
          <div class="card-tools">
            <span class="txt-meta mono subtle">${winIdx} 窗口 · ${turns.length} 轮</span>
            <button class="icon-btn" id="s1ObsSheetBtn" type="button" title="查看 Observation v2 投影原文" aria-label="查看观察投影原文">${ICON.fileText}</button>
          </div>
        </div>

        <div class="mask-list">
          <div class="mask-item">
            <div class="mask-head"><span class="txt-meta muted">用户指令输入</span><span class="txt-meta mono subtle">${maskMode === 'sft' ? 'label = -100' : 'prompt'}</span></div>
            <div class="txt-meta">${esc(sample.instruction.replace(/^Instruction:\s*/, '').slice(0, 68))}</div>
          </div>

          ${shown.map(t => `
            ${t.split ? `<div class="mask-item is-cut"><span class="txt-meta txt-warn">超出上下文预算，切入第 ${t.winIdx} 滑动窗口（前文仅作只读上下文）</span></div>` : ''}
            <div class="mask-item is-on">
              <div class="mask-head">
                <span class="txt-meta txt-accent">Turn ${t.turn} · ${esc(t.name)}</span>
                <span class="txt-meta mono txt-accent">${maskMode === 'sft' ? '参与 Loss 计算' : 'env_mask = 1'}</span>
              </div>
              <pre class="code-snippet">${esc(JSON.stringify(t.arguments))}</pre>
            </div>
            ${t.obsEff > 0 ? `
              <div class="mask-item">
                <div class="mask-head">
                  <span class="txt-meta muted">环境观察返回 (Observation v2)</span>
                  <span class="txt-meta mono subtle">${maskMode === 'sft' ? 'label = -100' : 'env_mask = 0'} · ${t.obsEff} tok</span>
                </div>
              </div>
            ` : ''}
          `).join('')}
        </div>

        ${turns.length > 3 ? `
          <button class="disclosure-toggle" id="s1AllTurnsToggle" type="button">
            <span>${STATE.ui.s1OpenAllTurns ? '收起其余轮次' : `展开全部 ${turns.length} 轮交互`}</span>
            <span>${STATE.ui.s1OpenAllTurns ? '收起' : '展开'}</span>
          </button>
        ` : ''}
      </section>
    </div>
  `;

  root.querySelectorAll('[data-mask]').forEach(b => b.addEventListener('click', () => { STATE.ui.s1MaskMode = b.dataset.mask; renderMain(); }));
  root.querySelector('#s1EnvBtn')?.addEventListener('click', e => openSheet('env_check', e.currentTarget));
  root.querySelector('#s1ObsSheetBtn')?.addEventListener('click', e => openSheet('obs_viewer', e.currentTarget, { forceOpen: true, payload: { title: `${SAMPLE_TITLES[sample.task_id]} · Turn 1 观察投影`, content: sample.turns[0].obs_preview } }));
  root.querySelectorAll('[data-sample]').forEach(b => b.addEventListener('click', () => { STATE.ui.s1SampleIdx = +b.dataset.sample; STATE.ui.s1OpenAllTurns = false; renderMain(); }));
  root.querySelector('#s1AllTurnsToggle')?.addEventListener('click', () => { STATE.ui.s1OpenAllTurns = !STATE.ui.s1OpenAllTurns; renderMain(); });

  const hBox = root.querySelector('#s1HistBox');
  const hTip = hBox?.querySelector('.chart-tooltip');
  hBox?.querySelectorAll('.hist-bar').forEach(bar => {
    const i = +bar.dataset.bi;
    bar.addEventListener('mousemove', e => {
      const r = hBox.getBoundingClientRect();
      hTip.innerHTML = `${i * st.bucket_step}–${(i + 1) * st.bucket_step} tok · ${st.buckets[i]} 条轨迹`;
      hTip.classList.add('show');
      const tw = hTip.offsetWidth || 140;
      hTip.style.left = `${clamp(e.clientX - r.left - tw / 2, 8, Math.max(8, r.width - tw - 8))}px`;
      hTip.style.top = `${Math.max(4, e.clientY - r.top - 42)}px`;
    });
    bar.addEventListener('mouseleave', () => hTip.classList.remove('show'));
  });
}

// ==================== Step 02: 模型与显存 ====================
function renderStep02(root) {
  const c = STATE.config, spec = getSpec(), est = estimateVram('grpo'), budget = getVramBudget();
  const promptPct = (320 / c.context_tokens) * 100;
  const obsPct = (Math.min(c.context_tokens - 600, c.observation_tokens * 5) / c.context_tokens) * 100;
  const actPct = (Math.min(c.context_tokens - 320, c.turn_tokens * 8) / c.context_tokens) * 100;

  root.innerHTML = `
    <div class="view-head">
      <div class="view-title-group">
        <h1 class="view-title">模型与显存</h1>
        <span class="txt-meta subtle">单卡 BF16 离线加载 · 严格适配 8K 多轮长上下文</span>
      </div>
      <div class="view-tools">
        <button class="tool-btn" id="s2RuntimeBtn" type="button">${ICON.sliders} 路径与依赖</button>
        <button class="tool-btn" id="s2TheoryBtn" type="button">显存拆解</button>
      </div>
    </div>

    <div class="grid-3 tnum">
      <div class="kpi-card">
        <span class="label-with-help txt-meta subtle">上下文预算 ${helpBtn('ctx_cap')}</span>
        <div class="kpi-val-row"><span class="txt-display">${c.context_tokens.toLocaleString()}</span><span class="txt-meta muted">tokens</span></div>
      </div>
      <div class="kpi-card">
        <span class="txt-meta subtle">最大交互轮数</span>
        <div class="kpi-val-row"><span class="txt-display">${c.max_turns}</span><span class="txt-meta muted">单轮上限 ${c.turn_tokens} tok</span></div>
      </div>
      <div class="kpi-card">
        <span class="txt-meta subtle">${budget.isLiveGpu ? '预估峰值显存' : '预估峰值显存 (离线估算)'}</span>
        <div class="kpi-val-row">
          <span class="txt-display ${est.status === 'oom' ? 'txt-err' : (est.status === 'tight' ? 'txt-warn' : 'txt-accent')}">${est.total_gb.toFixed(1)} GB</span>
          <span class="txt-meta muted">${esc(budget.isLiveGpu ? budget.name : `假设 ${budget.limit_gb} GB 档`)}</span>
        </div>
      </div>
    </div>

    <div class="grid-2">
      <section class="vis-card">
        <div class="card-head">
          <h2 class="card-title">预训练底座选择</h2>
          <span class="txt-meta mono subtle">BF16 · SDPA</span>
        </div>

        <div class="choice-list">
          ${Object.values(ADAPTER.MODEL_SPECS).map(m => {
            const active = c.model_id === m.id;
            const mEst = estimateVramForModel(m.id);
            const pct = Math.min(100, (mEst.total_gb / budget.limit_gb) * 100);
            return `
              <button class="row-option ${active ? 'active' : ''}" data-model="${m.id}" type="button">
                <div class="row-option-main">
                  <span>${m.label}</span>
                  <div class="progress-track"><div class="progress-fill ${mEst.status !== 'ok' ? mEst.status : ''}" style="width:${pct.toFixed(1)}%"></div></div>
                </div>
                <span class="row-option-right mono">${active ? ICON.check : ''} ${mEst.total_gb.toFixed(1)} GB</span>
              </button>
            `;
          }).join('')}
        </div>

        <div class="field-row">
          <span class="txt-meta muted">本地权重路径 (--model)</span>
          <input class="input mono" id="ctrl-model_path" type="text" value="${esc(c.model_path)}" />
        </div>

        <div class="mask-item">
          <div class="mask-head">
            <span class="label-with-help txt-body">梯度检查点 ${helpBtn('grad_ckpt')}</span>
            <span class="txt-meta txt-accent">后端固定开启</span>
          </div>
          <div class="ckpt-strip" aria-hidden="true">
            ${Array.from({ length: 14 }, (_, i) => `<span class="ckpt-cell ${i % 4 === 0 ? 'kept' : ''}"></span>`).join('')}
          </div>
        </div>
      </section>

      <section class="vis-card">
        <div class="card-head">
          <h2 class="card-title">上下文与多轮预算</h2>
          <span class="label-with-help txt-meta subtle">观察投影 ${helpBtn('obs_proj')}</span>
        </div>

        <div class="split-bar">
          <div class="split-seg" style="width:${promptPct.toFixed(1)}%;background:var(--text-3);opacity:.6;"></div>
          <div class="split-seg" style="width:${obsPct.toFixed(1)}%;background:rgba(99,102,241,0.48);"></div>
          <div class="split-seg" style="width:${actPct.toFixed(1)}%;background:var(--accent);"></div>
        </div>

        <div class="field-row">
          <div class="field-head"><span class="txt-meta muted">上下文上限 (--context-tokens)</span><span class="txt-meta mono">${c.context_tokens}</span></div>
          <div class="slider-wrap"><div class="slider-safe" style="${safeZone(2048, 16384, 6144, 8192)}"></div><input type="range" id="rng-context_tokens" min="2048" max="16384" step="512" value="${c.context_tokens}" /></div>
        </div>
        <div class="field-row">
          <div class="field-head"><span class="txt-meta muted">观察投影上限 (--observation-tokens)</span><span class="txt-meta mono">${c.observation_tokens}</span></div>
          <div class="slider-wrap"><div class="slider-safe" style="${safeZone(256, 2048, 768, 1280)}"></div><input type="range" id="rng-observation_tokens" min="256" max="2048" step="128" value="${c.observation_tokens}" /></div>
        </div>
        <div class="field-row">
          <div class="field-head"><span class="txt-meta muted">单轮生成上限 (--turn-tokens)</span><span class="txt-meta mono">${c.turn_tokens}</span></div>
          <div class="slider-wrap"><div class="slider-safe" style="${safeZone(64, 256, 96, 160)}"></div><input type="range" id="rng-turn_tokens" min="64" max="256" step="32" value="${c.turn_tokens}" /></div>
        </div>
        <div class="field-row">
          <div class="field-head"><span class="txt-meta muted">最大交互轮数 (--max-turns)</span><span class="txt-meta mono">${c.max_turns} 轮</span></div>
          <div class="slider-wrap"><div class="slider-safe" style="${safeZone(8, 64, 24, 36)}"></div><input type="range" id="rng-max_turns" min="8" max="64" step="4" value="${c.max_turns}" /></div>
        </div>

        <div class="card-divider"></div>

        <div class="field-row">
          <div class="field-head"><span class="txt-meta subtle">FP32 全精度基准</span><span class="txt-meta mono subtle">${(spec.params_b * 4).toFixed(2)} GB</span></div>
          <div class="bit-cells">${Array.from({ length: 32 }, () => `<span class="bit-cell fp32"></span>`).join('')}</div>
        </div>
        <div class="field-row">
          <div class="field-head"><span class="txt-meta txt-accent">BF16 运行精度</span><span class="txt-meta mono txt-accent">${spec.weight_bf16_gb.toFixed(2)} GB</span></div>
          <div class="bit-cells">${Array.from({ length: 32 }, (_, i) => `<span class="bit-cell ${i < 16 ? 'bf16' : ''}"></span>`).join('')}</div>
        </div>
      </section>
    </div>
  `;

  root.querySelector('#s2RuntimeBtn')?.addEventListener('click', e => openSheet('runtime_paths', e.currentTarget));
  root.querySelector('#s2TheoryBtn')?.addEventListener('click', e => openSheet('theory', e.currentTarget));
  root.querySelectorAll('[data-model]').forEach(b => b.addEventListener('click', () => {
    const id = b.dataset.model;
    STATE.config.model_id = id;
    if (id !== 'custom') {
      STATE.config.model_path = ADAPTER.MODEL_SPECS[id].path;
      const tag = id === 'qwen3-0.6b' ? '06b' : '17b';
      STATE.config.sft_output = `outputs/sft-${tag}`;
      STATE.config.sft_adapter = `outputs/sft-${tag}/final`;
      STATE.config.grpo_output = `outputs/grpo-${tag}`;
      STATE.config.eval_adapter = `outputs/grpo-${tag}/final`;
      STATE.config.eval_output = `outputs/eval/grpo-${tag}-final.json`;
    }
    renderAll();
  }));
  root.querySelector('#ctrl-model_path')?.addEventListener('input', e => { STATE.config.model_path = e.target.value; });
  root.querySelector('#rng-context_tokens')?.addEventListener('input', e => { STATE.config.context_tokens = +e.target.value; renderAll(); });
  root.querySelector('#rng-observation_tokens')?.addEventListener('input', e => { STATE.config.observation_tokens = +e.target.value; renderAll(); });
  root.querySelector('#rng-turn_tokens')?.addEventListener('input', e => { STATE.config.turn_tokens = +e.target.value; renderAll(); });
  root.querySelector('#rng-max_turns')?.addEventListener('input', e => { STATE.config.max_turns = +e.target.value; renderAll(); });
}

// ==================== Step 03: 监督微调 (SFT) ====================
function renderStep03(root) {
  const c = STATE.config, spec = getSpec(), est = estimateVram('sft');
  const scale = c.lora_alpha / Math.max(1, c.lora_rank);
  const waist = clamp(18 + Math.sqrt(c.lora_rank) * 7.5, 18, 82);
  const lx = 266 - waist / 2, rx = 266 + waist / 2;
  const effBatch = Math.max(1, c.sft_batch_size * c.sft_gradient_accumulation_steps);
  const totalSteps = optInt(c.sft_max_steps) || Math.ceil((STATE.data.splits.sft_train_windows_8k / effBatch) * c.sft_epochs);

  const diagramSvg = `
    <svg viewBox="0 0 420 224" style="width:100%;height:auto;display:block;">
      <path d="M200 14 L200 30 M200 26 L106 26 L106 46 M200 26 L266 26 L266 46" stroke="var(--divider-strong)" stroke-width="1.5" fill="none"/>
      <rect x="42" y="46" width="128" height="104" rx="12" fill="var(--bg-l2)"/>
      <text x="106" y="92" fill="var(--text-1)" font-size="14" font-weight="600" text-anchor="middle">冻结底座</text>
      <text x="106" y="116" fill="var(--text-3)" font-size="12" text-anchor="middle" font-family="var(--font-mono)">${spec.hidden_size} × ${spec.hidden_size}</text>
      <polygon points="214,46 318,46 ${rx.toFixed(1)},92 ${lx.toFixed(1)},92" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="1.5"/>
      <rect x="${lx.toFixed(1)}" y="89" width="${waist.toFixed(1)}" height="14" rx="4" fill="var(--accent)"/>
      <polygon points="${lx.toFixed(1)},103 ${rx.toFixed(1)},103 318,150 214,150" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="1.5"/>
      <text x="332" y="74" fill="var(--text-2)" font-size="12">降维 A</text>
      <text x="332" y="100" fill="var(--accent-text)" font-size="12" font-weight="600" font-family="var(--font-mono)">r = ${c.lora_rank}</text>
      <text x="332" y="134" fill="var(--text-2)" font-size="12">升维 B</text>
      <path d="M106 150 L106 186 L172 186 M266 150 L266 186 L200 186" stroke="var(--accent)" stroke-width="1.5" fill="none"/>
      <circle cx="186" cy="186" r="12" fill="var(--bg-l1)" stroke="var(--accent)" stroke-width="1.5"/>
      <text x="186" y="191" fill="var(--text-1)" font-size="14" font-weight="600" text-anchor="middle">+</text>
      <text x="210" y="216" fill="var(--text-3)" font-size="12" text-anchor="middle" font-family="var(--font-mono)">缩放 ${scale.toFixed(2)}× · 固定注入 q/k/v/o</text>
    </svg>
  `;

  const matrixHtml = `
    <div class="matrix-scroll">
      <div class="matrix-head">
        <span class="txt-meta subtle">层</span>
        ${ALL_MODULES.map(m => `<span class="matrix-col-lbl ${m.fixed ? 'on' : ''}">${m.short}</span>`).join('')}
      </div>
      ${Array.from({ length: spec.num_layers }, (_, l) => `
        <div class="matrix-row">
          <span class="txt-meta mono subtle">L${l}</span>
          ${ALL_MODULES.map(m => `<span class="m-cell ${m.fixed ? 'attn' : ''}"></span>`).join('')}
        </div>
      `).join('')}
    </div>
  `;

  const sp = STATE.data.splits, st = STATE.data.sft_token_stats;
  const trendHtml = `
    <div class="stat-grid-2 tnum">
      <div class="stat-tile"><span class="txt-meta subtle">8K 滑窗训练样本</span><span class="txt-title mono txt-accent">${sp.sft_train_windows_8k} 窗</span></div>
      <div class="stat-tile"><span class="txt-meta subtle">平均轨迹长度</span><span class="txt-title mono">${st.avg_tokens.toLocaleString()} tok</span></div>
      <div class="stat-tile"><span class="txt-meta subtle">1.7B SFT Final-200</span><span class="txt-title mono">40.0% (80/200)</span></div>
      <div class="stat-tile"><span class="txt-meta subtle">0.6B SFT Final-200</span><span class="txt-title mono">34.0% (68/200)</span></div>
    </div>
    <div class="feedback-box">归档实验仅保留冻结评测汇总，未保存逐 step 原始日志；连接 GPU 启动实机 SFT 后，步骤 05「实时监控」与「实验对照」将实时绘制真实 Chunked NLL Loss 曲线。</div>
  `;

  root.innerHTML = `
    <div class="view-head">
      <div class="view-title-group">
        <h1 class="view-title">阶段一 · 监督微调 (SFT)</h1>
        <span class="txt-meta subtle">动作掩码 LoRA 行为冷启动，收敛工具调用协议</span>
      </div>
      <div class="view-tools">
        <button class="tool-btn" id="s3AdvBtn" type="button">${ICON.sliders} 高级优化器参数</button>
      </div>
    </div>

    <div class="grid-3 tnum">
      <div class="kpi-card">
        <span class="label-with-help txt-meta subtle">LoRA 可训练参数 ${helpBtn('lora_r')}</span>
        <div class="kpi-val-row"><span class="txt-display txt-accent">${(est.lora.trainable_params / 1e6).toFixed(2)}M</span><span class="txt-meta muted">占比 ${est.lora.ratio_pct}%</span></div>
      </div>
      <div class="kpi-card">
        <span class="txt-meta subtle">预计优化步数</span>
        <div class="kpi-val-row"><span class="txt-display">${totalSteps}</span><span class="txt-meta muted">等效批大小 ${effBatch}</span></div>
      </div>
      <div class="kpi-card">
        <span class="txt-meta subtle">产出 Adapter 体积</span>
        <div class="kpi-val-row"><span class="txt-display">${est.lora.ckpt_mb} MB</span><span class="txt-meta muted">直挂 GRPO 续训</span></div>
      </div>
    </div>

    <div class="grid-2">
      <section class="vis-card">
        <div class="card-head">
          <h2 class="card-title">高频调参面板</h2>
          <span class="txt-meta mono subtle">注入模块 q/k/v/o 固定</span>
        </div>

        <div class="field-row">
          <div class="field-head"><span class="txt-meta muted">LoRA 秩 (r)</span><input class="num-input mono" id="num-lora_rank" type="number" min="2" max="64" step="2" value="${c.lora_rank}" /></div>
          <div class="slider-wrap"><div class="slider-safe" style="${safeZone(2, 64, 8, 16)}"></div><input type="range" id="rng-lora_rank" min="2" max="64" step="2" value="${c.lora_rank}" /></div>
        </div>

        <div class="field-row">
          <div class="field-head">
            <span class="txt-meta muted">LoRA 缩放 (α)</span>
            <div class="field-controls">
              <button class="icon-btn ${STATE.alphaLocked ? 'active' : ''}" id="s3Lock" type="button" title="锁定 α = 2×r" aria-label="锁定缩放比例">${STATE.alphaLocked ? ICON.link : ICON.unlock}</button>
              <input class="num-input mono" id="num-lora_alpha" type="number" min="2" max="128" step="2" value="${c.lora_alpha}" />
            </div>
          </div>
          <div class="slider-wrap"><div class="slider-safe" style="${safeZone(2, 128, c.lora_rank, Math.min(128, c.lora_rank * 2))}"></div><input type="range" id="rng-lora_alpha" min="2" max="128" step="2" value="${Math.min(128, c.lora_alpha)}" /></div>
        </div>

        <div class="field-row">
          <div class="field-head"><span class="txt-meta muted">学习率 (Learning Rate)</span><input class="num-input mono" id="num-sft_learning_rate" type="text" value="${fmtLr(c.sft_learning_rate)}" /></div>
          <div class="slider-wrap"><div class="slider-safe" style="${safeZone(0, 1000, lrToSlider(5e-5), lrToSlider(2e-4))}"></div><input type="range" id="rng-sft_learning_rate" min="0" max="1000" value="${lrToSlider(c.sft_learning_rate)}" /></div>
        </div>

        <div class="field-row">
          <div class="field-head"><span class="txt-meta muted">训练轮数 (Epochs)</span><span class="txt-meta mono">${c.sft_epochs}</span></div>
          <div class="slider-wrap"><div class="slider-safe" style="${safeZone(1, 6, 1, 3)}"></div><input type="range" id="rng-sft_epochs" min="1" max="6" step="1" value="${c.sft_epochs}" /></div>
        </div>

        <div class="stat-grid-2">
          <div class="field-row"><span class="txt-meta muted">微批大小 (Batch Size)</span><input class="input mono" id="ctrl-sft_batch_size" type="number" min="1" max="8" value="${c.sft_batch_size}" /></div>
          <div class="field-row"><span class="txt-meta muted">梯度累积步数</span><input class="input mono" id="ctrl-sft_gradient_accumulation_steps" type="number" min="1" max="32" value="${c.sft_gradient_accumulation_steps}" /></div>
        </div>

        <div class="field-row">
          <span class="txt-meta muted">学习率调度策略</span>
          <div class="seg-group" style="width:100%;">
            ${['linear', 'cosine', 'constant'].map(s => `<button class="seg-btn ${c.sft_lr_scheduler_type === s ? 'active' : ''}" style="flex:1;" data-sft-sched="${s}" type="button">${s}</button>`).join('')}
          </div>
        </div>

        <label class="row-switch">
          <span>每轮结束后在 200 条验证集评估 (--validate)</span>
          <input type="checkbox" id="ctrl-validate_each_epoch" ${c.validate_each_epoch ? 'checked' : ''} />
        </label>
      </section>

      <section class="vis-card">
        <div class="card-head">
          <h2 class="card-title">${STATE.ui.s3View === 'diagram' ? '单层低秩注入结构' : (STATE.ui.s3View === 'matrix' ? '28 层固定注入矩阵' : '归档 SFT 汇总')}</h2>
          <div class="seg-group">
            <button class="seg-btn ${STATE.ui.s3View === 'diagram' ? 'active' : ''}" data-s3v="diagram" type="button">结构</button>
            <button class="seg-btn ${STATE.ui.s3View === 'matrix' ? 'active' : ''}" data-s3v="matrix" type="button">矩阵</button>
            <button class="seg-btn ${STATE.ui.s3View === 'trend' ? 'active' : ''}" data-s3v="trend" type="button">归档汇总</button>
          </div>
        </div>
        ${STATE.ui.s3View === 'diagram' ? diagramSvg : (STATE.ui.s3View === 'matrix' ? matrixHtml : trendHtml)}
      </section>
    </div>
  `;

  root.querySelector('#s3AdvBtn')?.addEventListener('click', e => openSheet('sft_advanced', e.currentTarget));
  const setR = v => { STATE.config.lora_rank = clamp(parseInt(v, 10) || 8, 2, 64); if (STATE.alphaLocked) STATE.config.lora_alpha = STATE.config.lora_rank * 2; renderAll(); };
  const setA = v => { STATE.config.lora_alpha = clamp(parseInt(v, 10) || 16, 2, 128); STATE.alphaLocked = STATE.config.lora_alpha === STATE.config.lora_rank * 2; renderAll(); };
  root.querySelector('#num-lora_rank')?.addEventListener('change', e => setR(e.target.value));
  root.querySelector('#rng-lora_rank')?.addEventListener('input', e => setR(e.target.value));
  root.querySelector('#num-lora_alpha')?.addEventListener('change', e => setA(e.target.value));
  root.querySelector('#rng-lora_alpha')?.addEventListener('input', e => setA(e.target.value));
  root.querySelector('#s3Lock')?.addEventListener('click', () => { STATE.alphaLocked = !STATE.alphaLocked; if (STATE.alphaLocked) STATE.config.lora_alpha = STATE.config.lora_rank * 2; renderAll(); });
  root.querySelector('#num-sft_learning_rate')?.addEventListener('change', e => { const v = Number(e.target.value); if (v > 0) STATE.config.sft_learning_rate = clamp(v, 1e-6, 1e-3); renderAll(); });
  root.querySelector('#rng-sft_learning_rate')?.addEventListener('input', e => { STATE.config.sft_learning_rate = sliderToLr(e.target.value); renderAll(); });
  root.querySelector('#rng-sft_epochs')?.addEventListener('input', e => { STATE.config.sft_epochs = +e.target.value; renderAll(); });
  root.querySelector('#ctrl-sft_batch_size')?.addEventListener('change', e => { STATE.config.sft_batch_size = clamp(parseInt(e.target.value, 10) || 1, 1, 8); renderAll(); });
  root.querySelector('#ctrl-sft_gradient_accumulation_steps')?.addEventListener('change', e => { STATE.config.sft_gradient_accumulation_steps = clamp(parseInt(e.target.value, 10) || 8, 1, 32); renderAll(); });
  root.querySelectorAll('[data-sft-sched]').forEach(b => b.addEventListener('click', () => { STATE.config.sft_lr_scheduler_type = b.dataset.sftSched; renderMain(); }));
  root.querySelector('#ctrl-validate_each_epoch')?.addEventListener('change', e => { STATE.config.validate_each_epoch = e.target.checked; });
  root.querySelectorAll('[data-s3v]').forEach(b => b.addEventListener('click', () => { STATE.ui.s3View = b.dataset.s3v; renderMain(); }));
}

// ==================== Step 04: 在线强化 (GRPO) ====================
function renderStep04(root) {
  const c = STATE.config;
  const errs = grpoErrors();
  const adapters = STATE.conn.localAdapters || [];

  const trendPanel = `
    <div class="stat-grid-2 tnum">
      <div class="stat-tile"><span class="txt-meta subtle">1.7B 严格成功率</span><span class="txt-title mono txt-accent">40.0% → 48.5%</span></div>
      <div class="stat-tile"><span class="txt-meta subtle">精确 McNemar 检验</span><span class="txt-title mono">p = 0.0033</span></div>
      <div class="stat-tile"><span class="label-with-help txt-meta subtle">零方差组比例 ${helpBtn('zero_var')}</span><span class="txt-body mono">8.8% (250 步)</span></div>
      <div class="stat-tile"><span class="label-with-help txt-meta subtle">策略熵 ${helpBtn('entropy')}</span><span class="txt-body mono txt-accent">0.082 → 0.099</span></div>
      <div class="stat-tile"><span class="txt-meta subtle">成功轨迹平均轮数</span><span class="txt-body mono">7.71 → 7.04 轮</span></div>
      <div class="stat-tile"><span class="txt-meta subtle">平均奖励增益 (95% CI)</span><span class="txt-body mono">+0.143 [+0.057, +0.229]</span></div>
    </div>
    <div class="feedback-box">以上为仓库 Final-200 真实归档实测统计。连接 GPU 启动 GRPO 后，步骤 05「实时监控」将通过 SSE 实时绘制逐 step 奖励、策略熵与生成长度曲线。</div>
  `;

  root.innerHTML = `
    <div class="view-head">
      <div class="view-title-group">
        <h1 class="view-title">阶段二 · 在线强化 (GRPO)</h1>
        <span class="txt-meta subtle">进程内 ShopSimulator v2.1 多轮交互采样 + Reward v3 策略优化</span>
      </div>
      <div class="view-tools">
        <button class="tool-btn" id="s4AdvBtn" type="button">${ICON.sliders} 高级优化器参数</button>
      </div>
    </div>

    <div id="s4ErrBanner">
      ${errs.length ? `
        <div class="mask-item is-err" role="alert">
          <div class="mask-head"><span class="txt-body txt-err">启动前需满足 GRPO 参数约束</span><span class="status-tag err">已拦截</span></div>
          ${errs.map(e => `<div class="txt-meta txt-err">${esc(e)}</div>`).join('')}
        </div>
      ` : ''}
    </div>

    <div class="grid-2">
      <section class="vis-card">
        <div class="card-head">
          <h2 class="card-title">前置权重与强化调参</h2>
          <span class="txt-meta mono subtle">${c.grpo_max_steps || '按轮数'} 步</span>
        </div>

        <div class="field-row">
          <span class="label-with-help txt-meta muted">阶段一 SFT Adapter (--sft-adapter) ${helpBtn('sft_gate')}</span>
          <input class="input mono" id="ctrl-sft_adapter" type="text" value="${esc(c.sft_adapter)}" placeholder="outputs/sft-17b/final" />
          ${adapters.length ? `
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              ${adapters.slice(0, 3).map(a => `<button class="tool-btn mono" data-pick-sft="${esc(a.path)}" type="button">${esc(a.name)}</button>`).join('')}
            </div>
          ` : ''}
        </div>

        <div class="field-row">
          <div class="field-head">
            <span class="label-with-help txt-meta muted">组采样数 G (--num-generations) ${helpBtn('grpo_g')}</span>
            <span class="txt-meta mono txt-accent">1 题 × ${c.num_generations} 条轨迹</span>
          </div>
          <div class="seg-group" style="width:100%;">
            ${[2, 4, 8, 16].map(g => `<button class="seg-btn ${c.num_generations === g ? 'active' : ''}" style="flex:1;" data-gen="${g}" type="button">G = ${g}</button>`).join('')}
          </div>
          <div class="slot-grid tnum">${Array.from({ length: Math.min(8, c.num_generations) }, (_, i) => `<span class="slot-item">R${i + 1}</span>`).join('')}</div>
        </div>

        <div class="field-row">
          <div class="field-head"><span class="txt-meta muted">学习率 (Learning Rate)</span><input class="num-input mono" id="num-grpo_learning_rate" type="text" value="${fmtLr(c.grpo_learning_rate)}" /></div>
          <div class="slider-wrap"><div class="slider-safe" style="${safeZone(0, 1000, lrToSlider(5e-6), lrToSlider(2e-5))}"></div><input type="range" id="rng-grpo_learning_rate" min="0" max="1000" value="${lrToSlider(c.grpo_learning_rate)}" /></div>
        </div>

        <div class="stat-grid-2">
          <div class="field-row"><span class="txt-meta muted">最大步数 (--max-steps)</span><input class="input mono" id="ctrl-grpo_max_steps" type="number" min="1" max="5000" value="${esc(c.grpo_max_steps)}" /></div>
          <div class="field-row"><span class="txt-meta muted">采样温度 (Temperature)</span><input class="input mono" id="ctrl-grpo_temperature" type="number" min="0.1" max="2.0" step="0.1" value="${c.grpo_temperature}" /></div>
          <div class="field-row"><span class="txt-meta muted">KL 惩罚系数 (β)</span><input class="input mono" id="ctrl-beta" type="number" min="0" max="0.5" step="0.01" value="${c.beta}" /></div>
          <div class="field-row"><span class="txt-meta muted">裁剪阈值 (ε)</span><input class="input mono" id="ctrl-epsilon" type="number" min="0.05" max="0.5" step="0.05" value="${c.epsilon}" /></div>
          <div class="field-row"><span class="txt-meta muted">微批大小 (Batch Size)</span><input class="input mono" id="ctrl-grpo_batch_size" type="number" min="1" max="8" value="${c.grpo_batch_size}" /></div>
          <div class="field-row"><span class="txt-meta muted">梯度累积步数</span><input class="input mono" id="ctrl-grpo_gradient_accumulation_steps" type="number" min="1" max="32" value="${c.grpo_gradient_accumulation_steps}" /></div>
        </div>

        <div class="field-row">
          <span class="txt-meta muted">学习率调度策略</span>
          <div class="seg-group" style="width:100%;">
            ${['linear', 'cosine', 'constant'].map(s => `<button class="seg-btn ${c.grpo_lr_scheduler_type === s ? 'active' : ''}" style="flex:1;" data-grpo-sched="${s}" type="button">${s}</button>`).join('')}
          </div>
        </div>
      </section>

      <section class="vis-card">
        <div class="card-head">
          <span class="label-with-help">
            <h2 class="card-title">${STATE.ui.s4RightTab === 'reward' ? 'Reward v3 奖励规则' : '归档 GRPO 实测统计'}</h2>
            ${STATE.ui.s4RightTab === 'reward' ? helpBtn('reward_v3') : ''}
          </span>
          <div class="seg-group">
            <button class="seg-btn ${STATE.ui.s4RightTab === 'reward' ? 'active' : ''}" data-s4rt="reward" type="button">奖励规则</button>
            <button class="seg-btn ${STATE.ui.s4RightTab === 'trend' ? 'active' : ''}" data-s4rt="trend" type="button">归档统计</button>
          </div>
        </div>

        ${STATE.ui.s4RightTab === 'reward' ? `
          <div class="reward-list tnum">
            ${REWARD_V3.map(r => {
              const w = Math.max(3, Math.abs(r.val) * 50), left = r.val >= 0 ? 50 : 50 - w;
              const bg = r.tone === 'accent' ? 'var(--accent)' : (r.tone === 'accent-soft' ? 'rgba(99,102,241,0.56)' : (r.tone === 'warn' ? 'var(--warn-text)' : (r.tone === 'err' ? 'var(--err-text)' : 'var(--text-3)')));
              return `
                <div class="reward-row">
                  <span class="txt-meta muted">${r.label}</span>
                  <div class="reward-track"><div class="reward-zero"></div><div class="reward-fill" style="left:${left.toFixed(1)}%;width:${w.toFixed(1)}%;background:${bg};"></div></div>
                  <span class="txt-meta mono ${r.val > 0 ? 'txt-accent' : (r.val <= -0.6 ? 'txt-err' : 'muted')}" style="text-align:right;">${r.text}</span>
                </div>
              `;
            }).join('')}
          </div>
          <div class="card-divider"></div>
          <div class="stat-grid-2 tnum">
            <div class="stat-tile"><span class="txt-meta subtle">KL 参考前向策略</span><span class="txt-body mono">${Number(c.beta) === 0 ? 'β = 0 · 省参考前向' : `β = ${c.beta}`}</span></div>
            <div class="stat-tile"><span class="txt-meta subtle">单步消耗组数</span><span class="txt-body mono">${(c.grpo_batch_size * c.grpo_gradient_accumulation_steps) % c.num_generations === 0 ? `${(c.grpo_batch_size * c.grpo_gradient_accumulation_steps) / c.num_generations} 完整组` : '约束冲突'}</span></div>
          </div>
        ` : trendPanel}
      </section>
    </div>
  `;

  const syncErrBanner = () => {
    const nowErrs = grpoErrors();
    const banner = root.querySelector('#s4ErrBanner');
    if (banner) {
      banner.innerHTML = nowErrs.length ? `
        <div class="mask-item is-err" role="alert">
          <div class="mask-head"><span class="txt-body txt-err">启动前需满足 GRPO 参数约束</span><span class="status-tag err">已拦截</span></div>
          ${nowErrs.map(msg => `<div class="txt-meta txt-err">${esc(msg)}</div>`).join('')}
        </div>
      ` : '';
    }
    renderSidebar();
    renderActionBar();
  };

  root.querySelector('#s4AdvBtn')?.addEventListener('click', e => openSheet('grpo_advanced', e.currentTarget));
  root.querySelector('#ctrl-sft_adapter')?.addEventListener('input', e => { STATE.config.sft_adapter = e.target.value; syncErrBanner(); });
  root.querySelectorAll('[data-pick-sft]').forEach(b => b.addEventListener('click', () => { STATE.config.sft_adapter = b.dataset.pickSft; renderAll(); }));
  root.querySelectorAll('[data-gen]').forEach(b => b.addEventListener('click', () => {
    const g = +b.dataset.gen;
    STATE.config.num_generations = g;
    STATE.config.grpo_gradient_accumulation_steps = Math.max(1, Math.round(g / STATE.config.grpo_batch_size));
    renderAll();
  }));
  root.querySelector('#num-grpo_learning_rate')?.addEventListener('change', e => { const v = Number(e.target.value); if (v > 0) STATE.config.grpo_learning_rate = clamp(v, 1e-6, 1e-3); renderAll(); });
  root.querySelector('#rng-grpo_learning_rate')?.addEventListener('input', e => { STATE.config.grpo_learning_rate = sliderToLr(e.target.value); renderAll(); });
  root.querySelector('#ctrl-grpo_max_steps')?.addEventListener('change', e => { STATE.config.grpo_max_steps = e.target.value.trim(); renderMain(); });
  root.querySelector('#ctrl-grpo_temperature')?.addEventListener('change', e => { STATE.config.grpo_temperature = parseFloat(e.target.value) || 0.9; renderAll(); });
  root.querySelector('#ctrl-beta')?.addEventListener('change', e => { STATE.config.beta = Math.max(0, parseFloat(e.target.value) || 0); renderAll(); });
  root.querySelector('#ctrl-epsilon')?.addEventListener('change', e => { STATE.config.epsilon = clamp(parseFloat(e.target.value) || 0.2, 0.05, 0.5); renderMain(); });
  root.querySelector('#ctrl-grpo_batch_size')?.addEventListener('change', e => { STATE.config.grpo_batch_size = clamp(parseInt(e.target.value, 10) || 1, 1, 8); renderAll(); });
  root.querySelector('#ctrl-grpo_gradient_accumulation_steps')?.addEventListener('change', e => { STATE.config.grpo_gradient_accumulation_steps = clamp(parseInt(e.target.value, 10) || 8, 1, 32); renderAll(); });
  root.querySelectorAll('[data-grpo-sched]').forEach(b => b.addEventListener('click', () => { STATE.config.grpo_lr_scheduler_type = b.dataset.grpoSched; renderMain(); }));
  root.querySelectorAll('[data-s4rt]').forEach(b => b.addEventListener('click', () => { STATE.ui.s4RightTab = b.dataset.s4rt; renderMain(); }));
}

// ==================== Step 05: 监控与基准评测驾驶舱 ====================
function renderStep05(root) {
  const tab = STATE.ui.s5Tab;
  const headerHtml = `
    <div class="view-head">
      <div class="view-title-group">
        <h1 class="view-title">监控与基准评测</h1>
      </div>
      <div class="view-tools">
        <div class="seg-group" role="tablist">
          <button class="seg-btn ${tab === 'monitor' ? 'active' : ''}" data-s5t="monitor" type="button">实时监控</button>
          <button class="seg-btn ${tab === 'compare' ? 'active' : ''}" data-s5t="compare" type="button">实验对照</button>
          <button class="seg-btn ${tab === 'benchmark' ? 'active' : ''}" data-s5t="benchmark" type="button">Final-200 基准</button>
          <button class="seg-btn ${tab === 'trajectory' ? 'active' : ''}" data-s5t="trajectory" type="button">多轮轨迹回放</button>
        </div>
        <button class="tool-btn" id="s5RunEvalBtn" type="button">${ICON.play} 发起评测</button>
        <button class="icon-btn" id="s5ImportBtn" type="button" title="导入本地评测 JSON" aria-label="导入本地评测 JSON">${ICON.upload}</button>
      </div>
    </div>
  `;

  if (tab === 'monitor') renderS5Monitor(root, headerHtml);
  else if (tab === 'compare') renderS5Compare(root, headerHtml);
  else if (tab === 'benchmark') renderS5Benchmark(root, headerHtml);
  else renderS5Trajectory(root, headerHtml);

  root.querySelectorAll('[data-s5t]').forEach(b => b.addEventListener('click', () => {
    stopPlayback();
    STATE.ui.s5Tab = b.dataset.s5t;
    renderAll();
  }));
  root.querySelector('#s5RunEvalBtn')?.addEventListener('click', e => openSheet('run_eval', e.currentTarget));
  root.querySelector('#s5ImportBtn')?.addEventListener('click', e => openSheet('import_eval', e.currentTarget));
}

function fmtDuration(sec) {
  if (!Number.isFinite(Number(sec)) || Number(sec) <= 0) return '--';
  const s = Math.round(Number(sec));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
  return `${(s / 3600).toFixed(1)}h`;
}

function renderS5Compare(root, headerHtml) {
  const all = STATE.live.experiments || [];
  const validIds = STATE.ui.compareIds.filter(id => all.some(e => e.run_id === id));
  if (!validIds.length && all.length) validIds.push(...all.slice(0, 3).map(e => e.run_id));
  STATE.ui.compareIds = validIds;
  const selected = validIds.map(id => all.find(e => e.run_id === id)).filter(Boolean);
  const liveCount = all.filter(e => e.source === 'live').length;
  const archCount = all.filter(e => e.source === 'archived').length;

  // 颜色绑定方案槽位（单主色阶梯 + 中性灰）；线型仅表达 实机(实线) vs 归档(虚线)
  const slotColors = ['var(--accent)', 'rgba(99, 102, 241, 0.56)', 'var(--text-2)', 'var(--warn-text)'];
  const metricKey = STATE.ui.compareMetric;
  const metricLabels = { reward: 'Reward', loss: 'Loss', entropy: '策略熵', completion_length: '生成长度' };
  const missingHint = (exp, key) => {
    const cmd = (exp.command || '').toUpperCase();
    if (key === 'loss' && cmd === 'GRPO') return 'GRPO 阶段跟踪终局 Reward 与策略熵，不输出 SFT Loss 曲线';
    if ((key === 'reward' || key === 'entropy' || key === 'completion_length') && cmd === 'SFT') return 'SFT 阶段仅计算动作掩码交叉熵 Loss，无在线交互采样指标';
    return `该实验未记录 ${metricLabels[key]} 步级曲线`;
  };

  const allSeries = selected.map((exp, idx) => {
    const pts = (exp.metrics || []).filter(m => typeof m[metricKey] === 'number').map(m => ({ x: m.step, y: m[metricKey] }));
    return {
      exp,
      color: slotColors[idx % slotColors.length],
      isArchived: exp.source === 'archived',
      pts,
      drawable: pts.length > 0,
    };
  });
  const drawableSeries = allSeries.filter(s => s.drawable);

  // 核心收益摘要（以严格成功率最高者 vs 次高/首个基线对比）
  const ranked = [...selected].sort((a, b) => (b.summary?.strict_rate ?? -1) - (a.summary?.strict_rate ?? -1));
  const bestExp = ranked[0] || null;
  const baseExp = ranked.length > 1 ? ranked[1] : null;
  const rateDelta = (bestExp?.summary?.strict_rate != null && baseExp?.summary?.strict_rate != null)
    ? ((bestExp.summary.strict_rate - baseExp.summary.strict_rate) * 100)
    : null;
  const rewDelta = (bestExp?.summary?.final_reward != null && baseExp?.summary?.final_reward != null)
    ? (bestExp.summary.final_reward - baseExp.summary.final_reward)
    : null;

  // 宽幅主图 (640×248) + 透明全量图例 + 多序列十字准星悬停
  const sw = 640, sh = 248, pl = 48, pr = 16, pt = 14, pb = 26, pw = sw - pl - pr, ph = sh - pt - pb;
  let maxX = 2, yLo = 0, yHi = 1;
  if (drawableSeries.length) {
    const allX = drawableSeries.flatMap(s => s.pts.map(p => p.x));
    const allY = drawableSeries.flatMap(s => s.pts.map(p => p.y));
    maxX = Math.max(2, ...allX);
    yLo = Math.min(...allY) - (metricKey === 'completion_length' ? 6 : 0.06);
    yHi = Math.max(...allY) + (metricKey === 'completion_length' ? 6 : 0.06);
  }
  const mapXY = arr => arr.map(p => [pl + (p.x / maxX) * pw, pt + (1 - clamp((p.y - yLo) / Math.max(1e-6, yHi - yLo), 0, 1)) * ph]);
  const focusId = STATE.ui.compareCurveFocusId;

  const summaryBarChart = () => {
    const bw = 640, bh = 216, bpl = 166, bpr = 68, bpt = 16, bpb = 24, bpw = bw - bpl - bpr, bph = bh - bpt - bpb;
    const rowH = bph / Math.max(1, allSeries.length);
    const useRate = metricKey === 'reward' || metricKey === 'entropy' || metricKey === 'completion_length';
    const items = allSeries.map(s => {
      if (metricKey === 'loss') return { s, val: s.exp.summary?.final_loss, max: 0.4, fmt: v => v.toFixed(3), unit: 'Loss' };
      if (metricKey === 'entropy') return { s, val: s.exp.summary?.final_entropy, max: 0.14, fmt: v => v.toFixed(3), unit: '熵' };
      if (metricKey === 'completion_length') return { s, val: s.exp.summary?.mean_length, max: 220, fmt: v => `${Math.round(v)} tok`, unit: '长度' };
      return { s, val: s.exp.summary?.strict_rate != null ? s.exp.summary.strict_rate * 100 : null, max: 60, fmt: v => `${v.toFixed(1)}%`, unit: '严格成功率' };
    });
    return `
      <div class="chart-box">
        <svg viewBox="0 0 ${bw} ${bh}" style="width:100%;height:auto;display:block;">
          ${items.map((it, idx) => {
            const cy = bpt + rowH * (idx + 0.5);
            const barH = Math.min(20, rowH * 0.44);
            const pct = it.val != null ? clamp(it.val / it.max, 0.04, 1) : 0;
            const barW = pct * bpw;
            return `
              <text x="${bpl - 12}" y="${(cy + 4).toFixed(1)}" fill="${it.val != null ? 'var(--text-1)' : 'var(--text-3)'}" font-size="12" text-anchor="end">${esc(it.s.exp.name)}</text>
              <rect x="${bpl}" y="${(cy - barH / 2).toFixed(1)}" width="${bpw}" height="${barH.toFixed(1)}" rx="5" fill="var(--bg-l2)"/>
              ${it.val != null ? `<rect x="${bpl}" y="${(cy - barH / 2).toFixed(1)}" width="${barW.toFixed(1)}" height="${barH.toFixed(1)}" rx="5" fill="${it.s.color}"/>` : ''}
              <text x="${(bpl + bpw + 10).toFixed(1)}" y="${(cy + 4).toFixed(1)}" fill="${it.val != null ? 'var(--text-1)' : 'var(--text-3)'}" font-size="12" font-family="var(--font-mono)">${it.val != null ? it.fmt(it.val) : '—'}</text>
            `;
          }).join('')}
        </svg>
      </div>
      <div class="txt-meta subtle">归档基线基于冻结 Final-200 真实汇总指标展示；接入 GPU 跑出实机运行后，此处将自动叠加真实逐 step 收敛曲线。</div>
    `;
  };

  const chartBody = drawableSeries.length ? `
    <div class="chart-box" id="cmpHeroChartBox">
      <div class="chart-tooltip"></div>
      <svg viewBox="0 0 ${sw} ${sh}" style="width:100%;height:auto;display:block;">
        ${[0, 0.25, 0.5, 0.75, 1].map(f => {
          const y = pt + (1 - f) * ph, val = yLo + (yHi - yLo) * f;
          return `<line x1="${pl}" y1="${y.toFixed(1)}" x2="${sw - pr}" y2="${y.toFixed(1)}" stroke="var(--divider)" stroke-width="1"/><text x="4" y="${(y + 4).toFixed(1)}" fill="var(--text-3)" font-size="12" font-family="var(--font-mono)">${metricKey === 'completion_length' ? Math.round(val) : val.toFixed(2)}</text>`;
        }).join('')}
        ${drawableSeries.map(s => {
          const dimmed = focusId && focusId !== s.exp.run_id;
          const swVal = focusId === s.exp.run_id ? 2.6 : 2;
          return `<path d="${smoothPath(mapXY(s.pts))}" fill="none" stroke="${s.color}" stroke-width="${swVal}" ${s.isArchived ? 'stroke-dasharray="5 3"' : ''} stroke-linecap="round" opacity="${dimmed ? '0.24' : '1'}"/>`;
        }).join('')}
        <line class="hover-cross" x1="0" y1="${pt}" x2="0" y2="${pt + ph}" stroke="var(--divider-strong)" stroke-width="1" stroke-dasharray="3 3" style="opacity:0;"/>
        <text x="${pl}" y="${sh - 6}" fill="var(--text-3)" font-size="12" font-family="var(--font-mono)">0</text>
        <text x="${(pl + pw * 0.5).toFixed(1)}" y="${sh - 6}" fill="var(--text-3)" font-size="12" text-anchor="middle" font-family="var(--font-mono)">Step ${Math.round(maxX / 2)}</text>
        <text x="${sw - pr}" y="${sh - 6}" fill="var(--text-3)" font-size="12" text-anchor="end" font-family="var(--font-mono)">Step ${maxX}</text>
      </svg>
    </div>
  ` : summaryBarChart();

  // 两段式对照矩阵：核心结果 (标最优) + 差异参数 (8% Indigo 淡底高亮)
  const coreRows = [
    { label: '来源与阶段', fn: e => ({ text: `${e.source === 'archived' ? '归档' : '实机'} · ${(e.command || '').toUpperCase()}`, num: null }), higherBetter: null },
    { label: '严格成功率', fn: e => e.summary?.strict_rate != null ? { text: `${fmtPct(e.summary.strict_rate)} (${e.summary.strict_successes}/${e.summary.eval_tasks || 200})`, num: e.summary.strict_rate } : { text: '—', num: null, hint: '尚未运行独立基准评测' }, higherBetter: true },
    { label: '最终 / 均奖', fn: e => e.summary?.final_reward != null ? { text: `${e.summary.final_reward >= 0 ? '+' : ''}${Number(e.summary.final_reward).toFixed(3)}`, num: e.summary.final_reward } : { text: '—', num: null, hint: '未记录奖励指标' }, higherBetter: true },
    { label: '最终 Loss', fn: e => e.summary?.final_loss != null ? { text: Number(e.summary.final_loss).toFixed(3), num: e.summary.final_loss } : { text: '—', num: null, hint: 'GRPO 阶段不报告 SFT Loss' }, higherBetter: false },
    { label: '策略熵', fn: e => e.summary?.final_entropy != null ? { text: Number(e.summary.final_entropy).toFixed(3), num: e.summary.final_entropy } : { text: '—', num: null, hint: 'SFT 阶段不报告策略熵' }, higherBetter: null },
    { label: '步数 / 耗时', fn: e => ({ text: `${e.summary?.steps ?? 0} 步 · ${fmtDuration(e.duration_sec)}`, num: null }), higherBetter: null },
  ];
  const paramRows = [
    { label: '底座模型', fn: e => e.config?.model_id || e.model_id || '—' },
    { label: 'LoRA r / α', fn: e => e.config?.lora_rank ? `r=${e.config.lora_rank} / α=${e.config.lora_alpha || e.config.lora_rank * 2}` : '—' },
    { label: '学习率 (LR)', fn: e => e.config?.learning_rate ? fmtLr(e.config.learning_rate) : '—' },
    { label: '组采样数 (G)', fn: e => e.config?.num_generations != null ? `G = ${e.config.num_generations}` : '—' },
    { label: '微批 × 累积', fn: e => e.config?.batch_size ? `${e.config.batch_size} × ${e.config.gradient_accumulation_steps || 8}` : '—' },
    { label: 'KL 系数 (β)', fn: e => e.config?.beta != null ? String(e.config.beta) : '—' },
    { label: '裁剪阈值 (ε)', fn: e => e.config?.epsilon != null ? String(e.config.epsilon) : '—' },
    { label: '采样温度', fn: e => e.config?.temperature != null ? String(e.config.temperature) : '—' },
    { label: '上下文上限', fn: e => e.config?.context_tokens ? String(e.config.context_tokens) : '—' },
    { label: '调度策略', fn: e => e.config?.lr_scheduler_type || '—' },
    { label: '改进备注', fn: e => e.note ? (e.note.length > 28 ? `${e.note.slice(0, 28)}…` : e.note) : '—' },
  ];

  const renderCoreRows = () => coreRows.map(r => {
    const cells = selected.map(e => r.fn(e));
    const nums = cells.map(c => c.num).filter(n => typeof n === 'number');
    const bestNum = nums.length >= 2 && r.higherBetter !== null ? (r.higherBetter ? Math.max(...nums) : Math.min(...nums)) : null;
    return `
      <tr>
        <td class="muted">${r.label}</td>
        ${cells.map(c => `<td class="mono ${bestNum !== null && c.num === bestNum ? 'best-cell' : (c.text === '—' ? 'subtle' : '')}" ${c.hint ? `title="${esc(c.hint)}"` : ''}>${esc(c.text)}</td>`).join('')}
      </tr>
    `;
  }).join('');

  const renderParamRows = () => paramRows.map(r => {
    const vals = selected.map(e => r.fn(e));
    const differs = new Set(vals).size > 1;
    if (STATE.ui.compareDiffOnly && !differs) return '';
    return `
      <tr>
        <td class="muted">${r.label}</td>
        ${vals.map(v => `<td class="mono ${differs ? 'diff-cell' : (v === '—' ? 'subtle' : '')}">${esc(v)}</td>`).join('')}
      </tr>
    `;
  }).join('');

  root.innerHTML = `
    ${headerHtml}

    <div class="compare-bar tnum">
      <div class="compare-bar-chips">
        <span class="txt-meta muted" style="white-space:nowrap;">对照方案 <span class="mono">${selected.length}/4</span></span>
        ${allSeries.map(s => {
          const valLbl = s.exp.summary?.strict_rate != null
            ? fmtPct(s.exp.summary.strict_rate)
            : (s.exp.summary?.final_loss != null ? `L ${s.exp.summary.final_loss.toFixed(2)}` : '');
          return `
            <div class="cmp-chip ${focusId === s.exp.run_id ? 'is-focus' : ''}">
              <button class="cmp-chip-main" data-open-exp="${esc(s.exp.run_id)}" type="button" title="点击打开实验档案（重命名与改进备注）">
                <span class="legend-dot" style="background:${s.color};"></span>
                <span class="cmp-chip-name">${esc(s.exp.name)}</span>
                ${valLbl ? `<span class="mono subtle">${esc(valLbl)}</span>` : ''}
              </button>
              ${selected.length > 1 ? `<button class="cmp-chip-x" data-rm-cmp="${esc(s.exp.run_id)}" type="button" title="移出对照" aria-label="移出对照">${ICON.close}</button>` : ''}
            </div>
          `;
        }).join('')}
      </div>
      <button class="tool-btn" id="openManageCmpBtn" type="button">${ICON.sliders} + 管理对比方案</button>
    </div>

    <div class="compare-hero">
      <section class="vis-card">
        <div class="card-head">
          <h2 class="card-title">${drawableSeries.length ? `${metricLabels[metricKey]} · 实机曲线 ${drawableSeries.length}/${selected.length}` : `${metricKey === 'reward' ? '严格成功率' : metricLabels[metricKey]} · 冻结汇总对比`}</h2>
          <div class="seg-group">
            ${[['reward', 'Reward'], ['loss', 'Loss'], ['entropy', '策略熵'], ['completion_length', '生成长度']].map(([k, lbl]) => `
              <button class="seg-btn ${metricKey === k ? 'active' : ''}" data-cmpm="${k}" type="button">${lbl}</button>
            `).join('')}
          </div>
        </div>

        ${drawableSeries.length ? `
          <div class="chart-legend">
            ${allSeries.map(s => s.drawable ? `
              <button class="legend-btn ${focusId === s.exp.run_id ? 'is-focus' : ''}" data-focus-curve="${esc(s.exp.run_id)}" type="button" title="点击高亮此曲线">
                <span class="legend-swatch ${s.isArchived ? 'is-dashed' : ''}" style="${s.isArchived ? `color:${s.color};` : `background:${s.color};`}"></span>
                <span>${esc(s.exp.name)}</span>
              </button>
            ` : `
              <span class="legend-btn is-disabled" title="${esc(missingHint(s.exp, metricKey))}">
                <span class="legend-dot" style="background:var(--text-3);opacity:0.5;"></span>
                <span>${esc(s.exp.name)} · 无逐 step 数据</span>
              </span>
            `).join('')}
          </div>
        ` : ''}

        ${chartBody}
      </section>

      <section class="vis-card tnum">
        <div class="card-head">
          <h2 class="card-title">核心收益摘要</h2>
          <span class="txt-meta subtle">共 ${all.length} 份档案</span>
        </div>

        <div class="stat-tile">
          <span class="txt-meta subtle">当前对照最优</span>
          <span class="txt-display txt-accent">${bestExp?.summary?.strict_rate != null ? fmtPct(bestExp.summary.strict_rate) : (bestExp?.summary?.final_reward != null ? `${bestExp.summary.final_reward >= 0 ? '+' : ''}${bestExp.summary.final_reward.toFixed(3)}` : '—')}</span>
          <span class="txt-meta muted">${esc(bestExp?.name || '—')}</span>
        </div>

        <div class="stat-grid-2">
          <div class="stat-tile">
            <span class="txt-meta subtle">成功率净增</span>
            <span class="txt-title mono ${rateDelta !== null && rateDelta > 0 ? 'txt-accent' : ''}">${rateDelta !== null ? `${rateDelta >= 0 ? '+' : ''}${rateDelta.toFixed(1)} pp` : '—'}</span>
          </div>
          <div class="stat-tile">
            <span class="txt-meta subtle">均奖净增</span>
            <span class="txt-title mono ${rewDelta !== null && rewDelta > 0 ? 'txt-accent' : ''}">${rewDelta !== null ? `${rewDelta >= 0 ? '+' : ''}${rewDelta.toFixed(3)}` : '—'}</span>
          </div>
        </div>

        <div class="stat-tile">
          <span class="txt-meta subtle">档案构成（点击顶部方案可重命名）</span>
          <span class="txt-body mono">历史运行 ${liveCount} · 归档基线 ${archCount}</span>
        </div>
      </section>
    </div>

    <section class="vis-card">
      <div class="card-head">
        <h2 class="card-title">横向指标与差异参数矩阵</h2>
        <div class="seg-group">
          <button class="seg-btn ${STATE.ui.compareDiffOnly ? 'active' : ''}" data-cmpdiff="1" type="button">仅显示差异</button>
          <button class="seg-btn ${!STATE.ui.compareDiffOnly ? 'active' : ''}" data-cmpdiff="0" type="button">全部参数</button>
        </div>
      </div>
      <div style="overflow-x:auto;">
        <table class="data-table cmp-table tnum">
          <thead>
            <tr>
              <th>维度 / 参数</th>
              ${allSeries.map(s => `
                <th class="col-head-btn-cell">
                  <button class="col-head-btn" data-open-exp="${esc(s.exp.run_id)}" type="button" title="点击打开「实验档案」重命名与记录改进备注">
                    <span class="legend-dot" style="background:${s.color};"></span>
                    <span>${esc(s.exp.name)}</span>
                  </button>
                </th>
              `).join('')}
            </tr>
          </thead>
          <tbody>
            ${renderCoreRows()}
            ${renderParamRows() || `<tr><td colspan="${selected.length + 1}" class="subtle">当前对比方案在关键超参上完全一致。</td></tr>`}
          </tbody>
        </table>
      </div>
    </section>
  `;

  root.querySelector('#openManageCmpBtn')?.addEventListener('click', e => openSheet('compare_manage', e.currentTarget));
  root.querySelectorAll('[data-open-exp]').forEach(b => b.addEventListener('click', e => {
    STATE.ui.compareFocusId = b.dataset.openExp;
    STATE.ui.expConfirmDelete = false;
    openSheet('exp_detail', e.currentTarget, { forceOpen: true });
  }));
  root.querySelectorAll('[data-rm-cmp]').forEach(b => b.addEventListener('click', () => {
    if (STATE.ui.compareIds.length <= 1) return;
    STATE.ui.compareIds = STATE.ui.compareIds.filter(x => x !== b.dataset.rmCmp);
    if (STATE.ui.compareCurveFocusId === b.dataset.rmCmp) STATE.ui.compareCurveFocusId = null;
    renderMain();
  }));
  root.querySelectorAll('[data-focus-curve]').forEach(b => b.addEventListener('click', () => {
    const id = b.dataset.focusCurve;
    STATE.ui.compareCurveFocusId = STATE.ui.compareCurveFocusId === id ? null : id;
    renderMain();
  }));
  root.querySelectorAll('[data-cmpm]').forEach(b => b.addEventListener('click', () => { STATE.ui.compareMetric = b.dataset.cmpm; renderMain(); }));
  root.querySelectorAll('[data-cmpdiff]').forEach(b => b.addEventListener('click', () => { STATE.ui.compareDiffOnly = b.dataset.cmpdiff === '1'; renderMain(); }));

  // 多序列十字准星悬停 Tooltip
  const heroBox = root.querySelector('#cmpHeroChartBox');
  const heroSvg = heroBox?.querySelector('svg');
  const heroTip = heroBox?.querySelector('.chart-tooltip');
  const heroLine = heroSvg?.querySelector('.hover-cross');
  if (heroSvg && heroTip && heroLine && drawableSeries.length) {
    heroSvg.addEventListener('mousemove', e => {
      const r = heroSvg.getBoundingClientRect();
      const mx = ((e.clientX - r.left) / Math.max(1, r.width)) * sw;
      const targetStep = clamp(((mx - pl) / Math.max(1, pw)) * maxX, 0, maxX);
      const rowsHtml = drawableSeries.map(s => {
        let best = s.pts[0], bestD = Infinity;
        for (const p of s.pts) { const d = Math.abs(p.x - targetStep); if (d < bestD) { bestD = d; best = p; } }
        const valText = metricKey === 'completion_length' ? `${Math.round(best.y)} tok` : best.y.toFixed(3);
        return `<div style="display:flex;align-items:center;gap:6px;"><span class="legend-dot" style="background:${s.color};"></span><span>${esc(s.exp.name)}</span><span class="mono" style="margin-left:auto;">${valText}</span></div>`;
      }).join('');
      const cx = clamp(mx, pl, sw - pr);
      heroLine.setAttribute('x1', cx.toFixed(1)); heroLine.setAttribute('x2', cx.toFixed(1)); heroLine.style.opacity = '1';
      heroTip.innerHTML = `<div class="subtle mono" style="margin-bottom:4px;">Step ≈ ${Math.round(targetStep)}</div>${rowsHtml}`;
      heroTip.classList.add('show');
      const px = (cx / sw) * r.width;
      const tw = heroTip.offsetWidth || 180;
      heroTip.style.left = `${clamp(px - tw / 2, 8, Math.max(8, r.width - tw - 8))}px`;
      heroTip.style.top = `8px`;
    });
    heroSvg.addEventListener('mouseleave', () => { heroLine.style.opacity = '0'; heroTip.classList.remove('show'); });
  }
}

function renderS5Monitor(root, headerHtml) {
  const job = STATE.live.job;
  const isLive = STATE.conn.mode === 'live';
  const gpu = STATE.conn.system?.gpu;
  const metrics = STATE.live.metrics || [];
  const lastM = metrics.length ? metrics[metrics.length - 1] : null;
  const latestVal = lastM
    ? (lastM.reward !== undefined ? `Reward ${lastM.reward.toFixed(3)}` : (lastM.loss !== undefined ? `Loss ${lastM.loss.toFixed(3)}` : `Step ${lastM.step}`))
    : '等待指标上报';

  // 实时曲线绘制（有真实 SSE 指标时绘真实曲线；否则展示待机占位，绝不伪造运行完成）
  let chartBody = `<div class="feedback-box">尚无本次实训指标流。${isLive ? '点击右侧操作按钮即可直接驱动本机 run.py 子进程，SSE 将实时推送 Loss / Reward 曲线与日志。' : '在线配置已就绪：可先完成全部 SFT / GRPO / 评测参数调优，点击顶栏「连接算力」接入本机或云端 GPU 服务器即可远程开训，或点击「Final-200 基准」查阅归档结果。'}</div>`;
  let livePts = [], liveXY = [];
  if (metrics.length) {
    const useReward = metrics.some(m => m.reward !== undefined);
    livePts = metrics.filter(m => (useReward ? m.reward !== undefined : m.loss !== undefined)).map(m => ({ x: m.step, y: useReward ? m.reward : m.loss }));
    if (livePts.length) {
      const ys = livePts.map(p => p.y);
      const yLo = Math.min(...ys) - 0.1, yHi = Math.max(...ys) + 0.1;
      const maxX = Math.max(2, livePts[livePts.length - 1].x);
      const sw = 420, sh = 212, pl = 48, pr = 12, pt = 14, pb = 24, pw = sw - pl - pr, ph = sh - pt - pb;
      liveXY = livePts.map(p => [pl + (p.x / maxX) * pw, pt + (1 - clamp((p.y - yLo) / Math.max(1e-6, yHi - yLo), 0, 1)) * ph]);
      chartBody = `
        <div class="chart-box" id="s5LiveChartBox">
          <div class="chart-tooltip"></div>
          <svg viewBox="0 0 ${sw} ${sh}" style="width:100%;height:auto;display:block;">
            ${[0, 0.5, 1].map(f => {
              const y = pt + (1 - f) * ph, val = yLo + (yHi - yLo) * f;
              return `<line x1="${pl}" y1="${y.toFixed(1)}" x2="${sw - pr}" y2="${y.toFixed(1)}" stroke="var(--divider)" stroke-width="1"/><text x="4" y="${(y + 4).toFixed(1)}" fill="var(--text-3)" font-size="12" font-family="var(--font-mono)">${val.toFixed(2)}</text>`;
            }).join('')}
            <path d="${smoothPath(liveXY)}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linecap="round"/>
            <line class="hover-cross" x1="0" y1="${pt}" x2="0" y2="${pt + ph}" stroke="var(--divider-strong)" stroke-width="1" stroke-dasharray="3 3" style="opacity:0;"/>
            <circle class="hover-dot" cx="0" cy="0" r="4" fill="var(--accent)" stroke="var(--bg-l1)" stroke-width="1.5" style="opacity:0;"/>
            <text x="${pl}" y="${sh - 4}" fill="var(--text-3)" font-size="12" font-family="var(--font-mono)">1</text>
            <text x="${sw - pr}" y="${sh - 4}" fill="var(--text-3)" font-size="12" text-anchor="end" font-family="var(--font-mono)">Step ${maxX}</text>
          </svg>
        </div>
      `;
    }
  }

  root.innerHTML = `
    ${headerHtml}
    <div class="grid-3 tnum">
      <div class="kpi-card">
        <span class="txt-meta subtle">子进程状态</span>
        <div class="kpi-val-row">
          <span class="txt-title ${job.running ? 'txt-accent' : (job.stage === 'error' ? 'txt-err' : '')}">${esc(job.stage_label || '空闲')}</span>
          <span class="txt-meta mono muted">${esc(job.command || (isLive ? '待命' : '离线'))}</span>
        </div>
      </div>
      <div class="kpi-card">
        <span class="txt-meta subtle">实时指标步数</span>
        <div class="kpi-val-row">
          <span class="txt-title mono">${job.step_count || 0}</span>
          <span class="txt-meta mono muted">${esc(latestVal)}</span>
        </div>
      </div>
      <div class="kpi-card">
        <span class="txt-meta subtle">宿主机 GPU 遥测</span>
        <div class="kpi-val-row">
          <span class="txt-title mono">${gpu?.available ? `${gpu.vram_used_gb} / ${gpu.vram_total_gb} GB` : (isLive ? '未检测到 GPU' : '未连接后端')}</span>
          <span class="txt-meta mono muted">${gpu?.available ? `${gpu.util_pct}% · ${gpu.temp_c}°C` : (isLive ? 'nvidia-smi 不可用' : '点击顶栏「连接算力」')}</span>
        </div>
      </div>
    </div>

    ${job.last_error ? `<div class="feedback-box err">最近异常：${esc(job.last_error)}</div>` : ''}

    <div class="grid-2">
      <section class="vis-card">
        <div class="card-head">
          <h2 class="card-title">实时指标曲线 (SSE)</h2>
          <div class="card-tools">
            ${job.running
              ? `<button class="btn btn-danger btn-sm" id="s5StopBtn" type="button">${ICON.stop} 停止任务</button>`
              : `<button class="tool-btn" id="s5QuickCheck" type="button">${isLive ? '运行 check' : '导出 check'}</button>
                 <button class="tool-btn" id="s5QuickSft" type="button">${isLive ? '运行 SFT' : '导出 SFT'}</button>
                 <button class="tool-btn" id="s5QuickGrpo" type="button">${isLive ? '运行 GRPO' : '导出 GRPO'}</button>`}
          </div>
        </div>
        ${chartBody}
      </section>

      <section class="vis-card">
        <div class="card-head">
          <h2 class="card-title">实时标准输出日志</h2>
          <div class="card-tools">
            <button class="icon-btn" id="s5CopyLogBtn" type="button" title="复制日志" aria-label="复制日志">${ICON.copy}</button>
          </div>
        </div>
        <div class="log-terminal" id="s5LogTerm">
          ${STATE.live.logs.length
            ? STATE.live.logs.map(l => `<div class="log-line ${l.level}">${esc(l.message)}</div>`).join('')
            : `<div class="log-line subtle">${isLive ? 'SSE 事件流已就绪，启动任意任务（prepare-env / check / sft / grpo / evaluate）后将在此实时滚动输出。' : '未连接后端。点击顶栏「连接算力」或「CLI」复制命令在本机终端运行。'}</div>`}
        </div>
      </section>
    </div>
  `;

  const term = root.querySelector('#s5LogTerm');
  if (term && STATE.ui.s5LogAutoScroll) term.scrollTop = term.scrollHeight;
  root.querySelector('#s5StopBtn')?.addEventListener('click', stopBackendJob);
  root.querySelector('#s5QuickCheck')?.addEventListener('click', () => launchBackendJob('check'));
  root.querySelector('#s5QuickSft')?.addEventListener('click', () => launchBackendJob('sft'));
  root.querySelector('#s5QuickGrpo')?.addEventListener('click', () => { if (!grpoErrors().length) launchBackendJob('grpo'); else { STATE.stage = '04'; renderAll(); showToast('请先修正步骤 04 中的 GRPO 参数约束'); } });
  root.querySelector('#s5CopyLogBtn')?.addEventListener('click', () => copyText(STATE.live.logs.map(l => l.message).join('\n'), '已复制日志'));
  if (livePts.length) {
    bindLineHover(root.querySelector('#s5LiveChartBox'), livePts, liveXY, p => `Step ${p.x} · ${p.y.toFixed(4)}`);
  }
}

function renderS5Benchmark(root, headerHtml) {
  if (STATE.ui.s5BenchSource === 'custom' && STATE.live.customEval) {
    const imp = STATE.live.customEval;
    const reasonEntries = Object.entries(imp.reasons || {}).sort((a, b) => b[1] - a[1]);
    root.innerHTML = `
      ${headerHtml}
      <div class="field-head">
        <span class="status-tag live">${imp.origin === 'live' ? '实机评测结果' : '本地导入评测'} · ${esc(imp.label)}</span>
        <div class="seg-group">
          <button class="seg-btn" data-bsrc="archived" type="button">归档 4 组对照</button>
          <button class="seg-btn active" data-bsrc="custom" type="button">当前评测结果</button>
        </div>
      </div>
      <div class="grid-3 tnum">
        <div class="kpi-card"><span class="txt-meta subtle">严格成功率</span><div class="kpi-val-row"><span class="txt-display txt-accent">${fmtPct(imp.strict_rate)}</span><span class="txt-meta muted">${imp.strict_successes} / ${imp.tasks}</span></div></div>
        <div class="kpi-card"><span class="txt-meta subtle">平均终局奖励</span><div class="kpi-val-row"><span class="txt-display">${imp.mean_reward >= 0 ? '+' : ''}${imp.mean_reward.toFixed(3)}</span><span class="txt-meta muted">Reward v3</span></div></div>
        <div class="kpi-card"><span class="txt-meta subtle">相对归档 1.7B GRPO</span><div class="kpi-val-row"><span class="txt-display">${((imp.strict_rate - 0.485) * 100 >= 0 ? '+' : '')}${((imp.strict_rate - 0.485) * 100).toFixed(1)} pp</span><span class="txt-meta mono muted">${esc(imp.split)}</span></div></div>
      </div>
      <div class="grid-2">
        <section class="vis-card">
          <div class="card-head"><h2 class="card-title">终局分布统计</h2><span class="txt-meta mono subtle">${esc(imp.adapter)}</span></div>
          <div class="stat-grid-2 tnum">
            ${reasonEntries.map(([k, v]) => `<div class="stat-tile"><span class="txt-meta subtle">${esc(cnReason(k))}</span><span class="txt-body mono">${v} 题 (${((v / Math.max(1, imp.tasks)) * 100).toFixed(1)}%)</span></div>`).join('')}
          </div>
        </section>
        <section class="vis-card">
          <div class="card-head"><h2 class="card-title">数据来源说明</h2></div>
          <div class="feedback-box">当前展示的是${imp.origin === 'live' ? '本机实跑 run.py evaluate' : '本地上传'}的评测结果，独立于归档 4 组基准对照，可随时在上方切换对比。</div>
        </section>
      </div>
    `;
    root.querySelectorAll('[data-bsrc]').forEach(b => b.addEventListener('click', () => { STATE.ui.s5BenchSource = b.dataset.bsrc; renderMain(); }));
    return;
  }

  const f2 = STATE.data.final200;
  const cfgs = f2.configs;
  const sel = cfgs[STATE.ui.s5SelectedCfg] || cfgs[3];
  const pair17 = f2.paired[1];
  const strata = f2.difficulty_strata;

  const wW = 420, wH = 192, wPl = 46, wPr = 16, wPt = 16, wPb = 28, wPw = wW - wPl - wPr, wPh = wH - wPt - wPb;
  const yOf = v => wPt + (1 - clamp((v - 0.20) / 0.40, 0, 1)) * wPh;
  const xStep = wPw / cfgs.length;
  const wPts = cfgs.map((c, i) => ({ cx: wPl + xStep * (i + 0.5), cy: yOf(c.strict_rate), yLo: yOf(c.wilson95[0]), yHi: yOf(c.wilson95[1]), cfg: c }));

  const bW = 468, bH = 212, bPl = 168, bPr = 18, bPt = 16, bPb = 26, bPw = bW - bPl - bPr, bPh = bH - bPt - bPb;
  const xOf = v => bPl + clamp((v - (-0.15)) / 0.55, 0, 1) * bPw;
  const zeroX = xOf(0);
  const rowH = bPh / f2.paired.length;

  root.innerHTML = `
    ${headerHtml}
    ${STATE.live.customEval ? `
      <div class="field-head">
        <span class="txt-meta subtle">归档基准实验（独立于当前训练配置）</span>
        <div class="seg-group">
          <button class="seg-btn active" data-bsrc="archived" type="button">归档 4 组对照</button>
          <button class="seg-btn" data-bsrc="custom" type="button">当前评测结果</button>
        </div>
      </div>
    ` : ''}

    <div class="grid-3 tnum">
      <div class="kpi-card">
        <span class="label-with-help txt-meta subtle">严格成功率 · 1.7B GRPO ${helpBtn('strict_rate')}</span>
        <div class="kpi-val-row"><span class="txt-display txt-accent">${fmtPct(cfgs[3].strict_rate)}</span><span class="txt-meta muted">97 / 200 (+8.5 pp)</span></div>
      </div>
      <div class="kpi-card">
        <span class="label-with-help txt-meta subtle">平均奖励增益 ${helpBtn('reward_delta')}</span>
        <div class="kpi-val-row"><span class="txt-display">+${pair17.mean_reward_delta.toFixed(3)}</span><span class="txt-meta mono muted">p = ${pair17.mcnemar_exact_p.toFixed(4)}</span></div>
      </div>
      <div class="kpi-card">
        <span class="label-with-help txt-meta subtle">联合可解率 ${helpBtn('union_solvable')}</span>
        <div class="kpi-val-row"><span class="txt-display">${strata.union_solvable} / ${f2.tasks}</span><span class="txt-meta muted">1.7B GRPO 占 82.9%</span></div>
      </div>
    </div>

    <div class="grid-2">
      <section class="vis-card">
        <div class="card-head">
          <span class="label-with-help"><h2 class="card-title">2×2 消融对照 (Wilson 95% CI)</h2>${helpBtn('wilson_ci')}</span>
          <span class="txt-meta subtle">归档实验</span>
        </div>
        <div class="chart-legend">
          <span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>实心 · 1.7B GRPO 最优</span>
          <span class="legend-item"><span class="legend-dot" style="background:var(--text-3)"></span>竖线 · 95% 置信区间</span>
        </div>
        <div class="chart-box" id="wilsonBox">
          <div class="chart-tooltip"></div>
          <svg viewBox="0 0 ${wW} ${wH}" style="width:100%;height:auto;display:block;">
            ${[0.2, 0.3, 0.4, 0.5, 0.6].map(t => {
              const y = yOf(t);
              return `<line x1="${wPl}" y1="${y.toFixed(1)}" x2="${wW - wPr}" y2="${y.toFixed(1)}" stroke="var(--divider)" stroke-width="1"/><text x="4" y="${(y + 4).toFixed(1)}" fill="var(--text-3)" font-size="12" font-family="var(--font-mono)">${Math.round(t * 100)}%</text>`;
            }).join('')}
            ${wPts.map((p, i) => {
              const isBest = i === 3, isSel = i === STATE.ui.s5SelectedCfg;
              return `
                <g class="w-col" data-wi="${i}" style="cursor:pointer;">
                  <rect x="${(p.cx - xStep * 0.4).toFixed(1)}" y="${wPt}" width="${(xStep * 0.8).toFixed(1)}" height="${wPh}" rx="6" fill="${isSel ? 'var(--accent-softer)' : 'transparent'}"/>
                  <line x1="${p.cx.toFixed(1)}" y1="${p.yHi.toFixed(1)}" x2="${p.cx.toFixed(1)}" y2="${p.yLo.toFixed(1)}" stroke="${isBest ? 'var(--accent)' : 'var(--text-3)'}" stroke-width="2" stroke-linecap="round"/>
                  <line x1="${(p.cx - 6).toFixed(1)}" y1="${p.yHi.toFixed(1)}" x2="${(p.cx + 6).toFixed(1)}" y2="${p.yHi.toFixed(1)}" stroke="${isBest ? 'var(--accent)' : 'var(--text-3)'}" stroke-width="1.5"/>
                  <line x1="${(p.cx - 6).toFixed(1)}" y1="${p.yLo.toFixed(1)}" x2="${(p.cx + 6).toFixed(1)}" y2="${p.yLo.toFixed(1)}" stroke="${isBest ? 'var(--accent)' : 'var(--text-3)'}" stroke-width="1.5"/>
                  <circle cx="${p.cx.toFixed(1)}" cy="${p.cy.toFixed(1)}" r="5" fill="${isBest ? 'var(--accent)' : 'var(--bg-l1)'}" stroke="${isBest ? 'var(--accent)' : 'var(--text-1)'}" stroke-width="2"/>
                  <text x="${p.cx.toFixed(1)}" y="${wH - 6}" fill="${isSel ? 'var(--text-1)' : 'var(--text-3)'}" font-size="12" text-anchor="middle">${esc(p.cfg.name)}</text>
                </g>
              `;
            }).join('')}
          </svg>
        </div>

        <div class="choice-list tnum">
          ${cfgs.map((c, idx) => `
            <button class="row-option ${STATE.ui.s5SelectedCfg === idx ? 'active' : ''}" data-cfg="${idx}" type="button">
              <div class="row-option-main">
                <span>${esc(CONFIG_LABEL[c.name] || c.name)}</span>
                <span class="txt-meta subtle mono">均奖 ${c.mean_reward >= 0 ? '+' : ''}${c.mean_reward.toFixed(3)} · 6 轮内完成 ${c.turns.finished_within_6} 题</span>
              </div>
              <span class="row-option-right mono">${STATE.ui.s5SelectedCfg === idx ? ICON.check : ''} ${fmtPct(c.strict_rate)}</span>
            </button>
          `).join('')}
        </div>

        <div class="disclosure">
          <button class="disclosure-toggle" id="cfgDetailToggle" type="button">
            <span>${esc(sel.name)} · 终局原因与效率明细</span>
            <span>${STATE.ui.s5OpenCfgDetail ? '收起' : '展开'}</span>
          </button>
          ${STATE.ui.s5OpenCfgDetail ? `
            <div class="stat-grid-3 tnum">
              <div class="stat-tile"><span class="txt-meta subtle">目标购买</span><span class="txt-body mono txt-accent">${sel.reasons.gold_purchase || 0}</span></div>
              <div class="stat-tile"><span class="txt-meta subtle">规格偏离</span><span class="txt-body mono">${sel.reasons.partial_alternative_purchase || 0}</span></div>
              <div class="stat-tile"><span class="txt-meta subtle">错误购买</span><span class="txt-body mono txt-err">${sel.reasons.wrong_purchase || 0}</span></div>
              <div class="stat-tile"><span class="txt-meta subtle">奖励未核验</span><span class="txt-body mono">${sel.reasons.reward_unverifiable || 0}</span></div>
              <div class="stat-tile"><span class="txt-meta subtle">成功均轮</span><span class="txt-body mono">${sel.turns.success_mean.toFixed(2)} 轮</span></div>
              <div class="stat-tile"><span class="txt-meta subtle">6 轮内完成</span><span class="txt-body mono">${sel.turns.finished_within_6} 题</span></div>
            </div>
          ` : ''}
        </div>
      </section>

      <section class="vis-card">
        <div class="card-head">
          <span class="label-with-help"><h2 class="card-title">配对统计检验</h2>${helpBtn('mcnemar')}</span>
          <button class="tool-btn" id="openMcNemarBtn" type="button">${ICON.table} 详表与分层</button>
        </div>

        <div class="chart-legend">
          <span class="legend-item"><span class="legend-dot" style="background:var(--accent)"></span>实心 · 显著提升 (p &lt; 0.05)</span>
          <span class="legend-item"><span class="legend-dot" style="background:var(--text-3)"></span>虚线 · 无差异零线</span>
        </div>

        <div class="chart-box" id="forestBox">
          <div class="chart-tooltip"></div>
          <svg viewBox="0 0 ${bW} ${bH}" style="width:100%;height:auto;display:block;">
            <line x1="${zeroX.toFixed(1)}" y1="${bPt}" x2="${zeroX.toFixed(1)}" y2="${bPt + bPh}" stroke="var(--divider-strong)" stroke-width="1.5" stroke-dasharray="3 3"/>
            ${[-0.1, 0, 0.1, 0.2, 0.3, 0.4].map(t => `<text x="${xOf(t).toFixed(1)}" y="${bH - 6}" fill="var(--text-3)" font-size="12" text-anchor="middle" font-family="var(--font-mono)">${t > 0 ? `+${t.toFixed(1)}` : t.toFixed(1)}</text>`).join('')}
            ${f2.paired.map((p, idx) => {
              const cy = bPt + rowH * (idx + 0.5);
              const x1 = xOf(p.mean_reward_delta_ci95[0]), x2 = xOf(p.mean_reward_delta_ci95[1]), xm = xOf(p.mean_reward_delta);
              const sig = p.mcnemar_exact_p < 0.05;
              return `
                <g class="f-row" data-fi="${idx}" style="cursor:pointer;">
                  <rect x="0" y="${(cy - rowH * 0.44).toFixed(1)}" width="${bW}" height="${(rowH * 0.88).toFixed(1)}" rx="6" fill="transparent"/>
                  <text x="${bPl - 10}" y="${(cy + 4).toFixed(1)}" fill="${sig ? 'var(--text-1)' : 'var(--text-2)'}" font-size="12" text-anchor="end">${esc(p.a)} → ${esc(p.b)}</text>
                  <line x1="${x1.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="${sig ? 'var(--accent)' : 'var(--text-3)'}" stroke-width="2" stroke-linecap="round"/>
                  <circle cx="${xm.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="${sig ? 'var(--accent)' : 'var(--bg-l1)'}" stroke="${sig ? 'var(--accent)' : 'var(--text-2)'}" stroke-width="2"/>
                </g>
              `;
            }).join('')}
          </svg>
        </div>

        <div class="stat-grid-2 tnum">
          <div class="stat-tile"><span class="label-with-help txt-meta subtle">1.7B 规格修复率 ${helpBtn('rescue_rate')}</span><span class="txt-body mono txt-accent">${fmtPct(f2.rescue['1.7B'].partial_alternative.rate)} (${f2.rescue['1.7B'].partial_alternative.rescued}/${f2.rescue['1.7B'].partial_alternative.failed})</span></div>
          <div class="stat-tile"><span class="label-with-help txt-meta subtle">0.6B 规格修复率 ${helpBtn('rescue_rate')}</span><span class="txt-body mono">${fmtPct(f2.rescue['0.6B'].partial_alternative.rate)} (${f2.rescue['0.6B'].partial_alternative.rescued}/${f2.rescue['0.6B'].partial_alternative.failed})</span></div>
        </div>
      </section>
    </div>
  `;

  root.querySelectorAll('[data-bsrc]').forEach(b => b.addEventListener('click', () => { STATE.ui.s5BenchSource = b.dataset.bsrc; renderMain(); }));
  root.querySelectorAll('[data-cfg]').forEach(b => b.addEventListener('click', () => { STATE.ui.s5SelectedCfg = +b.dataset.cfg; renderMain(); }));
  root.querySelector('#cfgDetailToggle')?.addEventListener('click', () => { STATE.ui.s5OpenCfgDetail = !STATE.ui.s5OpenCfgDetail; renderMain(); });
  root.querySelector('#openMcNemarBtn')?.addEventListener('click', e => openSheet('mcnemar_table', e.currentTarget));

  const wBox = root.querySelector('#wilsonBox'), wTip = wBox?.querySelector('.chart-tooltip');
  wBox?.querySelectorAll('.w-col').forEach(g => {
    const idx = +g.dataset.wi, c = cfgs[idx];
    g.addEventListener('click', () => { STATE.ui.s5SelectedCfg = idx; renderMain(); });
    g.addEventListener('mousemove', e => {
      const r = wBox.getBoundingClientRect();
      wTip.innerHTML = `${c.name} · ${fmtPct(c.strict_rate)} (95% CI ${fmtPct(c.wilson95[0])}~${fmtPct(c.wilson95[1])})`;
      wTip.classList.add('show');
      const tw = wTip.offsetWidth || 180;
      wTip.style.left = `${clamp(e.clientX - r.left - tw / 2, 8, Math.max(8, r.width - tw - 8))}px`;
      wTip.style.top = `${Math.max(4, e.clientY - r.top - 42)}px`;
    });
    g.addEventListener('mouseleave', () => wTip.classList.remove('show'));
  });

  const fBox = root.querySelector('#forestBox'), fTip = fBox?.querySelector('.chart-tooltip');
  fBox?.querySelectorAll('.f-row').forEach(g => {
    const p = f2.paired[+g.dataset.fi];
    g.addEventListener('mousemove', e => {
      const r = fBox.getBoundingClientRect();
      fTip.innerHTML = `独赢 ${p.b_only}:${p.a_only} · p = ${fmtP(p.mcnemar_exact_p)} · CI [${p.mean_reward_delta_ci95[0].toFixed(3)}, ${p.mean_reward_delta_ci95[1].toFixed(3)}]`;
      fTip.classList.add('show');
      const tw = fTip.offsetWidth || 200;
      fTip.style.left = `${clamp(e.clientX - r.left - tw / 2, 8, Math.max(8, r.width - tw - 8))}px`;
      fTip.style.top = `${Math.max(4, e.clientY - r.top - 42)}px`;
    });
    g.addEventListener('mouseleave', () => fTip.classList.remove('show'));
  });
}

function renderS5Trajectory(root, headerHtml) {
  const tMap = STATE.data.trajectories_2449;
  const stageMeta = [
    { key: 'base', short: 'Base 1.7B', note: '工具协议解析失败' },
    { key: 'sft',  short: 'SFT 1.7B',  note: '误买 350g 超预算商品' },
    { key: 'grpo', short: 'GRPO 1.7B', note: '精准命中 13g×15包' },
  ];
  const traj = tMap[STATE.ui.s5TrajStage] || tMap.grpo;
  const steps = traj.steps || [];
  STATE.ui.s5TrajStep = clamp(STATE.ui.s5TrajStep, 0, Math.max(0, steps.length - 1));
  const cur = steps[STATE.ui.s5TrajStep] || steps[0];
  const term = cur?.terminal || null;

  const renderTerminalGates = () => {
    if (!term) return '';
    const hg = term.hard_gates || {};
    const pref = term.evidence?.preference_scoring?.dimensions || {};
    const cf = pref.core_functions || { passed_count: 0, required_count: 5 };
    const ko = pref.key_options || { passed_count: 0, required_count: 1 };
    return `
      <div class="card-divider"></div>
      <div class="field-head">
        <span class="txt-meta muted">Reward v3 终局门禁核验</span>
        <span class="txt-meta mono ${term.purchase_success ? 'txt-accent' : 'txt-err'}">${cnReason(term.termination_reason)} · ${term.reward >= 0 ? '+' : ''}${Number(term.reward).toFixed(2)}</span>
      </div>
      <div class="stat-grid-2 tnum">
        <div class="stat-tile"><span class="txt-meta subtle">预算硬门禁 (≤ 10 元)</span><span class="txt-body mono ${hg.budget?.passed ? 'txt-accent' : 'txt-err'}">${hg.budget?.actual ?? '-'} 元 · ${hg.budget?.passed ? '通过' : '超支'}</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">品类硬门禁</span><span class="txt-body ${hg.category?.passed ? 'txt-accent' : 'txt-err'}">${hg.category?.passed ? '奶精炼乳 · 通过' : '不匹配'}</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">核心功能 (5 项)</span><span class="txt-body mono ${cf.passed_count === cf.required_count ? 'txt-accent' : 'txt-err'}">${cf.passed_count} / ${cf.required_count}</span></div>
        <div class="stat-tile"><span class="txt-meta subtle">目标规格</span><span class="txt-body mono ${ko.passed_count === ko.required_count ? 'txt-accent' : 'txt-err'}">${ko.passed_count} / ${ko.required_count}</span></div>
      </div>
    `;
  };

  root.innerHTML = `
    ${headerHtml}
    <div class="field-head" style="flex-wrap:wrap;">
      <span class="label-with-help txt-body" style="font-weight:600;">Task #2449 · 小份装炼乳 (预算 ≤ 10 元 · 目标 炼乳13g*15包) ${helpBtn('task2449')}</span>
      <div class="view-tools">
        <button class="tool-btn" id="s5InstBtn" type="button">${ICON.fileText} 需求原文</button>
        <div class="seg-group">
          <button class="seg-btn ${!STATE.ui.s5TrajCompare ? 'active' : ''}" data-tmode="single" type="button">单步回放</button>
          <button class="seg-btn ${STATE.ui.s5TrajCompare ? 'active' : ''}" data-tmode="compare" type="button">${ICON.columns} 三阶段对比</button>
        </div>
      </div>
    </div>

    ${STATE.ui.s5TrajCompare ? `
      <div class="grid-3">
        ${stageMeta.map(m => {
          const d = tMap[m.key], ok = d.result.strict_success;
          return `
            <section class="vis-card">
              <div class="card-head"><h2 class="card-title">${m.short}</h2><span class="txt-meta mono ${ok ? 'txt-accent' : 'txt-err'}">${d.result.reward >= 0 ? '+' : ''}${d.result.reward.toFixed(2)}</span></div>
              <div class="stat-grid-2 tnum">
                <div class="stat-tile"><span class="txt-meta subtle">交互轮数</span><span class="txt-body mono">${d.result.turns} 轮</span></div>
                <div class="stat-tile"><span class="txt-meta subtle">终局结论</span><span class="txt-meta ${ok ? 'txt-accent' : 'txt-err'}">${cnReason(d.result.reason)}</span></div>
              </div>
              <div class="choice-list">
                ${d.steps.map(s => `
                  <div class="mask-item ${s.parse_error ? 'is-err' : (s.done && ok ? 'is-on' : '')}">
                    <div class="mask-head"><span class="txt-meta mono">Turn ${s.n}</span><span class="txt-meta mono ${s.parse_error ? 'txt-err' : 'muted'}">${esc(s.action?.name || 'parse_error')}</span></div>
                    ${s.action?.arguments && Object.keys(s.action.arguments).length ? `<div class="txt-meta subtle mono">${esc(Object.values(s.action.arguments).join(' · '))}</div>` : ''}
                  </div>
                `).join('')}
              </div>
            </section>
          `;
        }).join('')}
      </div>
    ` : `
      <div class="grid-3 tnum">
        ${stageMeta.map(m => {
          const d = tMap[m.key], active = STATE.ui.s5TrajStage === m.key;
          return `
            <button class="row-option ${active ? 'active' : ''}" data-tstage="${m.key}" type="button">
              <div class="row-option-main"><span>${m.short}</span><span class="txt-meta subtle">${m.note}</span></div>
              <span class="row-option-right mono ${d.result.strict_success ? 'txt-accent' : 'txt-err'}">${active ? ICON.check : ''} ${d.result.reward >= 0 ? '+' : ''}${d.result.reward.toFixed(2)}</span>
            </button>
          `;
        }).join('')}
      </div>

      <div class="grid-2">
        <section class="vis-card">
          <div class="card-head">
            <h2 class="card-title">多轮交互时间线 (${steps.length} 轮)</h2>
            <div class="card-tools">
              <button class="icon-btn" id="pbPrev" type="button" title="上一轮" aria-label="上一轮">${ICON.skipBack}</button>
              <button class="icon-btn ${STATE.ui.s5Playing ? 'active' : ''}" id="pbToggle" type="button" title="播放或暂停" aria-label="播放控制">${STATE.ui.s5Playing ? ICON.pause : ICON.play}</button>
              <button class="icon-btn" id="pbNext" type="button" title="下一轮" aria-label="下一轮">${ICON.skipFwd}</button>
              <button class="icon-btn" id="pbReset" type="button" title="回到第 1 轮" aria-label="重置回放">${ICON.reset}</button>
            </div>
          </div>
          <div class="choice-list tnum">
            ${steps.map((s, idx) => {
              const active = idx === STATE.ui.s5TrajStep;
              const fail = !!s.parse_error || (s.done && !traj.result.strict_success);
              const argPreview = s.action?.arguments ? Object.values(s.action.arguments).join(' ') : '';
              return `
                <button class="traj-step-btn ${active ? 'active' : ''} ${fail && !active ? 'is-fail' : ''}" data-tstep="${idx}" type="button">
                  <span class="mono">Turn ${s.n} · ${esc(s.action?.name || 'parse_error')}</span>
                  <span class="txt-meta subtle">${esc(argPreview.slice(0, 18))}</span>
                </button>
              `;
            }).join('')}
          </div>
        </section>

        <section class="vis-card">
          <div class="card-head">
            <h2 class="card-title">Turn ${cur.n} 动作解剖</h2>
            <div class="card-tools">
              ${cur.observation ? `<button class="tool-btn" id="s5ObsBtn" type="button">${ICON.fileText} 页面观察原文</button>` : ''}
            </div>
          </div>
          <div class="mask-item ${cur.parse_error ? 'is-err' : 'is-on'}">
            <div class="mask-head"><span class="txt-meta ${cur.parse_error ? 'txt-err' : 'txt-accent'}">模型原始生成</span><span class="txt-meta mono subtle">${cur.done ? '终局动作' : '工具调用'}</span></div>
            <pre class="code-snippet">${esc(cur.raw)}</pre>
          </div>
          ${cur.parse_error ? `<div class="mask-item is-err"><div class="mask-head"><span class="txt-meta txt-err">协议解析失败</span><span class="status-tag err">-0.65</span></div><div class="txt-meta mono txt-err">${esc(cur.parse_error)}</div></div>` : ''}
          ${renderTerminalGates()}
        </section>
      </div>
    `}
  `;

  root.querySelector('#s5InstBtn')?.addEventListener('click', e => openSheet('obs_viewer', e.currentTarget, { forceOpen: true, payload: { title: 'Task #2449 · 用户购物指令原文', content: tMap.grpo.instruction } }));
  root.querySelector('#s5ObsBtn')?.addEventListener('click', e => openSheet('obs_viewer', e.currentTarget, { forceOpen: true, payload: { title: `Task #2449 · Turn ${cur.n} Observation v2`, content: cur.observation || '' } }));
  root.querySelectorAll('[data-tmode]').forEach(b => b.addEventListener('click', () => { stopPlayback(); STATE.ui.s5TrajCompare = b.dataset.tmode === 'compare'; renderMain(); }));
  root.querySelectorAll('[data-tstage]').forEach(b => b.addEventListener('click', () => { stopPlayback(); STATE.ui.s5TrajStage = b.dataset.tstage; STATE.ui.s5TrajStep = 0; renderMain(); }));
  root.querySelectorAll('[data-tstep]').forEach(b => b.addEventListener('click', () => { stopPlayback(); STATE.ui.s5TrajStep = +b.dataset.tstep; renderMain(); }));
  root.querySelector('#pbPrev')?.addEventListener('click', () => { stopPlayback(); STATE.ui.s5TrajStep = Math.max(0, STATE.ui.s5TrajStep - 1); renderMain(); });
  root.querySelector('#pbNext')?.addEventListener('click', () => { stopPlayback(); STATE.ui.s5TrajStep = Math.min(steps.length - 1, STATE.ui.s5TrajStep + 1); renderMain(); });
  root.querySelector('#pbReset')?.addEventListener('click', () => { stopPlayback(); STATE.ui.s5TrajStep = 0; renderMain(); });
  root.querySelector('#pbToggle')?.addEventListener('click', () => {
    if (STATE.ui.s5Playing) { stopPlayback(); renderMain(); return; }
    if (steps.length <= 1) return;
    if (STATE.ui.s5TrajStep >= steps.length - 1) STATE.ui.s5TrajStep = 0;
    STATE.ui.s5Playing = true;
    renderMain();
    playTimer = setInterval(() => {
      const len = (tMap[STATE.ui.s5TrajStage]?.steps || []).length;
      if (STATE.ui.s5TrajStep >= len - 1) { stopPlayback(); renderMain(); return; }
      STATE.ui.s5TrajStep += 1;
      renderMain();
    }, 1100);
  });
}

// ---------------- 主渲染分发与全局事件 ----------------
function renderMain() {
  const root = document.getElementById('stageRoot');
  if (!STATE.data) return;
  if (STATE.stage === '01') renderStep01(root);
  else if (STATE.stage === '02') renderStep02(root);
  else if (STATE.stage === '03') renderStep03(root);
  else if (STATE.stage === '04') renderStep04(root);
  else renderStep05(root);
  root.querySelectorAll('[data-help]').forEach(b => b.addEventListener('click', e => { e.stopPropagation(); openHelp(b.dataset.help, b); }));
}

function renderAll() {
  renderSidebar();
  renderTopbar();
  renderSheet();
  renderMain();
  renderActionBar();
}

function bindGlobal() {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === 'light' || saved === 'dark') document.documentElement.dataset.theme = saved;
  } catch {}

  document.getElementById('topConnectBtn').addEventListener('click', e => openSheet('connect', e.currentTarget));
  document.getElementById('topCliBtn').addEventListener('click', e => openSheet('cli', e.currentTarget, { cliFocus: 'all' }));
  document.getElementById('topHistBtn').addEventListener('click', e => openSheet('history', e.currentTarget));
  document.getElementById('gpuTheoryBtn').addEventListener('click', e => openSheet('theory', e.currentTarget));
  document.getElementById('sidebarMonitorBtn').addEventListener('click', e => openSheet('telemetry_detail', e.currentTarget));
  document.getElementById('sheetScrim').addEventListener('click', closeSheet);

  document.getElementById('topThemeBtn').addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem(THEME_KEY, next); } catch {}
    renderTopbar();
  });

  document.getElementById('secondaryCta').addEventListener('click', e => {
    if (STATE.stage === '03') {
      launchBackendJob('sft');
    } else if (STATE.stage === '04') {
      STATE.completed['04'] = true;
      STATE.stage = '05';
      document.getElementById('canvasScroll').scrollTop = 0;
      renderAll();
    } else if (STATE.stage === '05') {
      if (STATE.live.job.running) stopBackendJob();
      else openSheet('run_eval', e.currentTarget);
    }
  });

  document.getElementById('primaryCta').addEventListener('click', () => {
    if (STATE.stage === '04') {
      if (grpoErrors().length) return;
      launchBackendJob('grpo');
      return;
    }
    if (STATE.stage === '05') {
      stopPlayback();
      const order = ['monitor', 'compare', 'benchmark', 'trajectory'];
      const nxt = order[(order.indexOf(STATE.ui.s5Tab) + 1) % order.length];
      STATE.ui.s5Tab = nxt;
      document.getElementById('canvasScroll').scrollTop = 0;
      renderAll();
      return;
    }
    STATE.completed[STATE.stage] = true;
    const idx = STEPS.findIndex(s => s.id === STATE.stage);
    STATE.stage = STEPS[Math.min(STEPS.length - 1, idx + 1)].id;
    document.getElementById('canvasScroll').scrollTop = 0;
    renderAll();
  });

  document.addEventListener('click', e => {
    const pop = document.getElementById('infoPopover');
    if (STATE.activeHelp && !pop.contains(e.target) && !e.target.closest('[data-help]')) closeHelp();
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      if (STATE.activeHelp) closeHelp();
      else if (STATE.sheet) closeSheet();
    }
  });
}

document.addEventListener('DOMContentLoaded', async () => {
  bindGlobal();
  renderAll();
  // 自动探测同源 FastAPI 后端（若通过 uvicorn workbench.server:app 启动则自动切换至实时操控模式）
  const probed = await TRANSPORT.probeSameOrigin();
  if (probed && !probed.auth_required_401) {
    await activateLiveMode(probed);
    renderAll();
  } else if (probed && probed.auth_required_401) {
    STATE.conn.feedback = { type: 'warn', text: '检测到同源后端已启用口令保护，请输入 TUNELAB_TOKEN 后连接。' };
    openSheet('connect');
  }
});
