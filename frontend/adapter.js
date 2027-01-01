/* Tiny Agentic RL Workbench — 通用传输适配器与权威显存公式
   支持三种无缝形态：
   1. 同源 FastAPI 后端（自动探测 /api/system 并进入实时操控态）
   2. 任意云端 GPU HTTPS 代理或 SSH 本地隧道（手动连接 + X-TuneLab-Token + Last-Event-ID 断点续传 SSE）
   3. GitHub Pages 纯静态离线浏览（加载真实冻结数据 + 与 workbench/specs.py 严格一致的显存估算公式） */

(function (root) {
  const MODEL_SPECS = {
    'qwen3-1.7b': { id: 'qwen3-1.7b', label: 'Qwen3-1.7B', path: './models/Qwen3-1.7B', params_b: 1.72, num_layers: 28, hidden_size: 2048, num_q_heads: 16, num_kv_heads: 8, head_dim: 128, weight_bf16_gb: 3.44, act_8k_gb: 8.4 },
    'qwen3-0.6b': { id: 'qwen3-0.6b', label: 'Qwen3-0.6B', path: './models/Qwen3-0.6B', params_b: 0.60, num_layers: 28, hidden_size: 1024, num_q_heads: 16, num_kv_heads: 8, head_dim: 128, weight_bf16_gb: 1.20, act_8k_gb: 4.8 },
    'custom':     { id: 'custom',     label: '自定义本地模型', path: './models/Qwen3-Custom', params_b: 1.72, num_layers: 28, hidden_size: 2048, num_q_heads: 16, num_kv_heads: 8, head_dim: 128, weight_bf16_gb: 3.44, act_8k_gb: 8.4 },
  };

  function roundTo(val, digits) {
    const f = Math.pow(10, digits);
    return Math.round((Number(val) + Number.EPSILON) * f) / f;
  }

  function estimateVram(params, gpuLimitGb = 32.0, noCkptHypothetical = false) {
    const p = params || {};
    const spec = MODEL_SPECS[p.model_id] || MODEL_SPECS['qwen3-1.7b'];
    const r = Math.max(1, parseInt(p.lora_rank, 10) || 8);
    const h = spec.hidden_size;
    const qDim = spec.num_q_heads * spec.head_dim;
    const kvDim = spec.num_kv_heads * spec.head_dim;
    const trainable = spec.num_layers * r * ((h + qDim) + (h + kvDim) + (h + kvDim) + (qDim + h));
    const ratioPct = roundTo((trainable / (spec.params_b * 1e9)) * 100.0, 2);
    const ckptMb = roundTo((trainable * 4.0) / (1024.0 * 1024.0), 1);

    const stage = p.stage === 'sft' ? 'sft' : 'grpo';
    const isGrpo = stage === 'grpo';
    const beta = Number(p.beta) || 0.0;
    const refGb = (isGrpo && beta > 0.0) ? spec.weight_bf16_gb : 0.0;
    const vModel = roundTo(spec.weight_bf16_gb + refGb, 2);
    const vOpt = roundTo(((trainable * 16.0) + 96.0 * 1024.0 * 1024.0) / Math.pow(1024.0, 3), 2);
    const ctxTokens = Math.max(256, parseInt(p.context_tokens, 10) || 8192);
    const ctxMult = Math.pow(ctxTokens / 8192.0, 1.18);
    const ckptMult = noCkptHypothetical ? 2.35 : 1.0;
    const bs = Math.max(1, parseInt(p.batch_size, 10) || 1);
    const vAct = roundTo(spec.act_8k_gb * ctxMult * ckptMult * (isGrpo ? 1.42 : 0.92) * bs, 2);
    const vSys = 1.45;
    const total = roundTo(vModel + vOpt + vAct + vSys, 2);
    const limit = roundTo(Number(gpuLimitGb) || 32.0, 2);

    let status = 'ok';
    let verdict = `在 ${limit} GB 显存预算内余量充足`;
    if (total > limit - 0.6) {
      status = 'oom';
      verdict = `预估峰值超出 ${limit} GB 显存上限`;
    } else if (total > limit - 3.0) {
      status = 'tight';
      verdict = `预估峰值接近 ${limit} GB 显存边界`;
    }

    return {
      model_id: spec.id,
      model_label: spec.label,
      stage,
      model_gb: vModel,
      opt_gb: vOpt,
      act_gb: vAct,
      sys_gb: vSys,
      total_gb: total,
      limit_gb: limit,
      status,
      verdict,
      lora: {
        rank: r,
        target_modules: ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        trainable_params: trainable,
        ratio_pct: ratioPct,
        ckpt_mb: ckptMb,
      },
    };
  }

  class WorkbenchTransport {
    constructor() {
      this.mode = 'offline';      // 'offline' | 'live'
      this.baseUrl = '';          // '' means same-origin when live
      this.token = '';            // session memory only, never persisted
      this.lastEventId = 0;
      this._es = null;
    }

    normalizeUrl(raw) {
      return String(raw || '').trim().replace(/\/+$/, '').replace(/\/api(?:\/system)?$/i, '');
    }

    endpoint(path) {
      return `${this.baseUrl}${path}`;
    }

    headers(extra = {}) {
      const h = { 'Content-Type': 'application/json', ...extra };
      if (this.token) h['X-TuneLab-Token'] = this.token;
      return h;
    }

    async request(path, opts = {}) {
      const timeoutMs = opts.timeoutMs || 8000;
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), timeoutMs);
      try {
        const res = await fetch(this.endpoint(path), {
          method: opts.method || 'GET',
          headers: this.headers(opts.headers || {}),
          body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
          signal: ctrl.signal,
        });
        const text = await res.text();
        let data = {};
        try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
        if (!res.ok) {
          const msg = data.detail || `HTTP ${res.status}`;
          const err = new Error(msg);
          err.status = res.status;
          throw err;
        }
        return data;
      } finally {
        clearTimeout(timer);
      }
    }

    async probeSameOrigin() {
      if (typeof window === 'undefined' || !window.location || window.location.protocol === 'file:') {
        return null;
      }
      const prevBase = this.baseUrl;
      this.baseUrl = '';
      try {
        const sys = await this.request('/api/system', { timeoutMs: 2200 });
        if (sys && typeof sys === 'object' && 'job' in sys) {
          this.mode = 'live';
          return sys;
        }
      } catch (err) {
        if (err && err.status === 401) {
          this.baseUrl = '';
          this.mode = 'offline';
          return { auth_required_401: true };
        }
      }
      this.baseUrl = prevBase;
      this.mode = 'offline';
      return null;
    }

    async connect(rawUrl, rawToken) {
      const clean = this.normalizeUrl(rawUrl);
      const tok = String(rawToken || '').trim();
      if (clean && !/^https?:\/\//i.test(clean)) {
        throw new Error('后端地址必须以 https:// 或 http:// 开头');
      }
      this.baseUrl = clean;
      this.token = tok;
      try {
        const sys = await this.request('/api/system', { timeoutMs: 5000 });
        if (!sys || typeof sys !== 'object' || !('job' in sys)) {
          throw new Error('目标服务不是 Tiny Agentic RL Workbench 后端');
        }
        this.mode = 'live';
        return sys;
      } catch (err) {
        this.mode = 'offline';
        this.closeStream();
        throw err;
      }
    }

    disconnect() {
      this.mode = 'offline';
      this.baseUrl = '';
      this.token = '';
      this.lastEventId = 0;
      this.closeStream();
    }

    openStream(onEvent, onError) {
      this.closeStream();
      if (this.mode !== 'live' || typeof EventSource === 'undefined') return;
      const qs = new URLSearchParams();
      if (this.token) qs.set('token', this.token);
      if (this.lastEventId > 0) qs.set('last_event_id', String(this.lastEventId));
      const suffix = qs.toString() ? `?${qs.toString()}` : '';
      const es = new EventSource(this.endpoint(`/api/jobs/stream${suffix}`));
      es.onmessage = (e) => {
        if (e.lastEventId && /^\d+$/.test(e.lastEventId)) {
          this.lastEventId = Math.max(this.lastEventId, parseInt(e.lastEventId, 10));
        }
        try {
          const ev = JSON.parse(e.data);
          if (ev._seq) this.lastEventId = Math.max(this.lastEventId, Number(ev._seq));
          onEvent(ev);
        } catch {}
      };
      es.onerror = () => {
        if (onError) onError();
      };
      this._es = es;
    }

    closeStream() {
      if (this._es) {
        try { this._es.close(); } catch {}
        this._es = null;
      }
    }
  }

  root.TinyAgenticRLAdapter = {
    MODEL_SPECS,
    estimateVram,
    WorkbenchTransport,
  };
})(typeof window !== 'undefined' ? window : globalThis);
