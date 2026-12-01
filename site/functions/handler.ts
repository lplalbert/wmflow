// Qoder Sites Edge Function: 把 /api/* 反向代理到 wmflow 训练服务器。
//
// 安全边界（站点公开、上游是真实算力服务器）:
//  1. 服务端令牌只存在云 Secret (WMFLOW_UPSTREAM_TOKEN), 由本函数注入,
//     浏览器永远拿不到; 浏览器自带的 X-Wmflow-Token 一律忽略。
//  2. 只放行上游 OPS 注册表里的接口, 其余 404。
//  3. 按访问者 IP 限流; train_start 单独更严 (3 次 / 5 分钟) 且钳制全部
//     训练参数 (epochs/图像数/尺寸/批大小等), 防公开站点烧穿上游算力。
//  4. 请求体 ≤256KB、上游响应 ≤8MB、超时兜底, 出错只回稳定的应用错误码,
//     不回显环境变量或上游异常细节。

const UPSTREAM = Deno.env.get("WMFLOW_UPSTREAM") ?? "http://222.20.98.60:7860";
const TOKEN = Deno.env.get("WMFLOW_UPSTREAM_TOKEN") ?? "";

const OPS = new Set([
  "modules", "recipes", "build", "swap", "prompt", "apply_reply",
  "forward", "run_demo", "trace", "fs", "train_start", "train_status",
  "train_stop", "runs", "runs_list", "components", "assemble",
  "recipe_save", "recipe_list", "recipe_get", "recipe_delete",
  "recipe_export", "recipe_import",
]);

const MAX_BODY = 256 * 1024;
const MAX_RESP = 8 * 1024 * 1024;
const GENERAL_RATE = { count: 60, windowMs: 60_000 };
const TRAIN_RATE = { count: 3, windowMs: 5 * 60_000 };

const hits = new Map<string, number[]>();

type ServeInfo = { remoteAddr?: { hostname?: string } };

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
      "x-content-type-options": "nosniff",
    },
  });
}

function clientIp(req: Request, info?: ServeInfo): string {
  const xff = req.headers.get("x-forwarded-for");
  if (xff) {
    const first = xff.split(",")[0]?.trim();
    if (first) return first;
  }
  return info?.remoteAddr?.hostname || "unknown";
}

function rateLimited(key: string, rule: { count: number; windowMs: number }): boolean {
  const now = Date.now();
  const arr = (hits.get(key) ?? []).filter((t) => now - t < rule.windowMs);
  if (arr.length >= rule.count) {
    hits.set(key, arr);
    return true;
  }
  arr.push(now);
  hits.set(key, arr);
  return false;
}

function clampInt(v: unknown, def: number, min: number, max: number): number {
  const n = Number(v);
  if (!Number.isFinite(n)) return def;
  return Math.min(max, Math.max(min, Math.trunc(n)));
}

function clampNum(v: unknown, def: number, min: number, max: number): number {
  const n = Number(v);
  if (!Number.isFinite(n)) return def;
  return Math.min(max, Math.max(min, n));
}

function clampStr(v: unknown, maxLen: number): string {
  const s = String(v ?? "");
  return s.slice(0, maxLen);
}

function sanitizeTrainBody(body: Record<string, unknown>): Record<string, unknown> {
  const attacks = Array.isArray(body.attacks)
    ? body.attacks.map((a) => clampStr(a, 64)).slice(0, 12)
    : [];
  return {
    dataset_path: clampStr(body.dataset_path, 512),
    n_images: clampInt(body.n_images, 8, 1, 32),
    size: clampInt(body.size, 128, 16, 128),
    framework: clampStr(body.framework, 128),
    epochs: clampInt(body.epochs, 1, 1, 8),
    batch_size: clampInt(body.batch_size, 4, 1, 32),
    lr: clampNum(body.lr, 1e-3, 1e-6, 1e-1),
    strength: clampNum(body.strength, 1, 0.1, 8),
    w_img: clampNum(body.w_img, 1, 0, 100),
    w_msg: clampNum(body.w_msg, 1, 0, 100),
    seed: clampInt(body.seed, 0, 0, 2_147_483_647),
    val_ratio: clampNum(body.val_ratio, 0.1, 0, 0.5),
    attacks,
  };
}

export function handler(req: Request, info?: ServeInfo): Response | Promise<Response> {
  const url = new URL(req.url);
  const at = url.pathname.lastIndexOf("/api");
  if (at < 0) return json({ ok: false, error: "未知接口" }, 404);
  const suffix = url.pathname.slice(at + 4).replace(/^\/+/, "");
  const op = suffix.split("/")[0];
  if (!OPS.has(op)) return json({ ok: false, error: `未知接口 ${op}` }, 404);

  if (req.method !== "GET" && req.method !== "POST") {
    return json({ ok: false, error: "仅支持 GET/POST" }, 405);
  }

  if (!TOKEN) return json({ ok: false, error: "service_not_configured" }, 503);

  const ip = clientIp(req, info);
  if (rateLimited(`ip:${ip}`, GENERAL_RATE)) {
    return json({ ok: false, error: "请求过于频繁, 请稍后再试" }, 429);
  }
  if (op === "train_start" && rateLimited(`train:${ip}`, TRAIN_RATE)) {
    return json({ ok: false, error: "训练启动过于频繁, 请 5 分钟后再试" }, 429);
  }

  const upstreamPath = `/api/${suffix}${url.search}`;
  // 上游是 Python http.server (默认 backlog=5), 页面首爆的并发请求偶发连接被拒;
  // 幂等 GET 重试一次, 写操作绝不重放。
  const HEAVY = new Set(["run_demo", "build", "forward", "trace", "assemble"]);

  const handleBody = async (): Promise<string | null> => {
    if (req.method !== "POST") return null;
    const len = Number(req.headers.get("content-length") ?? 0);
    if (len > MAX_BODY) throw new Error("body_too_large");
    const text = await req.text();
    if (text.length > MAX_BODY) throw new Error("body_too_large");
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(text);
    } catch {
      throw new Error("bad_json");
    }
    if (op === "train_start") parsed = sanitizeTrainBody(parsed);
    return JSON.stringify(parsed);
  };

  const forwardOnce = (bodyStr: string | null) => {
    const headers = new Headers();
    headers.set("X-Wmflow-Token", TOKEN);
    if (bodyStr !== null) headers.set("Content-Type", "application/json");
    const timeoutMs = op === "train_start" ? 45_000 : HEAVY.has(op) ? 60_000 : 20_000;
    return fetch(`${UPSTREAM}${upstreamPath}`, {
      method: req.method,
      headers,
      body: bodyStr ?? undefined,
      signal: AbortSignal.timeout(timeoutMs),
    });
  };

  return handleBody()
    .then(async (bodyStr) => {
      try {
        return await forwardOnce(bodyStr);
      } catch (err) {
        if (req.method !== "GET" || String((err as Error)?.name ?? "").includes("Timeout")) throw err;
        await new Promise((r) => setTimeout(r, 250));
        return forwardOnce(bodyStr);
      }
    })
    .then(async (resp) => {
      const buf = await resp.arrayBuffer();
      if (buf.byteLength > MAX_RESP) {
        return json({ ok: false, error: "上游响应过大" }, 502);
      }
      return new Response(buf, {
        status: resp.status,
        headers: {
          "content-type": "application/json; charset=utf-8",
          "cache-control": "no-store",
          "x-content-type-options": "nosniff",
        },
      });
    })
    .catch((err) => {
      const name = String(err?.name ?? "");
      const msg = String(err?.message ?? "");
      if (msg === "body_too_large") return json({ ok: false, error: "请求体过大" }, 413);
      if (msg === "bad_json") return json({ ok: false, error: "请求体不是合法 JSON" }, 400);
      if (name.includes("Timeout")) return json({ ok: false, error: "上游超时, 请稍后重试" }, 504);
      return json({ ok: false, error: "上游不可达" }, 502);
    });
}
