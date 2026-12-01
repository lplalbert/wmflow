// 本地全栈验证: 静态托管 site/dist + 把 /functions/v1/app/* 转发给本地 Edge Function (8001)。
// node dev/serve_site.mjs
import http from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize } from "node:path";

const ROOT = new URL("../site/dist/", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");
const FN_PORT = Number(process.env.FN_PORT ?? 8001);
const PORT = Number(process.env.PORT ?? 8901);

const MIME = { ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml" };

const server = http.createServer(async (req, res) => {
  try {
    if (req.url.startsWith("/functions/v1/app")) {
      const upstream = await fetch(`http://127.0.0.1:${FN_PORT}${req.url}`, {
        method: req.method,
        headers: { "content-type": req.headers["content-type"] ?? "" },
        body: req.method === "POST" ? await readBody(req) : undefined,
      });
      res.writeHead(upstream.status, { "content-type": upstream.headers.get("content-type") ?? "application/json" });
      res.end(Buffer.from(await upstream.arrayBuffer()));
      return;
    }
    let p = normalize(decodeURIComponent(new URL(req.url, "http://x").pathname)).replace(/^([A-Za-z]:)?[\\/]+/, "");
    if (!p || p.endsWith("/")) p += "index.html";
    const file = join(ROOT, p);
    const data = await readFile(file);
    res.writeHead(200, { "content-type": MIME[extname(file)] ?? "application/octet-stream" });
    res.end(data);
  } catch {
    res.writeHead(404);
    res.end("not found");
  }
});

function readBody(req) {
  return new Promise((resolve) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => resolve(Buffer.concat(chunks)));
  });
}

server.listen(PORT, "127.0.0.1", () => console.log(`site+proxy on http://127.0.0.1:${PORT} (fn on ${FN_PORT})`));
