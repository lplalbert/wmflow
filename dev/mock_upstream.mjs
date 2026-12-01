// wmflow 站点 Edge Function 的本地 mock 上游: 校验代理注入的令牌并回显 train_start 请求体。
import http from "node:http";

const EXPECTED_TOKEN = process.env.MOCK_TOKEN ?? "test-secret-xyz";

const server = http.createServer((req, res) => {
  const send = (code, body) => {
    res.writeHead(code, { "content-type": "application/json; charset=utf-8" });
    res.end(JSON.stringify(body));
  };
  const chunks = [];
  req.on("data", (c) => chunks.push(c));
  req.on("end", () => {
    if (req.headers["x-wmflow-token"] !== EXPECTED_TOKEN) {
      return send(401, { ok: false, error: "mock: 令牌缺失或不匹配" });
    }
    const path = req.url.split("?")[0];
    if (path === "/api/recipes") return send(200, { ok: true, recipes: { "wmflow:stegastamp": { title: "StegaStamp", msg_len: 48 } } });
    if (path === "/api/modules") return send(200, { ok: true, modules: [{ id: "embed", title: "嵌入" }] });
    if (path === "/api/run_demo") return send(200, { ok: true, ber: 0.02 });
    if (path === "/api/train_start") {
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
      return send(200, { ok: true, running: true, echo: body });
    }
    if (path === "/api/train_status") return send(200, { ok: true, running: false });
    send(404, { ok: false, error: `mock: 未知接口 ${path}` });
  });
});
server.listen(7861, "127.0.0.1", () => console.log("mock upstream on 127.0.0.1:7861"));
