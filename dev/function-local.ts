// 本地运行站点 Edge Function (不进入发布包): deno run --allow-net --allow-env dev/function-local.ts
import { handler } from "../site/functions/handler.ts";

Deno.serve({ hostname: "127.0.0.1", port: Number(Deno.env.get("PORT") ?? 8001) }, handler);
