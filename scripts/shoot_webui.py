# 生成 site/shots/*.png：wmflow WebUI 真实界面截图（需要 webui 已在 7862 端口运行）
import pathlib
import sys

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHOTS = ROOT / "site" / "shots"
SHOTS.mkdir(exist_ok=True)
DATASET = sys.argv[1] if len(sys.argv) > 1 else None
PORT = sys.argv[2] if len(sys.argv) > 2 else "7862"
URL = f"http://127.0.0.1:{PORT}/"


def main():
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1440, "height": 1000})
        pg.goto(URL, wait_until="domcontentloaded")

        # 1) 流水线主视图（默认工作流自动运行）
        pg.wait_for_selector("#canvas .node", timeout=120000)
        pg.wait_for_function(
            "document.querySelector('#pipeStatus')"
            " && document.querySelector('#pipeStatus').textContent.includes('完成')",
            timeout=120000)
        pg.wait_for_timeout(600)
        pg.screenshot(path=str(SHOTS / "webui-main.png"))
        print("shot: webui-main.png")

        # 2) 积木链视图
        pg.click("#view-blocks")
        pg.wait_for_selector("#palette .pal-group", timeout=60000)
        pg.wait_for_timeout(600)
        pg.screenshot(path=str(SHOTS / "webui-blocks.png"))
        print("shot: webui-blocks.png")

        # 3) 训练视图：启动一次真实小训练，截 loss/BER 曲线卡片
        pg.click("#view-train")
        pg.wait_for_selector("#tFw", timeout=60000)
        pg.fill("#dsPath", DATASET or ".")
        pg.fill("#nImages", "12")
        pg.fill("#dsSize", "32")
        pg.fill("#tEpochs", "2")
        pg.fill("#tBatch", "8")
        pg.select_option("#tFw", "hidden")
        pg.click("button:has-text('\u25b6 \u5f00\u59cb\u8bad\u7ec3')")
        pg.wait_for_function(
            "document.querySelectorAll('#tChart path').length >= 2", timeout=180000)
        pg.wait_for_timeout(900)
        card = pg.locator("#tChart").locator("xpath=../..")
        card.screenshot(path=str(SHOTS / "webui-train.png"))
        print("shot: webui-train.png")
        pg.wait_for_function(
            "document.querySelector('#tProg')"
            " && document.querySelector('#tProg').textContent.includes('\\u5b8c\\u6210')",
            timeout=300000)

        # 4) 第二个配方再跑一轮，让 run 对比有两条曲线
        pg.select_option("#tFw", "stegastamp")
        pg.click("button:has-text('\u25b6 \u5f00\u59cb\u8bad\u7ec3')")
        pg.wait_for_function(
            "document.querySelector('#tLog')"
            " && document.querySelector('#tLog').textContent.includes('stegastamp')",
            timeout=60000)
        pg.wait_for_function(
            "document.querySelector('#tProg')"
            " && document.querySelector('#tProg').textContent.includes('\\u5b8c\\u6210')",
            timeout=300000)

        # 5) run 对比卡片：勾选两条可用 run
        cmp = pg.locator("#cmpRuns")
        cmp.scroll_into_view_if_needed()
        pg.wait_for_function(
            "document.querySelectorAll('#cmpRuns label').length >= 2", timeout=30000)
        pg.evaluate(
            "() => { const labels=[...document.querySelectorAll('#cmpRuns label')];"
            " labels.filter(l=>!l.querySelector('input').disabled).slice(0,2)"
            " .forEach(l=>l.querySelector('input').click()); }")
        pg.wait_for_function(
            "document.querySelectorAll('#cmpChart path').length >= 2 "
            "&& document.querySelectorAll('#cmpTable tr').length >= 3", timeout=30000)
        pg.wait_for_timeout(400)
        cmp.locator("xpath=..").screenshot(path=str(SHOTS / "webui-cmp.png"))
        print("shot: webui-cmp.png")

        b.close()


if __name__ == "__main__":
    main()
