import os
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.getenv("CHROME"), args=["--no-sandbox"])
    page = b.new_page(viewport={"width": 1300, "height": 980})
    page.set_default_timeout(60000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("ECOTWIN_URL","http://127.0.0.1:8000"))
    page.wait_for_selector("button.on:enabled")
    for name in ["fixed", "ppo", "dqn"]:
        page.locator("select").select_option(name)
        page.get_by_label("Duration (s)").fill("100")
        page.get_by_text("Start simulation").click()
        page.get_by_text("Pause", exact=True).wait_for()
        page.wait_for_selector(".signal")
        page.get_by_text("Pause", exact=True).click()
        page.get_by_text("Resume").click()
        page.wait_for_function(
            "document.querySelector('.row b').innerText.includes(' 70 s') || parseInt(document.querySelector('.row b').innerText.split('·')[1])>=70"
        )
        page.screenshot(path="reports/browser_" + name + ".png", full_page=True)
        page.get_by_text("Complete", exact=True).wait_for()
        print(name, page.locator(".metrics").inner_text(), flush=True)
    for tab in ["Benchmarks", "Training", "History"]:
        page.get_by_text(tab, exact=True).first.click()
        print(tab, page.locator("article").first.inner_text()[:90], flush=True)
    assert not errors, errors
    b.close()
