"""Takes the app screenshots for the report.

Needs:  pip install playwright, and Microsoft Edge
Run:    streamlit run app.py   (in one terminal)
        python -m src.screenshots   (in another)
"""
import os

from playwright.sync_api import sync_playwright

from src import config as C

URL = os.environ.get("APP_URL", "http://localhost:8501")


def main():
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")  # uses the installed Microsoft Edge
        pg = b.new_page(viewport={"width": 1100, "height": 1150})

        def shot(name):
            pg.wait_for_timeout(1200)
            pg.screenshot(path=C.FIG_DIR / f"{name}.png", full_page=True)
            print("screenshot:", name)

        pg.goto(URL)
        pg.get_by_role("button", name="Example: reveals the plot").click(timeout=60_000)
        pg.wait_for_timeout(1500)
        pg.get_by_role("button", name="Check review").click()
        pg.get_by_text("Likely contains spoilers").wait_for()
        shot("13_app_spoiler")
        pg.get_by_role("button", name="Example: no plot details").click()
        pg.wait_for_timeout(1500)
        pg.get_by_role("button", name="Check review").click()
        pg.get_by_text("No spoiler found").wait_for()
        shot("14_app_no_spoiler")
        pg.get_by_label("Film review (English)").fill("Too short")
        pg.keyboard.press("Control+Enter")
        pg.wait_for_timeout(1000)
        pg.get_by_role("button", name="Check review").click()
        pg.get_by_text("The review is too short").wait_for()
        shot("15_app_validation")
        pg.get_by_role("tab", name="Check a file").click()
        pg.locator("input[type=file]").set_input_files(C.ROOT / "samples" / "demo_reviews.csv")
        pg.get_by_text("Download results").wait_for()
        shot("16_app_file_upload")
        pg.get_by_role("tab", name="About the model").click()
        shot("17_app_about")
        pg.set_viewport_size({"width": 375, "height": 800})
        pg.wait_for_timeout(800)
        wide = pg.evaluate("document.documentElement.scrollWidth > innerWidth")
        print("sideways scroll at 375px:", wide)
        b.close()


if __name__ == "__main__":
    main()
