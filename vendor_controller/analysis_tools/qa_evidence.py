from pathlib import Path
import json
from playwright.sync_api import sync_playwright

root=Path(__file__).resolve().parents[1]
def main():
    out=root/'visual_qa';out.mkdir(exist_ok=True);errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1024});page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((root/'report.html').as_uri());page.wait_for_function('replay.ready')
        assert '为什么保留共享几何关系' in page.locator('h1').inner_text()
        page.locator('#angle').evaluate('e=>{e.value=180;e.dispatchEvent(new Event("input"))}')
        page.locator('#handoff').click();frame=page.evaluate('replay.frame');page.locator('#play').click();page.wait_for_timeout(500);assert page.evaluate('replay.frame')>frame;page.locator('#play').click()
        page.locator('#depart').click();page.locator('#fov').check();page.locator('#trails').uncheck()
        page.screenshot(path=str(out/'desktop.png'),full_page=True)
        page.locator('#scrub').evaluate('e=>{e.value=325;e.dispatchEvent(new Event("input"))}')
        assert '旧成员已实际驶离' in page.locator('#metric_box_warm').inner_text()
        page.locator('#fov').uncheck();page.locator('#trails').check()
        values=page.locator('#world option').evaluate_all('xs=>xs.map(x=>x.value)')
        for value in values:
            page.select_option('#world',value);page.wait_for_function('replay.world.seed==='+value)
        local=page.locator('a').evaluate_all('xs=>xs.map(x=>x.getAttribute("href")).filter(x=>!x.startsWith("http"))')
        assert all((root/link).exists() for link in local)
        page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(100);assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(out/'mobile.png'),full_page=True);assert not errors,errors;browser.close()
    (out/'summary.json').write_text(json.dumps(dict(valid=True,js_errors=errors,all_worlds_loaded=len(values),playback=True,geometry_slider=True,local_links=True,mobile_no_overflow=True),indent=2),encoding='utf8')
    print('Report visual and control QA PASS')

if __name__=='__main__':main()
