import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from playwright.sync_api import sync_playwright

def main():
    out=ROOT/'visual_qa';out.mkdir(exist_ok=True);errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True)
        page=browser.new_page(viewport={'width':1500,'height':1050});page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((ROOT/'report.html').as_uri());page.wait_for_function('window.replay && replay.ready')
        seed=page.evaluate('WORLD.seed');assert page.locator('canvas').count()==10
        before=page.evaluate('replay.frame');page.locator('#play').click();page.wait_for_timeout(500);assert page.evaluate('replay.frame')>before;page.locator('#play').click()
        page.locator('#depart').click();assert '旧成员已实际驶离' in page.locator('#metric_hybrid').inner_text()
        page.locator('#handoff').click();assert page.evaluate('replay.frame')==50
        page.locator('#fov').check();page.locator('#trails').uncheck();page.locator('#trails').check();page.locator('#fov').uncheck()
        page.locator('#scrub').evaluate('e=>{e.value=325;e.dispatchEvent(new Event("input"))}');assert page.evaluate('replay.frame')==325
        page.locator('#world').select_option(index=0);page.wait_for_function('replay.ready && WORLD.seed===+document.querySelector("#world").value');assert page.evaluate('WORLD.seed')!=seed
        page.locator('#world').select_option(str(seed));page.wait_for_function('replay.ready && WORLD.seed===+document.querySelector("#world").value');page.locator('#depart').click()
        page.screenshot(path=str(out/'desktop.png'),full_page=True);page.locator('.cards').screenshot(path=str(out/'paired_scenes.png'))
        page.locator('details').evaluate('e=>e.open=true')
        links=page.locator('a').evaluate_all('es=>es.map(e=>e.getAttribute("href"))');missing=[x for x in links if not x.startswith('http') and not (ROOT/x).exists()];assert not missing,missing
        page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(100);assert page.evaluate('document.documentElement.scrollWidth<=innerWidth');page.screenshot(path=str(out/'mobile.png'),full_page=True)
        assert not errors,errors;browser.close()
    save(out/'summary.json',dict(valid=True,js_errors=errors,playback=True,world_switch=True,actual_departure_label=True,mobile_no_overflow=True,all_links_present=True,representative_world=seed));print('Visualization QA PASS')

if __name__=='__main__':main()
