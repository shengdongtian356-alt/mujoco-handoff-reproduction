from pathlib import Path
import json
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
def main():
    out=ROOT/'visual_qa';out.mkdir(exist_ok=True);errors=[];s=json.loads((ROOT/'confirmation_summary.json').read_text('utf8'));seed=s['representative_seed']
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1000});page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((ROOT/'report.html').as_uri());page.wait_for_function('replay.ready');assert '共享位置认证' in page.locator('h1').inner_text()
        page.locator('#handoff').click();n=page.evaluate('replay.frame');page.locator('#play').click();page.wait_for_timeout(500);assert page.evaluate('replay.frame')>n;page.locator('#play').click()
        page.locator('#depart').click();page.locator('#fov').check();page.screenshot(path=str(out/'desktop.png'),full_page=True);page.locator('.cards').screenshot(path=str(out/'replay.png'))
        page.locator('#scrub').evaluate('e=>{e.value=325;e.dispatchEvent(new Event("input"))}')
        if s['loaded']['methods']['role_minorant']['completed']:assert '旧成员已实际驶离' in page.locator('#metric_role_minorant').inner_text()
        page.locator('#fov').uncheck();page.select_option('#focus','role_minorant');assert page.locator('.cards article:visible').count()==1
        page.locator('#depart').click();page.locator('.cards').screenshot(path=str(out/'focus.png'))
        page.select_option('#focus','all');assert page.locator('.cards article:visible').count()==3;values=page.locator('#world option').evaluate_all('xs=>xs.map(x=>x.value)');assert len(values)==108
        for value in values:
            page.select_option('#world',value);page.wait_for_function('replay.ready && replay.world.seed==='+value)
            assert page.locator('.cards article').count()==3
            assert page.evaluate('Object.values(replay.world.methods).every(d=>d.requested.length===d.time.length)')
            assert page.evaluate('Object.values(replay.world.methods).every(d=>d.state.every(s=>s.every(v=>v[0]>=replay.world.view.xmin&&v[0]<=replay.world.view.xmax&&v[1]>=replay.world.view.ymin&&v[1]<=replay.world.view.ymax)))')
        page.select_option('#world',str(seed));page.wait_for_function('replay.world.seed==='+str(seed))
        links=page.locator('a').evaluate_all('xs=>xs.map(x=>x.getAttribute("href")).filter(x=>!x.startsWith("http"))');assert all((ROOT/link).exists() for link in links)
        page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(100);assert page.evaluate('document.documentElement.scrollWidth<=innerWidth');page.screenshot(path=str(out/'mobile.png'),full_page=True)
        assert not errors,errors;browser.close()
    (out/'summary.json').write_text(json.dumps(dict(valid=True,js_errors=errors,worlds=len(values),playback=True,three_methods=True,requested_actual_separated=True,local_links=True,mobile_no_overflow=True),indent=2),encoding='utf8')
    print('Confirmation visual QA PASS',flush=True)
if __name__=='__main__':main()
