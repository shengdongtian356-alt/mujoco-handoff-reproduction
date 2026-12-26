from pathlib import Path
import json
from playwright.sync_api import sync_playwright
from core import ROOT,save

def main():
    out=ROOT/'visual_qa';out.mkdir(exist_ok=True);errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True)
        page=browser.new_page(viewport={'width':1440,'height':1050})
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((ROOT/'report.html').as_uri());page.wait_for_timeout(100)
        assert page.locator('h1').inner_text().startswith('车辆位置必须一致')
        page.locator('#handoff').click();before=page.evaluate('replay.frame')
        page.locator('#play').click();page.wait_for_timeout(350);assert page.evaluate('replay.frame')>before
        page.locator('#play').click();page.locator('#fov').check();page.locator('#trails').uncheck()
        page.locator('#scrub').evaluate('e=>{e.value=650;e.dispatchEvent(new Event("input"))}')
        assert '已释放并实际驶离' in page.locator('#metrics').inner_text()
        numeric=page.evaluate('({alpha:replay.data.alpha[replay.frame],support:replay.data.support[replay.frame],departed_y:replay.data.state[replay.frame][5][1]})')
        assert numeric['alpha']==1 and abs(numeric['departed_y'])>14
        page.locator('#trails').check();page.locator('#fov').uncheck()
        page.evaluate('replay.setFrame(Math.round(replay.data.summary.release_time/.1))')
        assert '已释放，正在驶离' in page.locator('#metrics').inner_text()
        page.evaluate('replay.setFrame(Math.round((replay.data.summary.release_time+8)/.1))')
        page.screenshot(path=str(out/'desktop.png'),full_page=True)
        page.locator('#scene').screenshot(path=str(out/'scene.png'))
        links=page.locator('a').evaluate_all('els=>els.map(e=>e.getAttribute("href"))')
        missing=[x for x in links if not x.startswith('http') and not (ROOT/x).exists() and not x.endswith('_release.zip')]
        assert not missing,missing
        page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(100)
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        page.screenshot(path=str(out/'mobile.png'),full_page=True);assert not errors,errors
        browser.close()
    save(out/'summary.json',dict(valid=True,js_errors=errors,playback_works=True,release_is_true_departure=numeric,
        local_links_present_except_pending_release=True,mobile_no_overflow=True))
    print('Playback, actual departure, controls, local links and mobile layout passed')

if __name__=='__main__':main()
