"""Print the actual HTML deck to PDF using Chromium; check layout before export."""
import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--browser', help='Optional Chromium executable path')
    args = parser.parse_args()
    with sync_playwright() as p:
        options = {'headless': True}
        if args.browser:
            options['executable_path'] = args.browser
        browser = p.chromium.launch(**options)
        page = browser.new_page(viewport={'width': 1280, 'height': 720})
        page.goto((ROOT / 'slides.html').as_uri())
        page.evaluate('document.fonts.ready')
        if not page.evaluate("document.fonts.check('32px Shantell')"):
            raise RuntimeError('Embedded Shantell Sans font did not load')
        page.emulate_media(media='print')
        problems = page.evaluate('''() => [...document.querySelectorAll('.slide')].flatMap((slide,i) => {
            const bounds=slide.getBoundingClientRect();
            return [...slide.querySelectorAll('h1,h2,p,li,table,pre,.panel,.chart,.pipeline')].filter(e=>{
                const b=e.getBoundingClientRect();
                return b.bottom>bounds.bottom-60 || b.right>bounds.right-30 ||
                    (getComputedStyle(e).overflowY==='hidden' && e.scrollHeight>e.clientHeight+2);
            }).map(e=>({slide:i+1,text:e.textContent.slice(0,100)}));
        })''')
        if problems:
            raise RuntimeError(f'Slide overflow: {problems}')
        page.pdf(path=str(ROOT/'slides.pdf'), width='1920px', height='1080px',
                 print_background=True, prefer_css_page_size=True)
        preview = ROOT/'artifacts/slides-preview'
        preview.mkdir(parents=True, exist_ok=True)
        for i, slide in enumerate(page.locator('.slide').all()):
            slide.screenshot(path=str(preview/f'{i+1:02}.png'))
        page.emulate_media(media='screen')
        for width,height in [(1280,720),(390,844)]:
            page.set_viewport_size({'width':width,'height':height})
            page.screenshot(path=str(preview/f'viewport-{width}.png'))
        browser.close()
    print('Exported slides.pdf from slides.html; slide bounds checked.')

if __name__ == '__main__':
    main()
