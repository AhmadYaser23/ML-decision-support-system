// Builds ../technical_report.pdf from cover.html and report.html.
// Needs Node with Playwright, and Python with pypdf (only to rebuild the PDF; not part of the project's requirements).
//   node build.js && python3 merge.py
const { chromium } = require('playwright');
const path = require('path');
const here = __dirname;
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + path.join(here, 'cover.html'), { waitUntil: 'networkidle' });
  await page.pdf({ path: path.join(here, 'cover.pdf'), format: 'A4', printBackground: true, preferCSSPageSize: true });
  await page.goto('file://' + path.join(here, 'report.html'), { waitUntil: 'networkidle' });
  await page.pdf({
    path: path.join(here, 'body.pdf'), format: 'A4', printBackground: true, preferCSSPageSize: true,
    displayHeaderFooter: true, headerTemplate: '<div></div>',
    footerTemplate: '<div style="width:100%; font-family: Carlito, sans-serif; font-size: 8.5pt; color: #5b6470; padding: 0 20mm; display: flex; justify-content: space-between;"><span>Predicting Late Deliveries at Checkout</span><span class="pageNumber"></span></div>',
  });
  await browser.close();
})().catch(e => { console.error(e); process.exit(1); });
