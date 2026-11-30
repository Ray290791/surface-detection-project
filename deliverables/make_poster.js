#!/usr/bin/env node
/*
 * Renders deliverables/poster/poster.html to:
 *   deliverables/Poster_A2.pdf          exact A2 (420 x 594 mm), vector text and graphics
 *   deliverables/Poster_A2_preview.png  quick-look preview
 *
 * Usage (from the repo root):
 *   npm install playwright pdf-lib && npx playwright install chromium   # first time only
 *   node deliverables/make_poster.js
 *
 * Chromium rounds the PDF page to 420.2 x 594.1 mm, so the page is snapped to
 * exact A2 (1190.55 x 1683.78 pt) afterwards with pdf-lib: the content stays
 * anchored top-left and only a sub-millimetre strip of blank white is trimmed.
 *
 * Edit the poster's text in deliverables/poster/poster.html (numbers for the
 * charts are in the DATA block at the bottom of that file). To fill the results
 * image slot, save deliverables/poster/result.png (or .jpg) and re-run.
 *
 * The script also checks the layout and reports any text box that overflows.
 */
const path = require("path");
const fs = require("fs");
const { chromium } = require("playwright");
const { PDFDocument } = require("pdf-lib");

const DIR = __dirname;
const SRC = path.join(DIR, "poster", "poster.html");
const PDF = path.join(DIR, "Poster_A2.pdf");
const PNG = path.join(DIR, "Poster_A2_preview.png");
const MM = 96 / 25.4; // CSS px per mm
const A2 = { w: 420 * 72 / 25.4, h: 594 * 72 / 25.4 }; // in PDF points

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width: Math.round(420 * MM), height: Math.round(594 * MM) },
    deviceScaleFactor: 1,
  });
  await page.goto("file://" + SRC, { waitUntil: "load" });
  await page.evaluate(() => document.fonts.ready);

  // Layout check: content must end inside the page and nothing may overflow its box.
  const problems = await page.evaluate(() => {
    const out = [];
    const pageEl = document.querySelector(".page");
    const pb = pageEl.getBoundingClientRect();
    const flagged = new Set();
    for (const e of pageEl.querySelectorAll("*")) {
      if (e.closest("svg") && e.tagName.toLowerCase() !== "svg") continue;
      if ([...flagged].some(f => f.contains(e))) continue;   // report the outermost offender only
      const r = e.getBoundingClientRect();
      if (r.width === 0 && r.height === 0) continue;
      if (r.bottom > pb.bottom - 1 || r.right > pb.right - 1) {
        flagged.add(e);
        out.push(`outside page: <${e.tagName.toLowerCase()} class="${e.className.baseVal ?? e.className}"> ${e.textContent.trim().slice(0, 50)}`);
      } else if (!(e instanceof SVGElement) && (e.scrollWidth > e.clientWidth + 1 || e.scrollHeight > e.clientHeight + 1)
               && getComputedStyle(e).overflow !== "visible") {
        flagged.add(e);
        out.push(`overflow: <${e.tagName.toLowerCase()} class="${e.className}"> ${e.textContent.trim().slice(0, 50)}`);
      }
    }
    // free space at the bottom of the page (positive = slack)
    const footer = document.querySelector("footer").getBoundingClientRect();
    return { out, slackMM: (pb.bottom - footer.bottom) / (96 / 25.4), interOK: document.fonts.check('16px "Inter Poster"') };
  });
  if (!problems.interOK) console.warn("WARNING: bundled Inter fonts (poster/fonts) not found; a fallback font was used.");
  problems.out.forEach(p => console.warn("LAYOUT: " + p));
  console.log(`bottom slack below footer: ${problems.slackMM.toFixed(1)} mm`);

  await page.screenshot({ path: PNG, fullPage: false });
  await page.pdf({ path: PDF, width: "420mm", height: "594mm", printBackground: true,
                   margin: { top: 0, right: 0, bottom: 0, left: 0 }, preferCSSPageSize: true });
  await browser.close();

  // Snap the page to exact A2, keeping the content anchored at the top-left corner.
  const doc = await PDFDocument.load(fs.readFileSync(PDF));
  doc.setTitle("Automated Surface Defect Detection on Ceramic Tiles");
  doc.setAuthor("Ray Kapadia");
  doc.setSubject("A2 exhibition poster");
  doc.setProducer("make_poster.js");
  doc.setCreator("make_poster.js");
  const pg = doc.getPage(0);
  const { width, height } = pg.getSize();
  if (width < A2.w - 0.01 || height < A2.h - 0.01) throw new Error(`rendered page smaller than A2: ${width} x ${height} pt`);
  pg.translateContent(0, A2.h - height);
  pg.setMediaBox(0, 0, A2.w, A2.h);
  pg.setCropBox(0, 0, A2.w, A2.h);
  pg.setTrimBox(0, 0, A2.w, A2.h);
  pg.setBleedBox(0, 0, A2.w, A2.h);
  fs.writeFileSync(PDF, await doc.save());
  console.log(`page: ${(A2.w * 25.4 / 72).toFixed(2)} x ${(A2.h * 25.4 / 72).toFixed(2)} mm (A2), rendered at ${(width * 25.4 / 72).toFixed(2)} x ${(height * 25.4 / 72).toFixed(2)} mm`);
  console.log("wrote", PDF, "and", PNG);
})();
