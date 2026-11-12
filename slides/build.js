// Builds docs/SLIDES.pptx from slides/content.json (written by scripts/make_slides.py, which reads every number
// from results/facts.json). Run through `python scripts/make_slides.py`.
// Optional arguments: node build.js <content.json> <out.pptx> (used by scripts/make_approval_deck.py).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const C = JSON.parse(fs.readFileSync(process.argv[2] || path.join(__dirname, "content.json"), "utf8"));
const OUT = process.argv[3] || path.join(__dirname, "..", "docs", "SLIDES.pptx");
const INK = "1B2A34", TEAL = "127C7C", AMBER = "D9902B", GREY = "5B6770", TINT = "EEF3F4", WHITE = "FFFFFF";
const HEAD = "Cambria", BODY = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";   // 10 x 5.625 in
pres.title = "Scaling Laws in Miniature";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.5, w: 8.8, h: 1.1, fontFace: HEAD, fontSize: 40, bold: true, color: WHITE, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.75, w: 8.4, h: 1.1, fontFace: BODY, fontSize: 18, color: "CFE3E3", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: WHITE },
  margin: [0.5, 0.5, 0.5, 0.5],
  slideNumber: { x: 9.2, y: 5.25, w: 0.5, h: 0.25, fontFace: BODY, fontSize: 9, color: GREY },
  objects: [
    { text: { text: "Scaling Laws in Miniature", options: { x: 0.5, y: 5.25, w: 4, h: 0.25, fontFace: BODY, fontSize: 9, color: GREY, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.8, fontFace: HEAD, fontSize: 22, bold: true, color: INK, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT_DARK",
  background: { color: INK },
  margin: [0.5, 0.5, 0.5, 0.5],
  slideNumber: { x: 9.2, y: 5.25, w: 0.5, h: 0.25, fontFace: BODY, fontSize: 9, color: "9FB7B9" },
  objects: [
    { text: { text: "Scaling Laws in Miniature", options: { x: 0.5, y: 5.25, w: 4, h: 0.25, fontFace: BODY, fontSize: 9, color: "9FB7B9", margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.8, fontFace: HEAD, fontSize: 22, bold: true, color: WHITE, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});

let lastSection = null;
function newSlide(master, section) {
  if (section && section !== lastSection) { pres.addSection({ title: section }); lastSection = section; }
  return pres.addSlide({ masterName: master, sectionTitle: section || undefined });
}
function bullets(items, size, opts = {}) {
  return items.map((t, i) => ({ text: t, options: { bullet: !opts.noBullet, breakLine: i < items.length - 1, paraSpaceAfter: 6, fontSize: size, fontFace: opts.mono ? "Consolas" : BODY, color: opts.color || INK } }));
}
function note(slide, text, y = 4.65) {
  if (!text) return;
  slide.addText(text, { x: 0.5, y, w: 9.0, h: 0.5, fontSize: 11, italic: true, color: GREY, fontFace: BODY, isTextBox: true, margin: 0, valign: "top" });
}

let idx = 0;
for (const s of C.slides) {
  idx += 1;
  if (s.layout === "TITLE") {
    const sl = newSlide("TITLE_DARK", "Title");
    sl.addText(s.title, { placeholder: "title" });
    sl.addText(s.subtitle, { placeholder: "body" });
    sl.addText(s.footer, { x: 0.6, y: 4.6, w: 8.8, h: 0.4, fontSize: 12, color: "9FB7B9", fontFace: BODY, isTextBox: true, margin: 0 });
    continue;
  }
  if (s.layout === "TITLE_FULL") {          // title slide with students, guide and institute (department guideline 5)
    const sl = newSlide("TITLE_DARK", "Title");
    if (s.logo) sl.addImage({ path: s.logo, x: 0.6, y: 0.35, w: 0.75, h: 0.74, objectName: "logo" });
    sl.addText(s.institute, { x: 1.5, y: 0.42, w: 8.0, h: 0.6, fontSize: 12, color: "CFE3E3", fontFace: BODY, isTextBox: true, margin: 0, valign: "middle" });
    sl.addText(s.title, { x: 0.6, y: 1.25, w: 8.8, h: 0.8, fontFace: HEAD, fontSize: 36, bold: true, color: WHITE, isTextBox: true, margin: 0, valign: "bottom" });
    sl.addText(s.subtitle, { x: 0.6, y: 2.08, w: 8.8, h: 0.5, fontSize: 17, color: "CFE3E3", fontFace: BODY, isTextBox: true, margin: 0, valign: "top" });
    sl.addShape(pres.shapes.LINE, { x: 0.6, y: 2.78, w: 1.2, h: 0, line: { color: AMBER, width: 2.5 } });
    [["Submitted by", s.students, 0.6, 4.6], ["Under the guidance of", s.guide, 5.4, 4.0]].forEach(([h, lines, x, w]) => {
      sl.addText(h.toUpperCase(), { x, y: 3.0, w, h: 0.3, fontSize: 10, bold: true, color: "8FD3D3", fontFace: BODY, charSpacing: 2, isTextBox: true, margin: 0 });
      sl.addText(lines.map((t, i) => ({ text: t, options: { breakLine: i < lines.length - 1 } })),
        { x, y: 3.32, w, h: 1.1, fontSize: 13, color: WHITE, fontFace: BODY, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 3 });
    });
    sl.addText(s.footer, { x: 0.6, y: 4.85, w: 8.8, h: 0.35, fontSize: 11, color: "9FB7B9", fontFace: BODY, isTextBox: true, margin: 0 });
    if (s.notes) sl.addNotes(s.notes);
    continue;
  }
  const dark = s.section === "Conclusion";
  const sl = newSlide(dark ? "CONTENT_DARK" : "CONTENT", s.section);
  sl.addText(s.title, { placeholder: "title" });
  const txt = dark ? WHITE : INK;
  if (s.kicker) sl.addText(s.kicker.toUpperCase(), { x: 0.5, y: 0.12, w: 9.0, h: 0.22, fontSize: 9.5, bold: true, color: dark ? "8FD3D3" : TEAL, fontFace: BODY, charSpacing: 2, isTextBox: true, margin: 0 });
  if (s.notes) sl.addNotes(s.notes);
  const imgBox = (path, x, y, w, h) => sl.addImage({ path, x, y, w, h, sizing: { type: "contain", w, h } });
  const bulletBox = (items, x, y, w, h, size = 15) => sl.addText(bullets(items, size, { color: txt }), { x, y, w, h, isTextBox: true, margin: 0, valign: "top" });

  if (s.layout === "STATS") {
    const n = s.stats.length, gap = 0.25, w = (9.0 - gap * (n - 1)) / n;
    s.stats.forEach((st, i) => {
      const x = 0.5 + i * (w + gap);
      sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.35, w, h: 2.6, fill: { color: TINT }, line: { color: TINT }, rectRadius: 0.08, objectName: `card${i}` });
      sl.addText(st.big, { x: x + 0.15, y: 1.5, w: w - 0.3, h: 1.0, fontFace: HEAD, fontSize: 36, bold: true, color: i === 1 ? AMBER : TEAL, isTextBox: true, margin: 0, valign: "middle" });
      sl.addText(st.label, { x: x + 0.15, y: 2.55, w: w - 0.3, h: 1.3, fontSize: 12, color: INK, fontFace: BODY, isTextBox: true, margin: 0, valign: "top" });
    });
    note(sl, s.note, 4.2);
  } else if (s.layout === "TWO") {
    [["left_head", "left", 0.5], ["right_head", "right", 5.15]].forEach(([h, b, x]) => {
      sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.3, w: 4.35, h: 3.2, fill: { color: dark ? "26394A" : TINT }, line: { color: dark ? "26394A" : TINT }, rectRadius: 0.08 });
      sl.addText(s[h], { x: x + 0.2, y: 1.42, w: 3.95, h: 0.5, fontFace: HEAD, fontSize: 15, bold: true, color: dark ? "8FD3D3" : TEAL, isTextBox: true, margin: 0, valign: "middle" });
      sl.addText(bullets(s[b], s.mono ? 11 : 14, { mono: s.mono, noBullet: s.mono, color: txt }), { x: x + 0.2, y: 1.98, w: 3.95, h: 2.4, isTextBox: true, margin: 0, valign: "top" });
    });
    note(sl, s.note, 4.65);
  } else if (s.layout === "CHART") {
    const ch = s.chart;
    const data = ch.series.map(([name, values]) => ({ name, labels: ch.labels, values }));
    const stacked = ch.type === "stackedbar";
    sl.addChart(pres.charts.BAR, data, {
      x: 0.5, y: 1.25, w: 5.5, h: 3.5, barDir: "col", barGrouping: stacked ? "stacked" : "clustered",
      chartColors: stacked ? [TEAL, AMBER, GREY] : [TEAL], showTitle: true, title: ch.title, titleFontSize: 12, titleColor: INK, titleFontFace: BODY,
      showLegend: stacked, legendPos: "b", legendFontSize: 10, legendFontFace: BODY,
      showValue: !stacked, dataLabelFormatCode: ch.fmt || "0.00", dataLabelPosition: stacked ? "ctr" : "outEnd", dataLabelFontSize: 9, dataLabelColor: stacked ? WHITE : INK, dataLabelFontFace: BODY,
      catAxisLabelColor: GREY, valAxisLabelColor: GREY, catAxisLabelFontSize: 10, valAxisLabelFontSize: 9, catAxisLabelFontFace: BODY, valAxisLabelFontFace: BODY,
      valGridLine: { color: "DDE3E6", size: 0.5 }, catGridLine: { style: "none" },
      valAxisMinVal: ch.type === "bar" && Math.min(...ch.series[0][1]) > 1 ? Math.floor(Math.min(...ch.series[0][1]) * 10) / 10 - 0.1 : undefined,
      valAxisMaxVal: stacked ? 100 : undefined, valAxisLabelFormatCode: ch.axisFmt || "General",
    });
    sl.addText(bullets(s.side, 14), { x: 6.3, y: 1.35, w: 3.2, h: 3.4, isTextBox: true, margin: 0, valign: "top" });
  } else if (s.layout === "IMAGE") {
    sl.addImage({ path: s.image, x: 0.9, y: 1.15, w: 8.2, h: 3.45, sizing: { type: "contain", w: 8.2, h: 3.45 } });
    note(sl, s.caption, 4.7);
  } else if (s.layout === "TWOIMG") {
    sl.addImage({ path: s.images[0], x: 0.5, y: 1.2, w: 3.6, h: 3.3, sizing: { type: "contain", w: 3.6, h: 3.3 } });
    sl.addImage({ path: s.images[1], x: 4.3, y: 1.2, w: 5.2, h: 3.3, sizing: { type: "contain", w: 5.2, h: 3.3 } });
    note(sl, s.caption, 4.65);
  } else if (s.layout === "STEPS") {
    const n = s.steps.length, gap = 0.12, w = (9.0 - gap * (n - 1)) / n;
    s.steps.forEach((st, i) => {
      const x = 0.5 + i * (w + gap);
      sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.3, w, h: 3.15, fill: { color: TINT }, line: { color: TINT }, rectRadius: 0.08, objectName: `step${i}` });
      sl.addShape(pres.shapes.OVAL, { x: x + 0.15, y: 1.45, w: 0.48, h: 0.48, fill: { color: i === n - 1 ? AMBER : TEAL }, line: { color: i === n - 1 ? AMBER : TEAL }, objectName: `num${i}` });
      sl.addText(String(i + 1), { x: x + 0.15, y: 1.45, w: 0.48, h: 0.48, fontFace: HEAD, fontSize: 16, bold: true, color: WHITE, align: "center", valign: "middle", isTextBox: true, margin: 0 });
      sl.addText(st.head, { x: x + 0.12, y: 2.02, w: w - 0.24, h: 0.62, fontFace: HEAD, fontSize: 12.5, bold: true, color: INK, isTextBox: true, margin: 0, valign: "top" });
      sl.addText(st.text, { x: x + 0.12, y: 2.68, w: w - 0.24, h: 1.7, fontFace: BODY, fontSize: 11.5, color: INK, isTextBox: true, margin: 0, valign: "top" });
    });
    note(sl, s.note, 4.62);
  } else if (s.layout === "FEATURES") {
    const cols = s.cols || 4, rowsN = Math.ceil(s.cards.length / cols), gap = 0.15;
    const w = (9.0 - gap * (cols - 1)) / cols, h = (3.7 - gap * (rowsN - 1)) / rowsN;
    s.cards.forEach((cd, i) => {
      const x = 0.5 + (i % cols) * (w + gap), y = 1.25 + Math.floor(i / cols) * (h + gap);
      sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: TINT }, line: { color: TINT }, rectRadius: 0.08, objectName: `feat${i}` });
      sl.addShape(pres.shapes.RECTANGLE, { x, y: y + 0.12, w: 0.06, h: 0.42, fill: { color: TEAL }, line: { color: TEAL }, objectName: `featbar${i}` });
      sl.addText(cd.head, { x: x + 0.18, y: y + 0.08, w: w - 0.3, h: 0.5, fontFace: HEAD, fontSize: 12.5, bold: true, color: TEAL, isTextBox: true, margin: 0, valign: "middle" });
      sl.addText(cd.text, { x: x + 0.18, y: y + 0.6, w: w - 0.3, h: h - 0.68, fontFace: BODY, fontSize: 11.5, color: INK, isTextBox: true, margin: 0, valign: "top" });
    });
    note(sl, s.note, 4.7);
  } else if (s.layout === "BULLETS_IMG") {      // bullets on one side, a figure on the other
    const right = s.imageSide !== "left", iw = s.imageW || 5.0, bw = 9.0 - iw - 0.35;
    const ix = right ? 0.5 + bw + 0.35 : 0.5, bx = right ? 0.5 : 0.5 + iw + 0.35;
    imgBox(s.image, ix, 1.2, iw, s.caption ? 3.25 : 3.6);
    if (s.caption) sl.addText(s.caption, { x: ix, y: 4.5, w: iw, h: 0.45, fontSize: 10, italic: true, color: GREY, fontFace: BODY, isTextBox: true, margin: 0, valign: "top" });
    bulletBox(s.bullets, bx, 1.3, bw, 3.6, s.size || 15);
  } else if (s.layout === "BULLETS_CHART") {
    const ch = s.chart;
    bulletBox(s.bullets, 0.5, 1.3, 4.3, 3.6, s.size || 15);
    sl.addChart(pres.charts.BAR, [{ name: ch.series, labels: ch.labels, values: ch.values }], {
      x: 5.0, y: 1.15, w: 4.5, h: 3.75, barDir: "bar", chartColors: ch.colors || [TEAL], showTitle: true, title: ch.title, titleFontSize: 11,
      titleColor: INK, titleFontFace: BODY, showLegend: false, showValue: true, dataLabelFormatCode: ch.fmt || "0.00",
      dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: INK, dataLabelFontFace: BODY,
      catAxisLabelColor: INK, valAxisLabelColor: GREY, catAxisLabelFontSize: 9.5, valAxisLabelFontSize: 9, catAxisLabelFontFace: BODY,
      valAxisLabelFontFace: BODY, valGridLine: { color: "DDE3E6", size: 0.5 }, catGridLine: { style: "none" }, valAxisMinVal: 0,
      valAxisMaxVal: ch.max || 1, valAxisLabelFormatCode: "0.0", catAxisOrientation: "maxMin", varyColors: !!ch.colors });
    if (s.caption) sl.addText(s.caption, { x: 5.0, y: 4.9, w: 4.5, h: 0.3, fontSize: 9.5, italic: true, color: GREY, fontFace: BODY, isTextBox: true, margin: 0 });
  } else if (s.layout === "IMG_STATS") {          // a figure on the left, a stack of key numbers on the right
    imgBox(s.image, 0.5, 1.15, 5.4, 3.5);
    s.stats.forEach((st, i) => {
      const y = 1.2 + i * 0.95;
      sl.addText(st.big, { x: 6.2, y, w: 3.3, h: 0.5, fontFace: HEAD, fontSize: st.size || 26, bold: true, color: i === 0 ? AMBER : TEAL, isTextBox: true, margin: 0, valign: "bottom" });
      sl.addText(st.label, { x: 6.2, y: y + 0.5, w: 3.3, h: 0.42, fontSize: 11, color: INK, fontFace: BODY, isTextBox: true, margin: 0, valign: "top" });
    });
    if (s.caption) sl.addText(s.caption, { x: 0.5, y: 4.68, w: 5.4, h: 0.4, fontSize: 10, italic: true, color: GREY, fontFace: BODY, isTextBox: true, margin: 0, valign: "top" });
  } else if (s.layout === "COLS") {               // two plain columns of bullets with headings and a thin divider
    [["left_head", "left", 0.5], ["right_head", "right", 5.2]].forEach(([h, b, x]) => {
      sl.addText(s[h], { x, y: 1.2, w: 4.3, h: 0.42, fontFace: HEAD, fontSize: 16, bold: true, color: dark ? "8FD3D3" : TEAL, isTextBox: true, margin: 0, valign: "middle" });
      sl.addShape(pres.shapes.LINE, { x, y: 1.66, w: 4.3, h: 0, line: { color: dark ? "3B5163" : "C9D3DD", width: 1 } });
      bulletBox(s[b], x, 1.8, 4.3, 3.2, s.size || 14);
    });
    note(sl, s.note, 4.95);
  } else if (s.layout === "REFS") {
    sl.addText(s.items.map((t, i) => ({ text: t, options: { bullet: { type: "number" }, breakLine: i < s.items.length - 1, paraSpaceAfter: 3,
      fontSize: s.size || 9.5, fontFace: BODY, color: INK } })), { x: 0.5, y: 1.1, w: 9.0, h: 3.75, isTextBox: true, margin: 0, valign: "top" });
    note(sl, s.note, 4.92);
  } else if (s.layout === "TABLE") {
    const rows = s.rows.map((r, i) => r.map((c) => ({ text: String(c), options: i === 0
      ? { bold: true, color: WHITE, fill: { color: TEAL }, fontSize: 10, fontFace: BODY }
      : { color: INK, fill: { color: i % 2 ? WHITE : TINT }, fontSize: 9.5, fontFace: BODY } })));
    const fs = s.fontSize || 9.5;
    rows.forEach((r, i) => r.forEach((c) => { c.options.fontSize = i === 0 ? fs + 0.5 : fs; }));
    sl.addTable(rows, { x: 0.5, y: 1.15, w: 9.0, colW: s.colW, rowH: s.rowH || 0.24, border: { type: "solid", pt: 0.5, color: "D5DDE0" }, margin: 0.03, valign: "middle" });
    note(sl, s.note, 4.65);
  }
}

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote", OUT));
