// Builds the final report (.docx) from a JSON description written by scripts/make_final_report.py.
// Layout follows the BIT Mesra project-report template: A4, 2.54 cm margins, Times New Roman, 1.5 line spacing,
// justified 12 pt body, 18 pt bold-italic chapter labels, 16 pt sections, 14 pt subsections, roman page numbers for
// the front matter and "Page | n" for the body.
//   node build_report.js <content.json> <out.docx>
const fs = require("fs");
const d = require("docx");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType, BorderStyle,
  ShadingType, Footer, PageNumber, NumberFormat, HeadingLevel, TabStopType, LevelFormat, VerticalAlign, LeaderType,
} = d;

const C = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const OUT = process.argv[3];
const FONT = "Times New Roman", MONO = "Consolas";
const TEXT_W = 11906 - 2 * 1440;           // A4 width minus 2.54 cm margins, in twips
const LINE = 360;                          // 1.5 line spacing
let numInstance = 0;

// ---- inline markup: <b> <i> <sub> <sup> and [[placeholder]] (highlighted for the team to fill in)
function runs(text, base = {}) {
  const out = [];
  const st = { bold: false, italics: false, sub: false, sup: false };
  const re = /(<\/?(?:b|i|sub|sup)>|\[\[|\]\])/g;
  let last = 0, ph = false, m;
  const push = (s) => {
    if (!s) return;
    out.push(new TextRun({ text: s, font: base.font || FONT, size: base.size || 24, bold: base.bold || st.bold,
      italics: base.italics || st.italics, subScript: st.sub, superScript: st.sup, color: base.color,
      highlight: ph ? "yellow" : undefined }));
  };
  while ((m = re.exec(text)) !== null) {
    push(text.slice(last, m.index));
    const t = m[0];
    if (t === "[[") ph = true; else if (t === "]]") ph = false;
    else {
      const on = !t.startsWith("</"), k = t.replace(/[</>]/g, "");
      st[{ b: "bold", i: "italics", sub: "sub", sup: "sup" }[k]] = on;
    }
    last = re.lastIndex;
  }
  push(text.slice(last));
  return out;
}

const ALIGN = { justify: AlignmentType.JUSTIFIED, center: AlignmentType.CENTER, left: AlignmentType.LEFT, right: AlignmentType.RIGHT };

function para(text, o = {}) {
  return new Paragraph({
    alignment: ALIGN[o.align || "justify"],
    spacing: { line: o.line || LINE, before: o.before || 0, after: o.after === undefined ? 120 : o.after },
    keepNext: o.keepNext, pageBreakBefore: o.pageBreakBefore, indent: o.indent,
    border: o.border, heading: o.heading,
    children: runs(text, { size: o.size, bold: o.bold, italics: o.italics, font: o.font, color: o.color }),
  });
}

const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: none, bottom: none, left: none, right: none, insideHorizontal: none, insideVertical: none };

function image(path, widthCm, align = "center") {
  const buf = fs.readFileSync(path);
  // PNG width/height from the IHDR chunk
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const px = Math.round(widthCm / 2.54 * 96);
  return new Paragraph({ alignment: ALIGN[align], keepNext: true, spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: px, height: Math.round(px * h / w) } })] });
}

function caption(text, keepNext = false) {
  return para(text, { align: "center", size: 24, after: 200, keepNext, line: 276 });
}

function table(b) {
  const tot = b.widths.reduce((a, x) => a + x, 0);
  const cols = b.widths.map((x) => Math.floor(x / tot * TEXT_W));
  const size = Math.round((b.font || 10.5) * 2);
  const rows = b.rows.map((r, i) => new TableRow({
    tableHeader: i === 0, cantSplit: true,
    children: r.map((c, j) => new TableCell({
      width: { size: cols[j], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
      shading: i === 0 ? { type: ShadingType.CLEAR, color: "auto", fill: "E7EEF0" } : undefined,
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      children: [new Paragraph({ alignment: (b.align && b.align[j]) ? ALIGN[b.align[j]] : AlignmentType.LEFT,
        keepNext: i < b.rows.length - 1,        // keeps a table on one page when it fits
        spacing: { line: 252, before: 0, after: 0 }, children: runs(String(c), { size, bold: i === 0 }) })],
    })),
  }));
  return new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: cols, rows,
    borders: { top: thin, bottom: thin, left: thin, right: thin, insideHorizontal: thin, insideVertical: thin } });
}

function grid2(left, right, widths = [0.5, 0.5]) {        // two borderless columns of paragraphs (signature blocks)
  const cols = widths.map((x) => Math.floor(x * TEXT_W));
  return new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: cols, borders: noBorders,
    rows: [new TableRow({ children: [left, right].map((ps, j) => new TableCell({ width: { size: cols[j], type: WidthType.DXA },
      borders: noBorders, children: ps })) })] });
}

function heading(text, size, o = {}) {
  return para(text, { align: o.align || "left", size, bold: true, italics: o.italics, before: o.before === undefined ? 240 : o.before,
    after: o.after === undefined ? 120 : o.after, keepNext: true, line: 300, heading: o.heading, pageBreakBefore: o.pageBreakBefore,
    border: o.border });
}

function tocLine(e) {
  const indent = { 0: 0, 1: 360, 2: 720 }[e.level] || 0;
  return new Paragraph({
    indent: { left: indent }, spacing: { line: 300, before: e.level === 0 ? 140 : 0, after: 40 },
    tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W, leader: LeaderType.DOT }],
    children: [...runs(e.text, { size: e.level === 0 ? 23 : 22, bold: e.level === 0 }),
      new TextRun({ text: "\t" + e.page, font: FONT, size: e.level === 0 ? 23 : 22, bold: e.level === 0 })],
  });
}

function block(b) {
  switch (b.t) {
    case "p": return [para(b.text, b)];
    case "page_title": return [heading(b.text, 28, { align: "center", before: b.before || 600, after: 360 })];
    case "list_title":     // CONTENTS / LIST OF FIGURES / LIST OF TABLES: bold italic with a double rule below
      return [heading(b.text, 32, { italics: true, before: 200, after: 300,
        border: { bottom: { style: BorderStyle.DOUBLE, size: 12, color: "000000", space: 6 } } })];
    case "chapter":
      return [
        para(`CHAPTER ${b.num}`, { align: "left", size: 36, bold: true, italics: true, pageBreakBefore: true, line: 300,
          after: 120, keepNext: true, border: { bottom: { style: BorderStyle.SINGLE, size: 24, color: "000000", space: 4 } } }),
        heading(b.title, 32, { heading: HeadingLevel.HEADING_1, before: 240, after: 200 }),
      ];
    case "back_title":      // REFERENCES / APPENDIX X: new page, same weight as a chapter title
      return [heading(b.text, 32, { heading: HeadingLevel.HEADING_1, pageBreakBefore: true, before: 0, after: 240,
        border: { bottom: { style: BorderStyle.SINGLE, size: 24, color: "000000", space: 4 } } })];
    case "h2": return [heading(b.text, 32, { heading: HeadingLevel.HEADING_2, before: 300 })];
    case "h3": return [heading(b.text, 28, { heading: HeadingLevel.HEADING_3, before: 200 })];
    case "bullets":
      return b.items.map((t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.JUSTIFIED,
        spacing: { line: LINE, after: 60 }, children: runs(t) }));
    case "numbered": {
      const inst = ++numInstance;
      return b.items.map((t) => new Paragraph({ numbering: { reference: b.style === "alpha" ? "alpha" : "numbers", level: 0, instance: inst },
        alignment: AlignmentType.JUSTIFIED, spacing: { line: LINE, after: 60 }, children: runs(t) }));
    }
    case "figure": {
      const out = [image(b.path, b.width_cm || 15)];
      out.push(caption(b.caption));
      return out;
    }
    case "figure2": {      // two images side by side, one caption
      const cols = [Math.floor(TEXT_W / 2), Math.floor(TEXT_W / 2)];
      const t = new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: cols, borders: noBorders,
        rows: [new TableRow({ cantSplit: true, children: b.paths.map((p, j) => new TableCell({ width: { size: cols[j], type: WidthType.DXA },
          borders: noBorders, children: [image(p, b.width_cm || 7.6)] })) })] });
      return [t, caption(b.caption)];
    }
    case "table": return [caption(b.caption, true), table(b), new Paragraph({ spacing: { after: 160 }, children: [] })];
    case "equation":
      return [new Paragraph({ spacing: { line: LINE, before: 80, after: 120 }, keepNext: b.keepNext,
        tabStops: [{ type: TabStopType.CENTER, position: Math.floor(TEXT_W / 2) }, { type: TabStopType.RIGHT, position: TEXT_W }],
        children: [new TextRun({ text: "\t", font: FONT, size: 24 }), ...runs(b.text, { italics: false }),
          new TextRun({ text: "\t" + b.num, font: FONT, size: 24 })] })];
    case "algorithm": {
      const rule = (sz) => ({ style: BorderStyle.SINGLE, size: sz, color: "000000", space: 3 });
      const out = [new Paragraph({ keepNext: true, spacing: { before: 160, after: 60, line: 276 },
        border: { top: rule(12), bottom: rule(6) }, children: runs(`<b>${b.title}</b>`, { size: 23 }) })];
      if (b.io) b.io.forEach((t) => out.push(new Paragraph({ keepNext: true, spacing: { line: 276, after: 20 }, children: runs(t, { size: 22 }) })));
      b.steps.forEach((s, i) => out.push(new Paragraph({ keepNext: i < b.steps.length - 1, keepLines: true,
        indent: { left: 360 + (s.depth || 0) * 360, hanging: 360 }, spacing: { line: 276, after: 20 },
        border: i === b.steps.length - 1 ? { bottom: rule(12) } : undefined,
        children: runs(`${i + 1}.  ${s.text}`, { size: 22 }) })));
      out.push(new Paragraph({ spacing: { after: 160 }, children: [] }));
      return out;
    }
    case "code": {
      const cell = new TableCell({ width: { size: TEXT_W, type: WidthType.DXA },
        shading: { type: ShadingType.CLEAR, color: "auto", fill: "F4F6F7" }, margins: { top: 100, bottom: 100, left: 160, right: 160 },
        children: b.lines.map((l) => new Paragraph({ spacing: { line: 240, after: 0 },
          children: [new TextRun({ text: l || " ", font: MONO, size: 18 })] })) });
      return [caption(b.caption, true),
        new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [TEXT_W],
          borders: { top: thin, bottom: thin, left: thin, right: thin, insideHorizontal: none, insideVertical: none },
          rows: [new TableRow({ cantSplit: true, children: [cell] })] }),
        new Paragraph({ spacing: { after: 160 }, children: [] })];
    }
    case "signature": {
      const ps = (lines, al) => lines.map((l) => para(l, { align: al, line: 276, after: 0, size: l.startsWith("<b>") ? 24 : 23 }));
      return [new Paragraph({ spacing: { before: b.space || 1600 }, children: [] }), grid2(ps(b.left, "left"), ps(b.right, b.rightAlign || "right"), b.widths)];
    }
    case "toc": return b.entries.map(tocLine);
    case "refs":
      return b.items.map((t, i) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { left: 480, hanging: 480 },
        spacing: { line: LINE, after: 80 }, children: runs(`${i + 1}.\t${t}`),
        tabStops: [{ type: TabStopType.LEFT, position: 480 }] }));
    case "spacer": return [new Paragraph({ spacing: { before: b.h || 400 }, children: [] })];
    case "pagebreak": return [new Paragraph({ pageBreakBefore: true, children: [] })];
    case "logo": return [image(b.path, b.width_cm || 3.6)];
    default: throw new Error("unknown block " + b.t);
  }
}

function footer(kind) {
  if (kind === "body")
    return new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [
      new TextRun({ text: "Page | ", font: FONT, size: 20 }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] });
  return new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
    new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] });
}

const page = (extra = {}) => ({ size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440, footer: 600 }, ...extra });
const dbl = { style: BorderStyle.DOUBLE, size: 12, color: "000000", space: 24 };

const sections = [
  { properties: { page: page({ pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN },
      borders: { pageBorders: { display: "allPages", offsetFrom: "page" }, pageBorderTop: dbl, pageBorderBottom: dbl, pageBorderLeft: dbl, pageBorderRight: dbl } }) },
    footers: { default: footer("front") }, children: C.cover.flatMap(block) },
  { properties: { page: page({ pageNumbers: { formatType: NumberFormat.LOWER_ROMAN } }) },
    footers: { default: footer("front") }, children: C.front.flatMap(block) },
  { properties: { page: page({ pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } }) },
    footers: { default: footer("body") }, children: C.body.flatMap(block) },
];

const doc = new Document({
  creator: C.meta.author, title: C.meta.title, description: C.meta.subject,
  styles: {
    default: { document: { run: { font: FONT, size: 24 }, paragraph: { spacing: { line: LINE } } } },
    paragraphStyles: [1, 2, 3].map((n) => ({ id: `Heading${n}`, name: `Heading ${n}`, basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: FONT, bold: true, size: { 1: 32, 2: 32, 3: 28 }[n], color: "000000" },
      paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: n - 1 } })),
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
    { reference: "alpha", levels: [{ level: 0, format: LevelFormat.LOWER_LETTER, text: "%1)", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections,
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT); });
