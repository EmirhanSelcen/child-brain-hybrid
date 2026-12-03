// Converts a Markdown report in docs/ into a formatted Word document.
// Requires Node.js and the docx package:  npm install docx@9.5.1
// Usage: node scripts/build_report_docx.js docs/CSR-Fusion_report_EN.md docs/CSR-Fusion_report_EN.docx
const fs = require("fs");
const path = require("path");
const {
  AlignmentType, BorderStyle, Document, ExternalHyperlink, Footer, HeadingLevel, ImageRun, LevelFormat, Packer,
  PageNumber, Paragraph, ShadingType, Table, TableCell, TableRow, TextRun, WidthType,
} = require("docx");

const [mdPath, outPath] = process.argv.slice(2);
// --manuscript: 12 pt body text with 1.5 line spacing (submission style) instead of 11 pt, 1.15.
const MANUSCRIPT = process.argv.includes("--manuscript");
const baseDir = path.dirname(mdPath);
const lines = fs.readFileSync(mdPath, "utf8").replace(/\r/g, "").split("\n");

const FONT = "Times New Roman";
const MONO = "Consolas";
const CONTENT_WIDTH = 11906 - 2 * 1418; // A4 width minus 2.5 cm margins (DXA)
const BORDER = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const PAGE_BREAK_BEFORE = [/^## 1\. (Giriş|Introduction)/, /^## (Kaynaklar|References)/];

// Plain text with URLs turned into clickable links. Trailing punctuation, and a closing
// parenthesis that is not part of the URL (e.g. "(https://...)"), stay outside the link;
// balanced parentheses inside DOIs such as "...6080(05)80023-1" are kept.
function trimUrl(url) {
  let end = url.length;
  for (;;) {
    const tail = url[end - 1];
    const opens = (url.slice(0, end).match(/\(/g) || []).length;
    const closes = (url.slice(0, end).match(/\)/g) || []).length;
    if (/[.,;:]/.test(tail) || (tail === ")" && closes > opens)) end -= 1;
    else return url.slice(0, end);
  }
}

function linked(text, base) {
  const out = [];
  let last = 0;
  for (const match of text.matchAll(/https?:\/\/\S+/g)) {
    const url = trimUrl(match[0]);
    if (match.index > last) out.push(new TextRun({ text: text.slice(last, match.index), ...base }));
    out.push(new ExternalHyperlink({
      link: url,
      children: [new TextRun({ text: url, ...base, color: "0563C1", underline: {} })],
    }));
    last = match.index + url.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

// --- inline markdown: **bold**, *italic*, `code` ---
function runs(text, base = {}) {
  const out = [];
  const pattern = /(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    if (match.index > last) out.push(...linked(text.slice(last, match.index), base));
    const token = match[0];
    if (token.startsWith("***")) out.push(new TextRun({ text: token.slice(3, -3), bold: true, italics: true, ...base }));
    else if (token.startsWith("**")) out.push(...runs(token.slice(2, -2), { ...base, bold: true }));
    else if (token.startsWith("`")) out.push(new TextRun({ text: token.slice(1, -1), font: MONO, size: base.size ? base.size - 2 : 20 }));
    else out.push(...runs(token.slice(1, -1), { ...base, italics: true }));
    last = match.index + token.length;
  }
  if (last < text.length) out.push(...linked(text.slice(last), base));
  return out;
}

function pngSize(file) {
  const buffer = fs.readFileSync(file);
  return { buffer, width: buffer.readUInt32BE(16), height: buffer.readUInt32BE(20) };
}

function image(relPath) {
  const { buffer, width, height } = pngSize(path.resolve(baseDir, relPath));
  const maxWidth = 600; // px at 96 dpi ≈ 6.25 in
  const scale = Math.min(1, maxWidth / width);
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 120 },
    keepLines: true,
    keepNext: true, // a figure caption, if any, follows on the same page
    children: [new ImageRun({ type: "png", data: buffer, transformation: { width: Math.round(width * scale), height: Math.round(height * scale) } })],
  });
}

function table(rows) {
  const cells = rows.map((r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  const header = cells[0];
  const body = cells.slice(2);
  const columns = header.length;
  // Widths follow the body values; headers may wrap between words but never inside one.
  const longestWord = (t) => Math.max(...t.replace(/[*`]/g, "").split(/\s+/).map((w) => w.length));
  const lengths = Array.from({ length: columns }, (_, i) =>
    Math.max(7, ...body.map((r) => (r[i] || "").replace(/[*`]/g, "").length)));
  // Columns of numbers and intervals get exactly the width their longest value needs, so values
  // never wrap; long text columns share whatever is left in proportion to their length.
  // Bold header words are wider than body text, hence the larger per-character width.
  // Wide tables (7+ columns) use 8 pt instead of 9 pt so intervals stay on one line.
  const wide = columns >= 7;
  const fontSize = wide ? 16 : 18;
  const scale = wide ? 0.9 : 1;
  const need = lengths.map((l, i) =>
    Math.round(Math.max(Math.min(l, 34) * 105, longestWord(header[i] || "") * 130) * scale) + 240);
  const flexible = lengths.map((l) => l > 24);
  const fixedTotal = need.reduce((sum, n, i) => sum + (flexible[i] ? 0 : n), 0);
  const flexNeed = need.reduce((sum, n, i) => sum + (flexible[i] ? n : 0), 0);
  const fits = flexible.some(Boolean) && fixedTotal < CONTENT_WIDTH * 0.9;
  const widths = need.map((n, i) => {
    if (!fits) return Math.floor((n / (fixedTotal + flexNeed)) * CONTENT_WIDTH);
    return flexible[i] ? Math.floor((n / flexNeed) * (CONTENT_WIDTH - fixedTotal)) : n;
  });
  widths[widths.length - 1] += CONTENT_WIDTH - widths.reduce((a, b) => a + b, 0);
  const numeric = (t) => /^[\s*−\-+0-9.,;ᵃ\[\]/]+$/.test(t) && /[0-9]/.test(t);

  const makeRow = (row, isHeader) =>
    new TableRow({
      tableHeader: isHeader,
      cantSplit: true,
      children: row.map((text, i) =>
        new TableCell({
          width: { size: widths[i], type: WidthType.DXA },
          margins: { top: 50, bottom: 50, left: 80, right: 80 },
          shading: isHeader ? { type: ShadingType.CLEAR, fill: "E7ECF2", color: "auto" } : undefined,
          borders: { top: BORDER, bottom: BORDER, left: BORDER, right: BORDER },
          children: [new Paragraph({
            alignment: !isHeader && i > 0 && numeric(text) ? AlignmentType.CENTER : AlignmentType.LEFT,
            spacing: { before: 0, after: 0, line: 240 },
            children: runs(text, { size: fontSize, bold: isHeader || undefined, font: FONT }),
          })],
        })),
    });

  return new Table({
    width: { size: CONTENT_WIDTH, type: WidthType.DXA },
    columnWidths: widths,
    rows: [makeRow(header, true), ...body.map((r) => makeRow(r, false))],
  });
}

const children = [];
let numberedInstance = 0;
let inNumbered = false;
let paragraphBuffer = [];
let inHeaderBlock = false; // lines between the title and the first section (authors, affiliations) are centred

function flushParagraph() {
  if (!paragraphBuffer.length) return;
  const text = paragraphBuffer.join(" ");
  const tableCaption = /^\*\*(Tablo|Table) [A-Z]?\d+\.\*\*/.test(text);
  const figureCaption = /^\*\*(Fig\.|Figure|Şekil) \d+\.?\*\*/.test(text);
  children.push(new Paragraph({
    alignment: inHeaderBlock ? AlignmentType.CENTER : AlignmentType.JUSTIFIED,
    spacing: { after: tableCaption ? 80 : figureCaption ? 240 : inHeaderBlock ? 40 : 140 },
    keepNext: tableCaption, // keep table captions on the same page as their table
    children: runs(text, figureCaption ? { size: 19 } : {}),
  }));
  paragraphBuffer = [];
}

for (let i = 0; i < lines.length; i++) {
  const line = lines[i];

  if (line.startsWith("<!--")) continue;
  // A numbered list continues across blank lines and code blocks (e.g. steps with commands).
  if (!/^\s*\d+\.\s/.test(line) && line.trim() !== "" && !line.startsWith("```")) inNumbered = false;

  if (line.trim() === "" || line.trim() === "---") { flushParagraph(); continue; }

  if (line.startsWith("```")) {
    flushParagraph();
    const code = [];
    while (++i < lines.length && !lines[i].startsWith("```")) code.push(lines[i]);
    code.forEach((c, k) => children.push(new Paragraph({
      shading: { type: ShadingType.CLEAR, fill: "F3F4F6", color: "auto" },
      spacing: { before: k === 0 ? 80 : 0, after: k === code.length - 1 ? 160 : 0, line: 260 },
      indent: { left: 284 },
      children: [new TextRun({ text: c || " ", font: MONO, size: 17 })],
    })));
    continue;
  }

  if (line.startsWith("|")) {
    flushParagraph();
    const rows = [];
    while (i < lines.length && lines[i].startsWith("|")) rows.push(lines[i++]);
    i--;
    children.push(table(rows));
    children.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
    continue;
  }

  const img = line.match(/^!\[[^\]]*\]\(([^)]+)\)/);
  if (img) { flushParagraph(); children.push(image(img[1])); continue; }

  const heading = line.match(/^(#{1,3}) (.*)$/);
  if (heading) {
    flushParagraph();
    const level = heading[1].length;
    inHeaderBlock = level === 1;
    // Breaking via the heading itself avoids an empty page when the break would fall at a page end.
    const pageBreakBefore = PAGE_BREAK_BEFORE.some((p) => p.test(line));
    if (level === 1) {
      children.push(new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, children: [new TextRun(heading[2])] }));
    } else {
      children.push(new Paragraph({
        heading: level === 2 ? HeadingLevel.HEADING_1 : HeadingLevel.HEADING_2,
        pageBreakBefore,
        children: runs(heading[2]),
      }));
    }
    continue;
  }

  if (line.startsWith("> ")) {
    flushParagraph();
    children.push(new Paragraph({
      border: { left: { style: BorderStyle.SINGLE, size: 12, color: "8C959F", space: 8 } },
      indent: { left: 284 },
      spacing: { before: 120, after: 160 },
      children: runs(line.slice(2), { italics: true, size: 20 }),
    }));
    continue;
  }

  const bullet = line.match(/^(\s*)- (.*)$/);
  if (bullet) {
    flushParagraph();
    children.push(new Paragraph({
      numbering: { reference: "bullets", level: bullet[1].length >= 2 ? 1 : 0 },
      alignment: AlignmentType.JUSTIFIED,
      spacing: { after: 60 },
      children: runs(bullet[2]),
    }));
    continue;
  }

  const numbered = line.match(/^(\s*)\d+\.\s(.*)$/);
  if (numbered) {
    flushParagraph();
    if (!inNumbered) { numberedInstance += 1; inNumbered = true; }
    children.push(new Paragraph({
      numbering: { reference: "numbers", level: 0, instance: numberedInstance },
      alignment: AlignmentType.JUSTIFIED,
      spacing: { after: 60 },
      children: runs(numbered[2]),
    }));
    continue;
  }

  // Each line of the header block (authors, affiliations, dates) is its own centred paragraph.
  if (inHeaderBlock) {
    flushParagraph();
    paragraphBuffer.push(line.trim());
    flushParagraph();
    continue;
  }

  paragraphBuffer.push(line.trim());
}
flushParagraph();

const headingStyle = (size, before, after) => ({
  run: { font: FONT, size, bold: true, color: "1F2328" },
  paragraph: { spacing: { before, after }, keepNext: true, keepLines: true },
});

const doc = new Document({
  creator: "Fatih Çatalçam",
  title: (lines.find((l) => l.startsWith("# ")) || "# CSR-Fusion").slice(2),
  styles: {
    default: {
      document: { run: { font: FONT, size: MANUSCRIPT ? 24 : 22 }, paragraph: { spacing: { line: MANUSCRIPT ? 360 : 276 } } },
    },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 32, bold: true, color: "1F2328" }, paragraph: { spacing: { before: 0, after: 240 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, ...headingStyle(28, 360, 160), paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, keepLines: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, ...headingStyle(24, 240, 120), paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, keepLines: true, outlineLevel: 1 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [
        { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 284 } } } },
        { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1134, hanging: 284 } } } },
      ] },
      { reference: "numbers", levels: [
        { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 340 } } } },
      ] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1418, bottom: 1418, left: 1418, right: 1418 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18 })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(outPath, buffer);
  console.log(`written ${outPath} (${children.length} blocks)`);
});
