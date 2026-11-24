// Markdown (GitHub flavour, the subset REPORT.md uses) to .docx with docx-js.
// usage: node build_docx.js REPORT.md REPORT.docx
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, AlignmentType, BorderStyle, ShadingType, LevelFormat, ExternalHyperlink,
} = require("docx");

const [, , src, out] = process.argv;
const md = fs.readFileSync(src, "utf8").split("\n");

const FONT = "Calibri";
const PAGE_W = 12240, MARGIN = 1440, TEXT_W = PAGE_W - 2 * MARGIN;   // US Letter, 1" margins

// ---- inline markdown -> TextRuns ------------------------------------------
function inline(text, base = {}) {
  const runs = [];
  // tokens: **bold**, *italic*, `code`, [text](url)
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) runs.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) runs.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (t.startsWith("`")) runs.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 20, ...base }));
    else if (t.startsWith("[")) {
      const [, label, url] = t.match(/\[([^\]]+)\]\(([^)]+)\)/);
      runs.push(new ExternalHyperlink({ link: url, children: [new TextRun({ text: label, style: "Hyperlink", font: FONT, ...base })] }));
    } else runs.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) runs.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return runs;
}

// ---- block parsing ----------------------------------------------------------
const children = [];
let i = 0;
const isTableLine = (l) => /^\|.*\|\s*$/.test(l);

function table(lines) {
  const rows = lines.filter((l) => !/^\|\s*-{3,}/.test(l)).map((l) =>
    l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  const ncol = Math.max(...rows.map((r) => r.length));
  const colW = Math.floor(TEXT_W / ncol);
  const widths = Array(ncol).fill(colW);
  widths[ncol - 1] = TEXT_W - colW * (ncol - 1);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
  return new Table({
    width: { size: TEXT_W, type: WidthType.DXA },
    columnWidths: widths,
    rows: rows.map((cells, r) => new TableRow({
      tableHeader: r === 0,
      children: widths.map((w, c) => new TableCell({
        width: { size: w, type: WidthType.DXA },
        borders: { top: border, bottom: border, left: border, right: border },
        shading: r === 0 ? { fill: "F2F2F2", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        children: [new Paragraph({
          spacing: { before: 0, after: 0 },
          children: inline(cells[c] || "", { size: 20, bold: r === 0 ? true : undefined }),
        })],
      })),
    })),
  });
}

while (i < md.length) {
  const line = md[i];
  if (!line.trim()) { i++; continue; }

  let m;
  if ((m = line.match(/^(#{1,3})\s+(.*)/))) {
    const level = m[1].length;
    children.push(new Paragraph({
      heading: level === 1 ? HeadingLevel.TITLE : level === 2 ? HeadingLevel.HEADING_1 : HeadingLevel.HEADING_2,
      children: inline(m[2].replace(/\s*\[R(\+H)?\]|\s*\[H\]|\s*\[R\+H, revise last\]/g, "")),
    }));
    i++; continue;
  }
  if (line.startsWith("> ")) {
    const buf = [];
    while (i < md.length && md[i].startsWith("> ")) buf.push(md[i].slice(2)), i++;
    children.push(new Paragraph({
      indent: { left: 720 }, spacing: { before: 120, after: 120 },
      border: { left: { style: BorderStyle.SINGLE, size: 12, color: "BFBFBF", space: 8 } },
      children: inline(buf.join(" "), { italics: true, color: "595959" }),
    }));
    continue;
  }
  if (isTableLine(line)) {
    const buf = [];
    while (i < md.length && isTableLine(md[i])) buf.push(md[i]), i++;
    children.push(table(buf));
    children.push(new Paragraph({ spacing: { before: 0, after: 120 }, children: [] }));
    continue;
  }
  if ((m = line.match(/^(\s*)([-*]|\d+\.)\s+(.*)/))) {
    while (i < md.length && (m = md[i].match(/^(\s*)([-*]|\d+\.)\s+(.*)/))) {
      const level = Math.min(Math.floor(m[1].length / 4), 2);
      const ordered = /\d/.test(m[2]);
      let text = m[3];
      // continuation lines of the same item
      while (i + 1 < md.length && md[i + 1].trim() && !md[i + 1].match(/^\s*([-*]|\d+\.)\s+/) && !md[i + 1].startsWith("#") && !isTableLine(md[i + 1]) && !md[i + 1].startsWith("> ")) {
        text += " " + md[i + 1].trim(); i++;
      }
      children.push(new Paragraph({
        numbering: { reference: ordered ? "numbers" : "bullets", level },
        spacing: { before: 0, after: 80 },
        children: inline(text),
      }));
      i++;
    }
    continue;
  }
  if (line.trim() === "---") { i++; continue; }
  // paragraph: gather until blank
  const buf = [];
  while (i < md.length && md[i].trim() && !md[i].startsWith("#") && !isTableLine(md[i]) && !md[i].startsWith("> ") && !md[i].match(/^\s*([-*]|\d+\.)\s+/)) buf.push(md[i].trim()), i++;
  children.push(new Paragraph({ spacing: { before: 0, after: 160 }, alignment: AlignmentType.LEFT, children: inline(buf.join(" ")) }));
}

const doc = new Document({
  creator: "Ryan Kemajou, Helina Zemede",
  title: "Do Neighbouring Sensors Help? Spatial Context for Transformer Traffic Forecasting on METR-LA",
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 276 } } } },
    title: { run: { font: FONT, size: 36, bold: true }, paragraph: { spacing: { before: 0, after: 240 }, keepNext: true } },
    heading1: { run: { font: FONT, size: 28, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 360, after: 120 }, keepNext: true } },
    heading2: { run: { font: FONT, size: 24, bold: true, color: "2F5496" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true } },
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [0, 1, 2].map((l) => ({ level: l, format: LevelFormat.BULLET, text: l === 0 ? "•" : "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720 * (l + 1), hanging: 360 } } } })) },
      { reference: "numbers", levels: [0, 1, 2].map((l) => ({ level: l, format: LevelFormat.DECIMAL, text: "%" + (l + 1) + ".", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720 * (l + 1), hanging: 360 } } } })) },
    ],
  },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 15840 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    children,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out, buf.length, "bytes"); });
