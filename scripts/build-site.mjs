import { cp, mkdir, readFile, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { join } from "node:path";

const root = fileURLToPath(new URL("../", import.meta.url));
const output = join(root, "dist");
const markdown = await readFile(join(root, "README.md"), "utf8");
const areas = [];
const papers = new Map();
const resources = [];
let area;
let topic;
let subgroup = "";
let resourceSection = false;
let listings = 0;

const linkPattern = /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g;

function plainText(value) {
  return value.replace(/\\([|*_[\]])/g, "$1").replaceAll("**", "").replaceAll("`", "").trim();
}

function keyFor(link) {
  const url = new URL(link);
  const host = url.hostname.replace(/^www\./, "");
  const path = url.pathname.replace(/\/+$/, "");
  const arxiv = /^\/(?:abs|pdf|html)\/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$/.exec(path);
  if (host === "arxiv.org" && arxiv) return `arxiv:${arxiv[1]}`;
  if (host === "aclanthology.org") return host + path.replace(/\.pdf$/, "");
  return host + path + url.search;
}

function makeTopic(id, label) {
  const next = { id, label, subgroups: [] };
  area.topics.push(next);
  return next;
}

for (const raw of markdown.split(/\r?\n/)) {
  const line = raw.trim();
  const top = /^## (\d+)\. (.+)$/.exec(line);
  if (top) {
    area = { id: top[1], label: top[2], topics: [] };
    areas.push(area);
    topic = undefined;
    subgroup = "";
    resourceSection = false;
    continue;
  }
  if (!area) continue;
  if (line.startsWith("## ")) {
    area = undefined;
    continue;
  }
  const subsection = /^### (\d+\.\d+) (.+)$/.exec(line);
  if (subsection) {
    topic = makeTopic(subsection[1], subsection[2]);
    subgroup = "";
    resourceSection = false;
    continue;
  }
  if (area.id === "1" && line.startsWith("### ")) {
    resourceSection = line.includes("Blogs & Reports");
    if (line.includes("Survey & Perspective Papers")) {
      topic = makeTopic("1-surveys", "Survey & Perspective Papers");
    }
    continue;
  }
  const subdivision = /^\*\*\(([a-z])\) (.+?)\*\*/.exec(line);
  if (topic && subdivision) {
    subgroup = topic.id + subdivision[1];
    topic.subgroups.push({ id: subgroup, label: subdivision[2] });
    continue;
  }
  if (resourceSection && line.startsWith("- ")) {
    const links = [...line.matchAll(linkPattern)];
    if (links.length) {
      const [, label, url] = links[0];
      resources.push({ label: plainText(label), url, links: links.slice(1).map(([, name, href]) => ({
        label: plainText(name), url: href,
      })) });
    }
    continue;
  }
  if (!line.startsWith("| [")) continue;

  const cells = line.slice(1, -1).split(/(?<!\\)\|/).map((cell) => cell.trim());
  const citation = /^\[(.+)\]\((https?:\/\/\S+)\)$/.exec(cells[0]);
  if (cells.length !== 4 || !citation || !/^\d{4}\.(0[1-9]|1[0-2])$/.test(cells[1]) || !cells[2]) {
    throw new Error("Unrecognized catalog row: " + line.slice(0, 180));
  }
  const [, title, url] = citation;
  const [, date, venue, note] = cells;
  const id = keyFor(url);
  if (!papers.has(id)) {
    papers.set(id, { id, date, venue, title: plainText(title), placements: [] });
  }
  const links = [...note.matchAll(linkPattern)].map(([, label, href]) => ({ label: plainText(label), url: href }));
  papers.get(id).placements.push({
    title: plainText(title),
    url,
    area: area.id,
    topic: topic?.id ?? "",
    subgroup,
    remark: plainText(note.replace(linkPattern, "").replace(/[;\s]+$/, "")),
    links,
  });
  listings++;
}

if (!areas.length || !papers.size || !resources.length) {
  throw new Error("The README taxonomy or resource list was not indexed completely.");
}
const updateLine = /^> Last major update: (.+)$/m.exec(markdown)?.[1].trim() ?? "";
const updated = updateLine.split(" — ")[0];
const catalog = { updated, areas, resources, listings, papers: [...papers.values()] };
const site = "globalThis.diffusionCatalog = " + JSON.stringify(catalog).replace(/[\u2028\u2029]/g, (character) =>
  "\\u" + character.codePointAt(0).toString(16),
) + ";\n";
await mkdir(output, { recursive: true });
await cp(join(root, "site"), output, { recursive: true });
await writeFile(join(output, "catalog.js"), site);
console.log("Built " + papers.size + " distinct works, " + listings + " listings, " + areas.length
  + " areas and " + resources.length + " resources.");
