// Reads the data constants out of the portfolio's index.html so the agent
// always answers from the same facts the site shows.
const fs = require("fs");
const path = require("path");
const src = fs.readFileSync(process.argv[2], "utf8");
const start = src.indexOf("const PROFILE");
const end = src.indexOf("let persona");
if (start < 0 || end < 0) throw new Error("data block not found in index.html");
const names = "PROFILE,PROJECTS,NOTES,HLD,LLD,OWN_CODE,PATTERNS,STUDIED,DSA,SKILL_EVIDENCE,OTHER_TECH,SKILL_LABEL,BLOCKS,BLOCK_PROBLEMS";
const data = new Function(src.slice(start, end) + `; return {${names}};`)();
const out = path.join(__dirname, "..", "app", "data", "knowledge.json");
fs.mkdirSync(path.dirname(out), { recursive: true });
fs.writeFileSync(out, JSON.stringify(data, null, 1));
console.log("wrote", out, Object.keys(data).join(", "));
