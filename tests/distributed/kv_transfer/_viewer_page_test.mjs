// The viewer page's actual click handlers under a minimal DOM stub.
// stdin: {run, data, config, records} payloads from the live server objects.
// stdout: a JSON report of what the handlers did.
import { readFileSync } from "node:fs";

const payload = JSON.parse(readFileSync(0, "utf8"));

// ---- minimal DOM -----------------------------------------------------------
const elements = {};
const drawn = globalThis.drawn = {};
const textWidth = globalThis.textWidth = text => String(text).length * 6.3;
function fakeElement(id) {
  const el = {
    id, hidden: false, textContent: "", innerHTML: "", dataset: {},
    style: {}, listeners: {},
    parentElement: { clientWidth: 1200 },
    setAttribute() {}, getAttribute() { return null; },
    addEventListener(kind, fn) { (this.listeners[kind] ||= []).push(fn); },
    querySelectorAll() { return this._rows || []; },
    insertAdjacentHTML(_where, _html) {
      const stub = fakeElement(`${id}:raw${this._rawRows = (this._rawRows || 0) + 1}`);
      this._rows = this._rows || [];
      this._rows.push(stub);
    },
    remove() {},
    classList: { contains() { return false; }, add() {}, remove() {} },
  };
  if (id === "cv") {
    el.width = 0; el.height = 0;
    // a canvas that measures text (a fixed width a character) and remembers
    // what the latest drawing wrote, where and how aligned
    const written = drawn[id] = [];
    el.getContext = () => new Proxy({}, {
      get: (target, prop) => (
        prop === "measureText" ? text => ({ width: textWidth(text) })
        : prop === "clearRect" ? () => { written.length = 0; }
        : prop === "fillText" ? (text, x, y) => {
          written.push({ text: String(text), x, y, align: target.textAlign || "left" });
        }
        : prop in target ? target[prop] : () => {}
      ),
      set: (target, prop, value) => { target[prop] = value; return true; },
    });
    el.getBoundingClientRect = () => ({ left: 0, top: 0 });
  }
  if (id === "tbl" || id === "recs") {
    let lastHTML = "";
    Object.defineProperty(el, "innerHTML", {
      get() { return lastHTML; },
      set(value) {
        lastHTML = value;
        const rows = [];
        for (const match of value.matchAll(/<tr data-([a-z-]+)="([^"]*)"/g)) {
          const row = fakeElement(`${id}:row${rows.length}`);
          row.dataset[match[1].replace(/-([a-z])/g, (_, c) => c.toUpperCase())]
            = match[2];
          rows.push(row);
        }
        this._rows = rows;
      },
    });
  }
  if (id === "pairs") {
    let markup = "";
    Object.defineProperty(el, "innerHTML", {
      get() { return markup; },
      set(value) {
        markup = value;
        this._rows = [...value.matchAll(/<button[^>]*data-k="([^"]*)"[^>]*>/g)]
          .map((m, i) => {
            const button = fakeElement("pairButton" + i);
            button.dataset.k = m[1];
            return button;
          });
      },
    });
  }
  if (id === "runsel") {
    el.value = "0";
  }
  // the panels start hidden, as in the page; their buttons open them
  if (id === "cfgpanel" || id === "trpanel") {
    el.hidden = true;
  }
  return el;
}

globalThis.document = {
  getElementById(id) { return (elements[id] ||= fakeElement(id)); },
};
globalThis.window = { addEventListener() {}, devicePixelRatio: 1 };
globalThis.innerWidth = 1600;
const fetched = globalThis.fetched = [];
globalThis.fetch = async (path) => {
  fetched.push(path);
  // run 1 answers late, and its metadata is told apart by its run_dir
  if (path.includes("run=1")) {
    await new Promise(r => setTimeout(r, 40));
    if (path.startsWith("/api/run")) {
      return { ok: true, json: async () => ({ ...payload.run, run_dir: "second-run" }) };
    }
  }
  const body = path.startsWith("/api/run") ? payload.run
    : path.startsWith("/api/data") ? payload.data
    : path.startsWith("/api/config") ? payload.config
    : path.startsWith("/api/records") ? payload.records
    : { runs: [{ run: 0, dir: "fixture/run" }] };
  return { ok: true, json: async () => body };
};
globalThis.matchMedia = () => ({ addEventListener() {} });
globalThis.addEventListener = () => {};
globalThis.setTimeout = setTimeout;
globalThis.getComputedStyle = () => ({ getPropertyValue: () => "#000000" });
globalThis.proxyStub = undefined;

const report = { booted: false, noJsError: true };
try {
  const html = readFileSync(process.argv[2], "utf8");
  const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)]
    .map(match => match[1]);
  const driver = `
    ;await new Promise(r => setTimeout(r, 50));
    report.booted = document.getElementById("runkv").innerHTML.length > 0;
    const configFetches = () => globalThis.fetched.filter(p => p.startsWith("/api/config"));
    // nothing is fetched or rendered for a closed panel; its button opens it
    report.closedPanelsIdle = configFetches().length === 0
      && document.getElementById("trtbl").innerHTML === "";
    const click = async id => {
      const button = document.getElementById(id);
      await button.listeners.click[0]({ currentTarget: button });
    };
    await click("trbtn");
    await click("cfgbtn");
    await new Promise(r => setTimeout(r, 20));
    report.panelsOpened = !document.getElementById("trpanel").hidden
      && !document.getElementById("cfgpanel").hidden;
    // the config panel is plain text: names are shown as written
    report.configText = document.getElementById("cfgbody").textContent;
    // the transport panel lists each worker with its READ key
    report.transportRows =
      (document.getElementById("trtbl").innerHTML.match(/<tr><td/g) || []).length;
    report.transportNote = document.getElementById("trnote").textContent;
    report.transportObservations = document.getElementById("trdiag").textContent;
    // the config panel is keyed by the selected run: switching runs fetches
    // that run's configuration again
    report.configFetchedFirst = configFetches().some(p => p.includes("run=0"));
    document.getElementById("runsel").listeners.change[0]({ target: { value: "1" } });
    await new Promise(r => setTimeout(r, 150));
    report.configRefetched = configFetches().some(p => p.includes("run=1"));
    report.secondRunShown = META.run_dir === "second-run";
    document.getElementById("runsel").listeners.change[0]({ target: { value: "0" } });
    await new Promise(r => setTimeout(r, 50));
    // a late answer for a run no longer selected is never applied: select run
    // 1, then run 0 again before run 1 answers
    document.getElementById("runsel").listeners.change[0]({ target: { value: "1" } });
    document.getElementById("runsel").listeners.change[0]({ target: { value: "0" } });
    await new Promise(r => setTimeout(r, 150));
    report.lateAnswerIgnored = META.run_dir !== "second-run" && RUN === 0;
    report.tableHtml = document.getElementById("tbl").innerHTML;
    report.tableRendered =
      (document.getElementById("tbl").innerHTML.match(/<tr data-k=/g) || [])
        .length;
    const firstDot = D.dots[0];
    await selectByDot(firstDot);
    await new Promise(r => setTimeout(r, 20));
    report.dotClickSelected =
      document.getElementById("dtitle").textContent.includes("·");
    // no label reaches the time panel's plot: a left-aligned text that starts
    // in the label gutter ends in it
    report.labelsOverPlot = drawn.cv.filter(t =>
      t.align === "left" && t.x < LBL - 1
      && t.x + textWidth(t.text) > LBL + 0.5);
    report.labelsDrawn = drawn.cv.length;
    // the request panel, as the page wrote it: its text by section
    const panel = document.getElementById("detail").innerHTML;
    const text = html => html.replace(/<title>[^<]*<\\/title>/g, "")
      .replace(/<[^>]+>/g, "\\n").split("\\n").map(part => part.trim())
      .filter(Boolean).map(part => part.replace(/&amp;/g, "&")
        .replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"')
        .replace(/&#39;/g, "'"));
    report.panelText = text(panel);
    report.panelTitle = document.getElementById("dtitle").textContent;
    report.panelFindings = [...panel.matchAll(/<li class="([a-z]+)">([^<]*)<\\/li>/g)]
      .map(match => [match[1], text(match[2])[0]]);
    report.panelPhases = [...panel.matchAll(/<tr class="[^"]*" title="[^"]*">([\\s\\S]*?)<\\/tr>/g)]
      .map(match => text(match[1]));
    report.panelBars = [...panel.matchAll(/<span class="[a-z]*" style="left:([0-9.]+)%;width:([0-9.]+)%/g)]
      .map(match => [+match[1], +match[2]]);
    report.panelFigures = [...panel.matchAll(/<tr><td class="l name">([\\s\\S]*?)<\\/tr>/g)]
      .map(match => text(match[1]));
    report.panelSparks = (panel.match(/<svg class="spark"/g) || []).length;
    report.pairButtons = document.getElementById("pairs").innerHTML;
    // clicking the second of two equal-duration operations must select the
    // request that carries exactly that dot's transport key, with that
    // operation's timestamps drawn (equal ms, distinct acceptance)
    const equal = D.dots.filter(d => d.ms != null && Math.abs(d.ms - firstDot.ms) < 1e-9);
    report.equalDurationDots = equal.length;
    if (equal.length > 1) {
      const second = equal[1];
      await selectByDot(second);
      await new Promise(r => setTimeout(r, 20));
      // the spinner payload gave us the records for rows[0]; the selected
      // request is asserted through the drawn span endpoints
      report.secondDotT = second.t;
      report.selectedKeyMatch = (sel.transport_keys || []).includes(second.key);
      const span = ANALYSIS.transfers.find(s => s.key === second.key);
      report.selectedSpanStartsAtDot = !!span && span.t0 === second.t;
      report.selectedTitle = document.getElementById("dtitle").textContent;
    }
    const recs = document.getElementById("recs");
    report.recordRows = (recs.innerHTML.match(/<tr data-i=/g) || []).length;
    const firstRecRow = recs.querySelectorAll()[0];
    if (firstRecRow && firstRecRow.listeners.click) {
      firstRecRow.listeners.click[0]();
      report.recordExpanded = true;
      firstRecRow.listeners.click[0]();   // collapse again
      report.recordCollapsed = true;
    } else {
      report.recordExpanded = false;
    }
    // the waterfall's axis contains every measured transfer of the selected
    // request and every phase that ends by its first token
    const detailWindow = window.__detail || { t0: view[0], t1: view[0] };
    report.plotCoversSpans = ANALYSIS.transfers.every(s =>
      s.t0 == null || s.t1 == null ||
      (detailWindow.t0 <= s.t0 && s.t1 <= detailWindow.t1));
    report.plotWindow = detailWindow;
    report.phaseCount = ANALYSIS.phases.length;
    report.plotCoversPhases = ANALYSIS.phases.every(s =>
      (ANALYSIS.first_token != null && s.t1 > ANALYSIS.first_token)
      || (detailWindow.t0 <= s.t0 && s.t1 <= detailWindow.t1));
    // durations sort as numbers, not as text
    report.numericSort = [100, 2, 10].sort(cmpSort);
    report.header = document.getElementById("runkv").innerHTML;
    report.tableHtml = document.getElementById("tbl").innerHTML;
    // the header follows the pair filter: click each pair, then "all pairs"
    const headerAfter = key => {
      const button = document.getElementById("pairs").querySelectorAll("button")
        .find(b => b.dataset.k === key);
      if (!button) return null;
      button.listeners.click[0]();
      return document.getElementById("runkv").innerHTML;
    };
    report.headerByPair = Object.fromEntries(
      [...D.pairs, ""].map(key => [key, headerAfter(key)]));
    // a run's own slow-read threshold: reloading computes it again
    slowThreshold = -123;
    await load();
    report.thresholdRecomputed = slowThreshold !== -123;
    // each in-flight lane draws its own producer's pairs (one area a series;
    // every area asks for the lanes' common scale once)
    let areas = 0;
    const scale = maxInflight;
    maxInflight = () => { areas += 1; return scale(); };
    D.pairs = ["A→B", "C→B"];
    D.inflight = { "A→B": [[view[0], 1]], "C→B": [[view[0], 1]] };
    pairSel = null; areas = 0; draw();
    report.inflightAreasUnfiltered = areas;
    pairSel = "A→B"; areas = 0; draw();
    report.inflightAreasOfOnePair = areas;
  `;
  const combined = scripts.join("\n;\n") + "\n;\n" + driver;
  const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
  await new AsyncFunction("report", combined)(report);
} catch (error) {
  report.noJsError = false;
  report.error = String((error && error.stack) || error);
}
console.log(JSON.stringify(report));
