/* Exact causal work and selected token traces. All inputs are bundled locally. */
(() => {
  "use strict";
  const data = globalThis.CAUSAL_WORK;
  const $ = id => document.getElementById(id);
  const letters = "ABCD";
  const colors = ["#65ded5", "#b4a5ff", "#ffa785", "#dce78f"];
  const format = value => value.toLocaleString("en-US");
  const tile = data.tile;
  const mask = $("mask");
  const state = { ranks: 8, length: 256, mode: "native", metric: "executed", query: 175, key: 55, filter: null, order: null, mirror: false };
  const initial = { ...state };
  let timer = null;
  const cases = () => data.cases[state.ranks + "-" + state.length];
  function selected() {
    if (state.mode !== "custom") return cases()[state.mode];
    const tileOwners = cases().native.tileOwners;
    const order = state.order || [0, 1, 2, 3];
    const tileCells = tileOwners.map(rank => order[rank]);
    return {tileCells, tileOwners, moved: 0, ...counts(tileCells)};
  }
  const index = (rowCell, columnCell) => 2 * Math.floor(rowCell / 2) + columnCell % 2;

  function counts(cells) {
    const result = {valid: [0, 0, 0, 0], executed: [0, 0, 0, 0]};
    cells.forEach((q, y) => {
      for (let x = 0; x <= y; x++) {
        const cell = index(q, cells[x]);
        result.executed[cell] += tile * tile;
        result.valid[cell] += x === y ? tile * (tile + 1) / 2 : tile * tile;
      }
    });
    return result;
  }

  function paint(canvas, entry, options = {}) {
    const size = Math.max(1, canvas.getBoundingClientRect().width);
    const pixels = Math.round(size * Math.min(window.devicePixelRatio || 1, 2.5));
    if (canvas.width !== pixels || canvas.height !== pixels) {
      canvas.width = pixels;
      canvas.height = pixels;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(pixels / size, 0, 0, pixels / size, 0, 0);
    ctx.clearRect(0, 0, size, size);
    const cells = entry.tileCells;
    const n = cells.length, step = size / n, gap = Math.min(step * .14, 2.8);
    const qTile = Math.floor(state.query / tile), kTile = Math.floor(state.key / tile);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const cell = index(cells[y], cells[x]);
        const dx = x * step + gap / 2, dy = y * step + gap / 2, side = step - gap;
        ctx.fillStyle = "#283c45";
        ctx.fillRect(dx, dy, side, side);
        if (x > y) continue;
        ctx.fillStyle = colors[cell];
        ctx.globalAlpha = options.interactive && state.filter !== null && state.filter !== cell ? .19 : 1;
        if (options.metric === "valid" && x === y) {
          ctx.beginPath();
          ctx.moveTo(dx, dy); ctx.lineTo(dx, dy + side); ctx.lineTo(dx + side, dy + side);
          ctx.closePath(); ctx.fill();
        } else {
          ctx.fillRect(dx, dy, side, side);
        }
        ctx.globalAlpha = 1;
      }
    }
    if (options.interactive) {
      if (state.mirror) {
        const rx = (n - 1 - kTile) * step + 1, ry = (n - 1 - qTile) * step + 1;
        ctx.lineWidth = 4; ctx.strokeStyle = "#17252a";
        ctx.strokeRect(rx, ry, step - 2, step - 2);
        ctx.save();
        ctx.setLineDash([Math.max(2,step*.22), Math.max(2,step*.12)]);
        ctx.lineWidth = 2; ctx.strokeStyle = "#ffe7a0";
        ctx.strokeRect(rx, ry, step - 2, step - 2);
        ctx.restore();
      }
      const x = kTile * step + 1, y = qTile * step + 1;
      ctx.lineWidth = 4; ctx.strokeStyle = "#17252a";
      ctx.strokeRect(x, y, step - 2, step - 2);
      ctx.lineWidth = 2; ctx.strokeStyle = "#fff";
      ctx.strokeRect(x, y, step - 2, step - 2);
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, qTile*step, Math.max(2, gap), step);
      ctx.fillRect(kTile*step, 0, step, Math.max(2, gap));
    }
  }

  function paintAll() {
    const eight = data.cases["8-256"];
    paint($("mini-native"), eight.native);
    paint($("mini-paired"), eight.paired);
    paint(mask, selected(), {interactive: true, metric: state.metric});
  }

  function tileInfo(y, x) {
    const cells = selected().tileCells;
    const assigned = index(cells[y], cells[x]);
    const valid = x < y ? tile * tile : x === y ? tile * (tile + 1) / 2 : 0;
    const executed = x <= y ? tile * tile : 0;
    return {assigned, valid, executed};
  }

  function showMirror(y, x, assigned) {
    $("mirror-toggle").setAttribute("aria-pressed", String(state.mirror));
    $("mirror-legend").hidden = $("mirror-insight").hidden = !state.mirror;
    if (!state.mirror) {
      $("mirror-summary").textContent = "";
      return;
    }
    const last = state.length - 1, n = state.length / tile;
    const flipped = tileInfo(n - 1 - y, n - 1 - x).assigned;
    const location = assigned === flipped ? "Both coordinates lie in the rectangle for cell " + letters[assigned] + "." :
      "The coordinates span cell " + letters[assigned] + " and cell " + letters[flipped] + ".";
    const relation = state.key === state.query ? "Both are on the diagonal." :
      state.key < state.query ? "The reflected pair is masked." : "The reflected pair is visible.";
    $("mirror-summary").textContent = "(" + state.query + ", " + state.key + ") ↔ (" +
      (last - state.query) + ", " + (last - state.key) + "). " + relation + " " + location;
    const cells = selected().tileCells;
    const symmetric = cells.every((cell, i) => cell === cells[n - 1 - i]);
    $("mirror-placement").textContent = symmetric ?
      "Every cell keeps its token labels under reversal. Strictly visible pairs correspond to equally many future pairs inside each cell rectangle." :
      "Some early and late tokens have different cell labels. The two sides of the mask can place different amounts of work in a cell.";
  }

  function updateTrace() {
    const y = Math.floor(state.query / tile), x = Math.floor(state.key / tile);
    const info = tileInfo(y, x), allowed = state.key <= state.query;
    $("query-out").textContent = state.query;
    $("key-out").textContent = state.key;
    $("query").value = state.query;
    $("key").value = state.key;
    $("visible-interval").style.width = (100*(state.query+1)/state.length)+"%";
    $("key-marker").style.left = (100*(state.key+.5)/state.length)+"%";
    const first = "Query " + state.query + " can read keys 0–" + state.query + ". ";
    const second = allowed
      ? "Key " + state.key + " is visible to it in cell " + letters[info.assigned] + "."
      : "Key " + state.key + " is in its future and is masked.";
    $("pair-description").textContent = first + second;
    const status = info.executed ? " evaluated positions." : " evaluated positions (skipped).";
    $("tile-description").textContent = "Tile Q " + y*tile + "–" + ((y+1)*tile-1) +
      " × K " + x*tile + "–" + ((x+1)*tile-1) + " · cell " + letters[info.assigned] +
      " · " + info.valid + " valid pairs · " + info.executed + status;
    document.querySelectorAll("#strip button").forEach((b, i) => {
      b.dataset.current = String(i === y);
    });
    showMirror(y, x, info.assigned);
    paint(mask, selected(), {interactive:true, metric:state.metric});
  }

  function makeCells() {
    for (let i = 0; i < 4; i++) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "cell";
      button.style.setProperty("--color", colors[i]);
      button.innerHTML = '<span class="letter"></span><span class="coord"></span><span class="value"></span><span class="track"><span class="bar"></span><span class="baseline-mark"></span></span><span class="cell-delta"></span>';
      button.querySelector(".letter").textContent = letters[i];
      button.querySelector(".coord").textContent = "Q" + Math.floor(i/2) + " × K" + i%2;
      button.addEventListener("click", () => {
        state.filter = state.filter === i ? null : i;
        render();
      });
      $("cells").append(button);
    }
  }

  function updateStrip(entry) {
    const container = $("strip");
    container.replaceChildren();
    entry.tileCells.forEach((cell, i) => {
      const b = document.createElement("button"), owner = entry.tileOwners[i];
      const incoming = Math.floor((i*tile) / (state.length/state.ranks));
      const moved = owner !== incoming;
      b.type = "button";
      b.textContent = letters[cell];
      b.dataset.moved = String(moved);
      b.style.setProperty("--color", colors[cell]);
      b.title = "Tokens " + i*tile + "–" + ((i+1)*tile-1) + " · cell " + letters[cell] +
        " · rank " + (moved ? incoming + " to " + owner : owner);
      b.setAttribute("aria-label", b.title);
      b.addEventListener("click", () => {
        stopSweep();
        state.query = i * tile + state.query % tile;
        updateTrace();
      });
      container.append(b);
    });
    $("strip-scale").textContent = entry.tileCells.length + " tiles · " + (state.length/state.ranks) + " input tokens per process";
  }

  function explanation(entry) {
    if (state.mode === "custom") return "Each rank keeps its original input chunk. The cell letters on the four ranks determine which tiles each cell computes.";
    if (state.mode === "native") return "The chunks follow the row-major order of the process grid. Later queries have more visible keys, so the four cells get unequal shares.";
    if (state.mode === "repair") return "The process groups stay fixed. Moving " + entry.moved + " input rows pairs early and late tiles inside each cell; the reverse transfer restores the output layout.";
    if (state.ranks === 4) return "This placement minimises the peak valid-pair count over all 24 zero-move assignments. One lane per cell leaves a gap above the mean.";
    return "Each cell groups an early rank with its reversed late rank. The input rows stay on their original ranks and the four loads match.";
  }

  function chunkOrder(entry) {
    const tilesPerRank = state.length / (4 * tile);
    return [0, 1, 2, 3].map(rank => entry.tileCells[rank * tilesPerRank]);
  }

  function showPlacement(entry) {
    const lab = $("placement-lab");
    lab.hidden = state.ranks !== 4 || state.mode === "repair";
    if (lab.hidden) return;
    const order = chunkOrder(entry);
    document.querySelectorAll(".rank-chip").forEach((chip, rank) => {
      chip.textContent = letters[order[rank]];
      chip.style.setProperty("--color", colors[order[rank]]);
      chip.setAttribute("aria-label", "Rank " + rank + ", cell " + letters[order[rank]]);
    });
    const peak = Math.max(...entry.valid);
    const best = Math.max(...cases().paired.valid);
    const mean = state.length * (state.length + 1) / 8;
    $("placement-result").textContent = "Peak " + format(peak) + " valid pairs · mean " + format(mean) +
      ". " + (peak === best ? "This order attains the minimum across all 24." :
      "The best ordering reaches " + format(best) + ".");
  }

  function render() {
    stopSweep();
    $("ranks").value = String(state.ranks);
    $("length").value = String(state.length);
    $("paired-option").textContent = state.ranks === 4 ? "Best zero-move" : "Folded";
    $("custom-option").disabled = state.ranks !== 4;
    $("custom-option").hidden = state.ranks !== 4;
    $("layout").value = state.mode;
    $("metric").value = state.metric;
    for (const id of ["query","key"]) $(id).max = state.length - 1;
    state.query = Math.min(state.query, state.length - 1);
    state.key = Math.min(state.key, state.length - 1);
    const entry = selected(), values = counts(entry.tileCells)[state.metric];
    const ceiling = Math.max(...values, ...Object.values(cases()).flatMap(c => c[state.metric]));
    const baseline = cases().native[state.metric];
    const unit = state.metric === "valid" ? "valid pairs" : "executed positions";
    [...$("cells").children].forEach((b, i) => {
      b.querySelector(".value").textContent = format(values[i]);
      b.querySelector(".bar").style.width = (100 * values[i] / ceiling) + "%";
      b.querySelector(".baseline-mark").style.left = (100 * baseline[i] / ceiling) + "%";
      const difference = values[i] - baseline[i];
      b.querySelector(".cell-delta").textContent = difference === 0 ? "At contiguous baseline" :
        (difference > 0 ? "+" : "−") + format(Math.abs(difference)) + " vs. contiguous";
      b.setAttribute("aria-pressed", String(state.filter === i));
      b.setAttribute("aria-label", "Cell " + letters[i] + ", " + format(values[i]) + " " + unit + ", contiguous baseline " + format(baseline[i]) + ". Toggle highlight.");
    });
    $("sum").textContent = format(values.reduce((a,b)=>a+b));
    $("peak").textContent = format(Math.max(...values));
    $("moved").textContent = format(entry.moved);
    if (state.filter === null) {
      $("case-note").textContent = explanation(entry);
    } else {
      const total = values.reduce((a,b)=>a+b);
      $("case-note").textContent = "Cell " + letters[state.filter] + " handles " +
        format(values[state.filter]) + " of " + format(total) + " " + unit + " per head (" +
        (100*values[state.filter]/total).toFixed(1) + "%). Select it again to restore all four cells.";
    }
    const active = state.mode==="paired" && state.ranks===8 && state.length===256 && state.metric==="executed" ? "balance"
      : state.mode==="paired" && state.ranks===4 && state.length===128 && state.metric==="valid" ? "obstruction"
      : state.mode==="repair" && state.ranks===8 && state.length===256 && state.metric==="executed" ? "repair" : "";
    document.querySelectorAll("[data-scenario]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.scenario===active)));
    updateStrip(entry);
    showPlacement(entry);
    updateTrace();
  }

  function drawTimings() {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns,"svg");
    svg.setAttribute("viewBox","0 0 420 118");
    svg.setAttribute("role","img");
    svg.setAttribute("aria-label","CPU timings in milliseconds. Contiguous was faster in runs one and three; folded was faster in run two. Exact values follow in the table.");
    function draw(name, props, content) {
      const node = document.createElementNS(ns,name);
      Object.entries(props).forEach(([k,v]) => node.setAttribute(k,v));
      if(content!==undefined)node.textContent = content;
      svg.append(node);
    }
    const pos = n => 72 + ((n-9)/8)*327;
    for (const tick of [9,11,13,15,17]) {
      const x=pos(tick);
      draw("line",{x1:x,y1:9,x2:x,y2:93,stroke:"#dbe1dc"});
      draw("text",{x,y:109,"text-anchor":"middle",fill:"#4e6664","font-size":11},String(tick));
    }
    data.timings.forEach((t,i) => {
      const y=19+i*30, n=pos(t.native), f=pos(t.folded);
      draw("text",{x:0,y:y+4,fill:"#395754","font-size":12},"Run "+(i+1));
      draw("line",{x1:n,y1:y,x2:f,y2:y,stroke:"#9fafa6","stroke-width":2});
      draw("circle",{cx:n,cy:y,r:5,fill:"#14675e"});
      draw("rect",{x:f-3.6,y:y-3.6,width:7.2,height:7.2,fill:"#ad5035",transform:"rotate(45 "+f+" "+y+")"});
      const tr=$("time-table").tBodies[0].insertRow();
      const label=document.createElement("th"); label.scope="row"; label.textContent="Run "+(i+1); tr.append(label);
      [t.native,t.folded].forEach(v=>{tr.insertCell().textContent=v.toFixed(2)+" ms";});
    });
    $("time-chart").append(svg);
  }

  for (const [id, prop] of [["ranks","ranks"],["length","length"],["layout","mode"],["metric","metric"]]) {
    $(id).addEventListener("change", e => {
      state[prop] = id==="ranks" || id==="length" ? Number(e.target.value) : e.target.value;
      if (state.ranks !== 4 && state.mode === "custom") state.mode = "native";
      render();
    });
  }
  document.querySelectorAll("[data-swap]").forEach(button => button.addEventListener("click", () => {
    const left = Number(button.dataset.swap);
    const order = chunkOrder(selected());
    [order[left], order[left+1]] = [order[left+1], order[left]];
    state.order = order;
    state.mode = "custom";
    render();
  }));
  for (const id of ["query","key"]) $(id).addEventListener("input", e => {
    stopSweep();
    state[id] = Number(e.target.value);
    updateTrace();
  });
  function applyScenario(name) {
    Object.assign(state, initial, {mode:name==="repair"?"repair":"paired", mirror:state.mirror});
    if(name==="obstruction")Object.assign(state,{ranks:4,length:128,metric:"valid",query:87,key:27});
    render();
  }
  document.querySelectorAll("[data-scenario]").forEach(b=>b.addEventListener("click",()=>applyScenario(b.dataset.scenario)));
  $("reset").addEventListener("click",()=>{Object.assign(state,initial); render();});
  mask.addEventListener("click", e => {
    stopSweep();
    const rect=mask.getBoundingClientRect(), n=state.length/tile;
    const tileAt=(coord, start, width)=>Math.min(n-1,Math.max(0,Math.floor(n*(coord-start)/width)));
    const y=tileAt(e.clientY,rect.top,rect.height), x=tileAt(e.clientX,rect.left,rect.width);
    state.query=y*tile+state.query%tile; state.key=x*tile+state.key%tile;
    updateTrace();
  });
  mask.addEventListener("keydown", e => {
    const keys = {ArrowUp:["query",-tile],ArrowDown:["query",tile],ArrowLeft:["key",-tile],ArrowRight:["key",tile]};
    if (!keys[e.key]) return;
    stopSweep();
    e.preventDefault();
    const [field,inc]=keys[e.key];
    state[field]=Math.max(0,Math.min(state.length-1,state[field]+inc));
    updateTrace();
  });
  function stopSweep() {
    if (timer !== null) window.clearInterval(timer);
    timer = null;
    $("trace-play").textContent = "Play query sweep";
    $("trace-play").setAttribute("aria-pressed","false");
    $("pair-description").setAttribute("aria-live","polite");
    $("mirror-summary").setAttribute("aria-live","polite");
  }
  $("trace-play").addEventListener("click", ()=>{
    if (timer !== null) { stopSweep(); return; }
    state.query = 0;
    $("pair-description").setAttribute("aria-live","off");
    $("mirror-summary").setAttribute("aria-live","off");
    $("trace-play").textContent = "Pause sweep";
    $("trace-play").setAttribute("aria-pressed","true");
    updateTrace();
    timer=window.setInterval(()=>{
      state.query=Math.min(state.length-1,state.query+Math.max(1,state.length/128));
      if (state.query===state.length-1) stopSweep();
      updateTrace();
    },65);
  });
  $("mirror-toggle").addEventListener("click", () => {
    stopSweep();
    state.mirror = !state.mirror;
    updateTrace();
  });
  document.addEventListener("visibilitychange",()=>{if(document.hidden)stopSweep();});
  if (location.protocol==="file:" && !document.documentElement.dataset.standalone) {
    for (const [key,href] of [["paper","../manuscript.pdf"],["repo","../README.md"],["license","../LICENSE"],["measurement","../research/README.md"]]) {
      document.querySelectorAll("[data-"+key+"]").forEach(link=>{link.href=href;});
    }
  }
  makeCells();
  drawTimings();
  const params = new URLSearchParams(location.search);
  const preset = params.get("case");
  state.mirror = params.get("mirror") === "1";
  if (["balance", "obstruction", "repair"].includes(preset)) applyScenario(preset);
  else render();
  paintAll();
  if ("ResizeObserver" in window) {
    const observer=new ResizeObserver(paintAll);
    [mask,$("mini-native"),$("mini-paired")].forEach(c=>observer.observe(c));
  } else window.addEventListener("resize",paintAll);
})();
