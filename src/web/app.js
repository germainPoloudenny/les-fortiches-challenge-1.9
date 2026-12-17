"use strict";
const el = id => document.getElementById(id);
const columns = {
  ctf: [["defocus_nm", "Defocus (nm)"], ["astigmatism_nm", "Astigmatism (nm)"], ["astigmatism_deg", "Axis (°)"]],
  diff: [["specimen", "Specimen"], ["a_A", "Cell (Å)"]]
};
const specimens = {au: "Au", si: "Si", sto: "SrTiO₃"};
let data, active, request = 0;

function showUncertainty(u) {
  const box = el("uncertainty"), fields = el("noiseValues");
  box.hidden = !u;
  fields.replaceChildren();
  if (!u) return;
  function add(label, value) {
    const pair = document.createElement("div");
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = label;
    dd.textContent = value;
    pair.append(dt,dd);
    fields.append(pair);
  }
  const spread = (value,unit) => value == null ? "Unresolved" : value.toPrecision(2) + " " + unit;
  const messages = {
    "noise-free": "Simulated without counting noise. Model and calibration errors may still affect this estimate.",
    adjusted: "Uncertainty unavailable after alignment or background correction.",
    boundary: "Fit near a parameter limit. Local errors are unreliable.",
    singular: "The image does not constrain all fitted parameters."
  };
  let note = messages[u.status];
  if (u.status === "lens") {
    add("Defocus",spread(u.df_se_nm,"nm"));
    add("Astigmatism",spread(u.ast_se_nm,"nm"));
    add("Axis",spread(u.axis_se_deg,"°"));
    note = "Estimated standard errors from counting noise alone, assuming the fitted specimen model.";
    if (u.axis_se_deg == null) note += " Astigmatism is too weak to resolve its magnitude and axis reliably.";
  } else if (u.status === "pattern") {
    add("Cell spread",spread(u.cell_sd_A,"Å"));
    add("Same material",u.same + " / " + u.repeats);
    add("Rejected",String(u.rejected));
    note = "Standard deviation among repeat fits identifying the same material. Simulations use the fitted template and dose. Agreement measures repeatability, not identification accuracy.";
  }
  el("noiseNote").textContent = note || "Uncertainty unavailable.";
}

async function select(row) {
  const token = ++request;
  active = row.case;
  for (const tr of document.querySelectorAll("tbody tr")) {
    tr.setAttribute("aria-selected", tr.dataset.id === active);
  }
  el("case").textContent = active;
  clearFrames();
  const preview = el("preview");
  preview.hidden = false;
  preview.textContent = (data.images || data.previews) ? "Loading…" : "Install the starter kit in data/kit to view images.";
  if (!data.images && !data.previews) { showUncertainty(row.uncertainty); return; }
  try {
    const report = data.report;
    const route = report ? "/comparison/" + encodeURIComponent(report) + "/" : data.previews ? "/preview/" : "/image/";
    const response = await fetch(route + encodeURIComponent(active));
    if (!response.ok) throw new Error(await response.text());
    const ctf = active.startsWith("ctf-");
    const n = ctf ? 224 : 256;
    const result = (report || data.previews) ? await response.json() : null;
    const pixels = result ? Uint8Array.from(atob(result.frames), c => c.charCodeAt(0))
                          : new Uint8Array(await response.arrayBuffer());
    if (token !== request) return;
    const w = result?.width ?? n, h = result?.height ?? n;
    if (pixels.length !== w*h*(result ? 3 : 1)) throw new Error("Unexpected detector size");
    draw("image", pixels.subarray(0,w*h), w,h);
    if (result) {
      draw("prediction", pixels.subarray(w*h,2*w*h), w,h);
      draw("residual", pixels.subarray(2*w*h), w,h);
      el("cc").textContent = result.cc.toFixed(5);
      el("rmse").textContent = result.rmse.toPrecision(4);
      el("legend").textContent = "Observed − predicted · Blue below zero, white at zero, red above zero. Scale ±" + result.limit.toPrecision(3) + (result.limit > 3*result.rmse ? " (minimum scale)." : " (3 × RMSE).");
      el("caption").textContent = ctf
        ? "Aligned TEM intensities relative to the image mean. Both views use the same contrast."
        : "Registered diffraction template. Log intensities relative to the mean in the 0.235–0.83 Å⁻¹ band. Black pixels in the residual are excluded.";
    } else {
      el("caption").textContent = "Run analysis to compare this image with the fitted model.";
    }
    showUncertainty(result?.uncertainty ?? row.uncertainty);
    preview.hidden = true;
    el("frames").hidden = false;
    el("model").hidden = el("difference").hidden = el("quality").hidden = !result;
    el("size").textContent = (data.previews ? "Preview · " : "") + w + " × " + h + " px";
  } catch (error) {
    if (token === request) preview.textContent = error.message;
  }
}

function clearFrames() {
  showUncertainty(null);
  el("frames").hidden = el("quality").hidden = true;
  el("size").textContent = el("caption").textContent = "";
}

function draw(id, pixels, width, height) {
  const canvas = el(id);
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  const frame = context.createImageData(width,height);
  pixels.forEach((v,i) => {
    const fade = 255 - 2 * Math.abs(v - 128);
    const color = id !== "residual" || !v ? [v,v,v] :
      v < 128 ? [fade,fade,255] : [255,fade,fade];
    frame.data.set([...color,255],4*i);
  });
  context.putImageData(frame,0,0);
}

function render(example) {
  if (!data) return;
  const part = el("part").value;
  const fields = [["case", "Case"], ...columns[part]];
  if (data.images || data.previews) fields.push(["dose", "e⁻/px"]);
  const rows = data.rows.filter(r => r.case.startsWith(part + "-") && (!el("dose").value || r.dose === el("dose").value));
  el("count").textContent = rows.length + " cases";
  const finding = el("finding");
  if (part === "ctf") {
    finding.textContent = "48 separate simulations at −22 nm · Mean absolute defocus error fell from 20.33 to 0.005 nm after fitting.";
  } else {
    finding.textContent = "Predicted materials · " + Object.entries(specimens)
      .map(([key,name]) => rows.filter(r => r.specimen === key).length + " " + name).join(" · ");
  }
  const head = document.querySelector("thead"), body = document.querySelector("tbody");
  head.replaceChildren();
  body.replaceChildren();
  const header = head.insertRow();
  for (const [,title] of fields) {
    const th = document.createElement("th");
    th.textContent = title;
    header.append(th);
  }
  for (const row of rows) {
    const tr = body.insertRow();
    tr.dataset.id = row.case;
    tr.onclick = () => select(row);
    for (const [key] of fields) {
      const cell = tr.insertCell();
      if (key === "case") {
        const button = document.createElement("button");
        button.textContent = row.case;
        cell.append(button);
      } else if (key === "dose") cell.textContent = row.dose;
      else if (key === "specimen") cell.textContent = specimens[row.specimen];
      else cell.textContent = Number(row[key]).toFixed(key === "a_A" ? 6 : 3);
    }
  }
  document.querySelector(".scroll").scrollTop = 0;
  if (rows.length) {
    const row = example ? rows.find(r => r.case === example) : rows[0];
    select(row);
    if (example) {
      const button = body.querySelector('[aria-selected="true"] button');
      button.focus({preventScroll:true});
      button.scrollIntoView({block:"center", inline:"nearest"});
    }
  }
  else {
    ++request;
    el("case").textContent = "No matching cases";
    clearFrames();
    el("preview").hidden = true;
    el("size").textContent = el("caption").textContent = "";
  }
}

async function load(run) {
  el("saved").disabled = el("run").disabled = el("export").disabled = true;
  el("status").textContent = run ? "Processing 92 cases locally. Keep this tab open. The table shows the previous results." : "Reading saved predictions…";
  try {
    const response = run ? await fetch("/analyze", {method:"POST", headers:{"X-Local-App":"1"}}) : await fetch("/saved");
    if (!response.ok) throw new Error(await response.text());
    data = await response.json();
    document.querySelector(".workspace").classList.toggle("comparison", !!(data.report || data.previews));
    el("source").textContent = run ? "Local analysis · 92 cases" : "Saved predictions · 92 cases";
    el("path").textContent = data.source;
    el("status").textContent = data.missing.length ? "Required to run locally — " + data.missing.join(", ") + ". See README for setup." : "60 TEM images · 32 diffraction patterns";
    if (data.previews) el("status").textContent = "Half-size previews · Full-resolution metrics" +
      (data.missing.length ? " · To rerun, see README for setup." : " · Run analysis for full-size views.");
    if (data.uncertaintyWarning) el("status").textContent += " · " + data.uncertaintyWarning;
    const dose = el("dose");
    dose.hidden = !data.images && !data.previews;
    dose.replaceChildren(new Option("All doses", ""));
    if (data.images || data.previews) {
      for (const d of new Set(data.rows.map(row => row.dose))) dose.add(new Option(d === "noise-free" ? "Noise-free" : d + " e⁻/px", d));
    }
    render();
  } catch (error) {
    el("status").textContent = error.message;
    if (!data) el("source").textContent = "Predictions unavailable";
  } finally {
    el("saved").disabled = false;
    el("run").disabled = !data || data.missing.length > 0;
    el("export").disabled = !data;
  }
}
el("method").onclick = () => {
  for (const button of document.querySelectorAll("[data-example]")) button.disabled = !data;
  el("guide").showModal();
};
for (const button of document.querySelectorAll("[data-example]")) {
  button.onclick = () => {
    el("guide").close();
    const key = button.dataset.example;
    el("part").value = key.split("-")[0];
    el("dose").value = "";
    render(key);
  };
}
el("dose").onchange = el("part").onchange = () => render();
el("saved").onclick = () => load(false);
el("run").onclick = () => load(true);
el("export").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([data.csv], {type:"text/csv"}));
  a.download = "predictions.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
};
load(false);
