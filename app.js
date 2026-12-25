// [key, label, min, max, example] or [key, label, {value: text}]
const FIELDS = [
  ["age", "Age (years)", 20, 90, 50],
  ["sex", "Sex", { 0: "Female", 1: "Male" }],
  ["cp", "Chest pain type", { 1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "No chest pain (asymptomatic)" }],
  ["trestbps", "Resting blood pressure (mm Hg)", 80, 220, 120],
  ["chol", "Serum cholesterol (mg/dl)", 100, 600, 200],
  ["fbs", "Fasting sugar above 120 mg/dl", { 0: "No", 1: "Yes" }],
  ["restecg", "Resting ECG", { 0: "Normal", 1: "ST-T abnormality", 2: "Left ventricular hypertrophy" }],
  ["thalach", "Maximum heart rate", 60, 220, 150],
  ["exang", "Angina during exercise", { 0: "No", 1: "Yes" }],
  ["oldpeak", "ST depression (oldpeak)", 0, 7, 0],
  ["slope", "Slope of peak ST segment", { 1: "Upsloping", 2: "Flat", 3: "Downsloping" }],
  ["ca", "Major vessels seen on fluoroscopy", { 0: "0", 1: "1", 2: "2", 3: "3" }],
  ["thal", "Thallium test", { 3: "Normal", 6: "Fixed defect", 7: "Reversible defect" }]
];
const $ = id => document.getElementById(id);
const pct = v => (100 * v).toFixed(1) + "%";
$("fields").innerHTML = FIELDS.map(([k, label, a, b, ex]) => `<label>${label}` +
  (typeof a === "object"
    ? `<select name="${k}" required><option value="">Choose</option>${Object.entries(a).map(([v, t]) => `<option value="${v}">${t}</option>`).join("")}</select>`
    : `<input name="${k}" type="number" min="${a}" max="${b}" step="${k === "oldpeak" ? 0.1 : 1}" placeholder="e.g. ${ex}" required>`) +
  "</label>").join("");

let model;
fetch("model.json").then(r => { if (!r.ok) throw 0; return r.json(); }).then(m => {
  model = m;
  $("go").disabled = false;
  $("perf").innerHTML = "<tr><th>Model</th><th>Test accuracy</th><th>10-fold cross-validation</th></tr>" +
    m.results.map(r => `<tr><td>${r.name}</td><td>${pct(r.test)}</td><td>${pct(r.cv)} ± ${pct(r.std)}</td></tr>`).join("");
  const [[tn, fp], [fn, tp]] = m.cm;
  $("cm").textContent = `Stacked model on the test set: ${tp} true positives, ${tn} true negatives, ${fp} false positives, ${fn} false negatives.`;
}).catch(() => $("status").textContent = "The model did not load. Run python train.py, then serve the docs folder over HTTP.");

$("form").addEventListener("input", () => $("result").innerHTML = "<p>Select “Estimate risk” to see a result.</p>");
$("form").addEventListener("submit", e => {
  e.preventDefault();
  const v = Object.fromEntries([...new FormData(e.target)].map(([k, x]) => [k, Number(x)]));
  const { base, risk } = predict(model, v);
  const level = risk < 0.35 ? "Low" : risk < 0.65 ? "Moderate" : "High";
  $("result").innerHTML = `<h2 class="${level}">${level} risk</h2>
    <p>Model score: ${pct(risk)}</p><meter min="0" max="1" low="0.35" high="0.65" optimum="0" value="${risk}"></meter>
    <p>Logistic Regression ${pct(base[0])}, Decision Tree ${pct(base[1])}, Random Forest ${pct(base[2])}</p>
    <h3>Suggestions</h3><ul>${advice(v, risk).map(t => `<li>${t}</li>`).join("")}</ul>
    <p>The risk bands describe the model score. They do not measure how severe a disease is.</p>`;
  $("result").scrollIntoView({ block: "nearest" });
});
