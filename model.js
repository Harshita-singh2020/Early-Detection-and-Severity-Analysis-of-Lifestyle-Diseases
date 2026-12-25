// Runs the exported stacked model in the browser.
const sigmoid = z => 1 / (1 + Math.exp(-z));
const linear = (m, x) => sigmoid(m.w.reduce((s, w, i) => s + w * x[i], m.b));
function tree(t, x) {
  let n = 0;
  while (t.l[n] !== -1) n = Math.fround(x[t.f[n]]) <= t.t[n] ? t.l[n] : t.r[n];
  return t.p[n];
}
function predict(model, raw) {
  const x = model.features.map((f, i) => (raw[f] - model.mean[i]) / model.scale[i]);
  const base = [linear(model.lr, x), tree(model.dt, x),
    model.rf.reduce((s, t) => s + tree(t, x), 0) / model.rf.length];
  return { base, risk: linear(model.meta, base) };
}
function advice(v, risk) {
  const a = [];
  if (v.chol >= 240) a.push("Cholesterol is high. Cut down on fried and fatty food and ask a doctor about a lipid test.");
  if (v.trestbps >= 130) a.push("Resting blood pressure is raised. Reduce salt and check it regularly.");
  if (v.fbs === 1) a.push("Fasting blood sugar is above 120 mg/dl. Ask a doctor to check for diabetes.");
  if (v.thalach < 0.7 * (220 - v.age)) a.push("Peak heart rate is low for your age. Ask a doctor before increasing exercise.");
  if (v.exang === 1 || v.cp === 4) a.push("Chest symptoms need a doctor’s review soon. Sudden or severe chest pain is an emergency.");
  if (risk >= 0.35) a.push("Book a check-up with a doctor to discuss this result.");
  if (!a.length) a.push("Keep active, eat a balanced diet and continue routine check-ups.");
  return a;
}
if (typeof module !== "undefined") module.exports = { predict, advice };
