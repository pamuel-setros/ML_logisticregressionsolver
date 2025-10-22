// Simple logistic regression trainer for 2D points (x,y) -> label 0/1

// Data
let points = [];

const lossLog = document.getElementById('lossLog');
const csvFile = document.getElementById('csvFile');
const csvText = document.getElementById('csvText');
const loadCsvText = document.getElementById('loadCsvText');
const runBtn = document.getElementById('runGD');
const resetBtn = document.getElementById('reset');
const lrInput = document.getElementById('lr');
const epochsInput = document.getElementById('epochs');
const outEveryInput = document.getElementById('outEvery');
const paramCsv = document.getElementById('paramCsv');
const copyParams = document.getElementById('copyParams');

// Model params: w0 + w1*x + w2*y
let w = [Math.random()-0.5, Math.random()-0.5, Math.random()-0.5];

function sigmoid(z){ return 1/(1+Math.exp(-z)); }

function predict(x,y){ return sigmoid(w[0] + w[1]*x + w[2]*y); }

function parseCSV(text){
  // Accept rows with either:
  //  - feature,label  (1 feature + label)
  //  - f1,f2,label    (2 features + label)
  //  - f1,f2          (2 features, label missing -> skipped)
  const lines = text.split(/\r?\n/).map(l=>l.trim()).filter(Boolean);
  const parsed = [];
  for(const line of lines){
    const parts = line.split(',').map(p=>p.trim());
    if(parts.length<2) continue;
    // try parsing numbers
    const nums = parts.map(p=>{ const v = parseFloat(p); return Number.isFinite(v)?v:NaN });
    // if two parts only: could be (feature,label) or (f1,f2) - decide by checking if second is 0/1
    if(parts.length===2){
      const a = nums[0]; const b = nums[1];
      if(Number.isFinite(a) && Number.isFinite(b)){
        // if second value is exactly 0 or 1 treat as label
        if(Number.isInteger(b) && (b===0 || b===1)){
          parsed.push({features:[a], label: b});
        } else {
          // treat as two features, but no label => skip (user should provide label)
          // alternatively, if you want to default label, change here. We'll skip.
          // For backward-compatibility we'll treat it as two features with label 0.
          parsed.push({features:[a,b], label: 0});
        }
      }
      continue;
    }
    // 3 or more parts: interpret first N-1 as features and last as label
    const last = nums[nums.length-1];
    if(!Number.isFinite(last)) continue;
    const lab = Number.isInteger(last) && (last===0 || last===1) ? last : (last?1:0);
    const feats = nums.slice(0, nums.length-1);
    if(feats.every(v=>Number.isFinite(v)) && feats.length>=1 && feats.length<=2){
      parsed.push({features:feats, label: lab});
    }
  }
  return parsed;
}

csvFile.addEventListener('change', e=>{
  const f = e.target.files[0];
  if(!f) return;
  const reader = new FileReader();
  reader.onload = ev=>{
    const parsed = parseCSV(ev.target.result);
    if(parsed.length) {
      points = parsed;
      autoNormalize();
      lossLog.textContent = `Loaded ${points.length} points.`;
    } else {
      lossLog.textContent = 'No valid rows found in CSV.';
    }
  };
  reader.readAsText(f);
});

loadCsvText.addEventListener('click', ()=>{
  const raw = csvText.value || '';
  const parsed = parseCSV(raw);
  if(parsed.length){ points = parsed; autoNormalize(); lossLog.textContent = `Loaded ${points.length} points from textarea.`; }
  else lossLog.textContent = 'No valid rows found in pasted CSV.';
});

function autoNormalize(){
  // normalize to [-1,1] for plotting and numeric stability
  if(points.length===0) return;
  // determine feature count (1 or 2)
  const D = points[0].features.length;
  // compute min/max per feature
  const mins = Array(D).fill(Infinity);
  const maxs = Array(D).fill(-Infinity);
  for(const p of points){
    for(let j=0;j<D;j++){
      const v = p.features[j]; if(v<mins[j]) mins[j]=v; if(v>maxs[j]) maxs[j]=v;
    }
  }
  for(const p of points){
    p.nf = [];
    for(let j=0;j<D;j++){
      const mid = (mins[j]+maxs[j])/2; const span = (maxs[j]-mins[j]) || 1;
      p.nf[j] = (p.features[j] - mid) / (span/2);
    }
  }
}
// (no visual plotting) user can paste CSV or upload file

// legacy train wrapper kept for compatibility (calls runGradientDescent)
function train(learningRate, epochs){
  runGradientDescent(learningRate, epochs, 0);
}

runBtn.addEventListener('click', ()=>{
  const lr = parseFloat(lrInput.value) || 0.1;
  const epochs = parseInt(epochsInput.value) || 200;
  const outEvery = parseInt(outEveryInput.value) || 0;
  runGradientDescent(lr, epochs, outEvery);
});

resetBtn.addEventListener('click', ()=>{
  points = [];
  w = [Math.random()-0.5, Math.random()-0.5, Math.random()-0.5];
  lossLog.textContent = 'Reset.';
});

copyParams.addEventListener('click', ()=>{
  const text = paramCsv.textContent || '';
  if(!text) return;
  navigator.clipboard.writeText(text).then(()=>{
    copyParams.textContent = 'Copied!';
    setTimeout(()=>copyParams.textContent = 'Copy CSV', 1200);
  }).catch(()=>{ copyParams.textContent = 'Copy failed'; setTimeout(()=>copyParams.textContent='Copy CSV',1200); });
});

function runGradientDescent(learningRate, epochs, outEvery){
  if(points.length===0){ lossLog.textContent = 'No points to train on.'; return; }
  const N = points.length;
  const D = points[0].features.length; // 1 or 2
  // Build X with bias and normalized features
  const X = points.map(p=>[1, ...p.nf.slice(0,D)]);
  const y = points.map(p=>p.label);
  // initialize weights to correct size if needed
  if(!w || w.length !== D+1) w = Array(D+1).fill(0).map(_=>Math.random()-0.5);

  const losses = [];
  const snapshots = [];
  for(let e=0;e<epochs;e++){
    const grads = Array(D+1).fill(0);
    let loss = 0;
    for(let i=0;i<N;i++){
      const xi = X[i];
      let z = 0; for(let j=0;j<D+1;j++) z += w[j]*xi[j];
      const pred = sigmoid(z);
      const err = pred - y[i];
      loss += -(y[i]*Math.log(pred+1e-9) + (1-y[i])*Math.log(1-pred+1e-9));
      for(let j=0;j<D+1;j++) grads[j] += err * xi[j];
    }
    for(let j=0;j<D+1;j++) grads[j] /= N;
    loss /= N;
    for(let j=0;j<D+1;j++) w[j] -= learningRate * grads[j];
    if(outEvery>0 && e%outEvery===0){ snapshots.push({epoch:e, loss, w: w.slice()}); losses.push({epoch:e, loss}); }
  }
  lossLog.textContent = 'Done. Final loss: ' + (losses.length?losses[losses.length-1].loss.toFixed(4):'n/a');
  // output parameters as CSV
  if(outEvery>0 && snapshots.length){
    const rows = [['epoch', ...Array.from({length:D}, (_,i)=>`w${i+1}`), 'bias']];
    // snapshots: include epoch and weights (we'll map w[1..D] then bias as last?)
    // We'll output bias first (w0) then w1... for clarity: epoch,w0,w1,...
    const header = ['epoch', 'w0', ...Array.from({length:D}, (_,i)=>`w${i+1}`)];
    const data = snapshots.map(s=>[s.epoch.toString(), ...s.w.map(v=>v.toString())]);
    const all = [header, ...data];
    paramCsv.textContent = all.map(r=>r.join(',')).join('\n');
  } else {
    const header = ['w0', ...Array.from({length:D}, (_,i)=>`w${i+1}`)];
    const vals = w.map(v=>v.toString());
    paramCsv.textContent = [header.join(','), vals.join(',')].join('\n');
  }
}

