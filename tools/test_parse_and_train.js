// Quick headless test of parsing and training logic extracted from script.js
const fs = require('fs');

const twoFeatureText = fs.readFileSync('./sample.csv','utf8');
function parseCSV(text){
  const lines = text.split(/\r?\n/).map(l=>l.trim()).filter(Boolean);
  const parsed = [];
  for(const line of lines){
    if(line.toLowerCase().startsWith('x,')) continue;
    const parts = line.split(',').map(p=>p.trim());
    if(parts.length<2) continue;
    const nums = parts.map(p=>{ const v = parseFloat(p); return Number.isFinite(v)?v:NaN });
    if(parts.length===2){
      const a = nums[0], b = nums[1];
      if(Number.isInteger(b) && (b===0||b===1)) parsed.push({features:[a], label:b});
      else parsed.push({features:[a,b], label:0});
      continue;
    }
    const last = nums[nums.length-1];
    if(!Number.isFinite(last)) continue;
    const lab = Number.isInteger(last) && (last===0||last===1) ? last : (last?1:0);
    const feats = nums.slice(0, nums.length-1);
    if(feats.every(v=>Number.isFinite(v)) && feats.length>=1 && feats.length<=2) parsed.push({features:feats, label:lab});
  }
  return parsed;
}

function autoNormalize(points){
  if(points.length===0) return;
  const D = points[0].features.length;
  const mins = Array(D).fill(Infinity);
  const maxs = Array(D).fill(-Infinity);
  for(const p of points){ for(let j=0;j<D;j++){ const v=p.features[j]; if(v<mins[j]) mins[j]=v; if(v>maxs[j]) maxs[j]=v; }}
  for(const p of points){ p.nf=[]; for(let j=0;j<D;j++){ const mid=(mins[j]+maxs[j])/2; const span = (maxs[j]-mins[j])||1; p.nf[j]=(p.features[j]-mid)/(span/2); }}
}

function sigmoid(z){ return 1/(1+Math.exp(-z)); }

function runGD(points, lr=0.1, epochs=100){
  autoNormalize(points);
  const D = points[0].features.length;
  const X = points.map(p=>[1,...p.nf]);
  const y = points.map(p=>p.label);
  let w = Array(D+1).fill(0).map(_=>Math.random()-0.5);
  const N = X.length;
  for(let e=0;e<epochs;e++){
    const grads = Array(D+1).fill(0);
    for(let i=0;i<N;i++){
      let z=0; for(let j=0;j<D+1;j++) z+=w[j]*X[i][j];
      const pred = sigmoid(z);
      const err = pred - y[i];
      for(let j=0;j<D+1;j++) grads[j]+=err*X[i][j];
    }
    for(let j=0;j<D+1;j++) grads[j]/=N;
    for(let j=0;j<D+1;j++) w[j]-=lr*grads[j];
  }
  return w;
}

// test two-feature sample
const points2 = parseCSV(twoFeatureText);
console.log('Loaded', points2.length, 'rows from sample.csv');
const w2 = runGD(points2, 0.1, 200);
console.log('Trained w (2-feature):', w2.map(v=>v.toFixed(6)).join(', '));

// test single-feature input: "3.3,1"
const singleText = '3.3,1\n2.5,0\n4.0,1';
const points1 = parseCSV(singleText);
console.log('Single-feature parsed rows:', points1.length, points1);
const w1 = runGD(points1, 0.1, 200);
console.log('Trained w (1-feature):', w1.map(v=>v.toFixed(6)).join(', '));
