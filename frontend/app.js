const $ = (q) => document.querySelector(q);
const views = [...document.querySelectorAll('.view')];
const navItems = [...document.querySelectorAll('.nav-item')];
let selectedFile = null;
let selectedSample = null;
let toastTimer;

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}
function toast(message) {
  const el = $('#toast'); el.textContent = message; el.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => el.classList.remove('show'), 2800);
}
function selectView(name) {
  views.forEach(v => v.classList.toggle('active-view', v.id === `view-${name}`));
  navItems.forEach(b => b.classList.toggle('active', b.dataset.view === name));
  $('#crumb-current').textContent = ({studio:'Studio',history:'History','training':'Training & evaluation',architecture:'Architecture'})[name];
  if (name === 'history') loadHistory();
  if (name === 'training') loadTelemetry();
}
navItems.forEach(button => button.addEventListener('click', () => selectView(button.dataset.view)));

async function requestJson(url, options) {
  const response = await fetch(url, options);
  let body;
  try { body = await response.json(); } catch { body = {}; }
  if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`);
  return body;
}


async function checkHealth() {
  const pill = $('#model-status');
  try {
    const state = await requestJson('/api/health');
    if (state.model_available) {
      pill.className = 'status-pill online'; pill.innerHTML = '<span></span> Trained model ready';
      $('#checkpoint-detail').textContent = 'Best validation checkpoint';
    } else {
      pill.className = 'status-pill offline'; pill.innerHTML = '<span></span> Checkpoint missing';
      $('#checkpoint-detail').textContent = 'Train the model first';
    }
  } catch {
    pill.className = 'status-pill offline'; pill.innerHTML = '<span></span> Backend unavailable';
  }
}

async function loadSamples() {
  const container = $('#samples');
  try {
    const data = await requestJson('/api/samples');
    container.innerHTML = data.samples.map(sample => `<button class="sample-tile" data-id="${escapeHtml(sample.id)}" title="CUHK sample ${escapeHtml(sample.label)}"><img loading="lazy" src="${escapeHtml(sample.sketch_url)}" alt="Sample sketch ${escapeHtml(sample.label)}"><span>${escapeHtml(sample.label)}</span></button>`).join('') || '<div class="empty-panel">No sample sketches found.</div>';
    container.querySelectorAll('.sample-tile').forEach(tile => tile.addEventListener('click', () => {
      selectedSample = tile.dataset.id; selectedFile = null;
      $('#image-input').value = '';
      container.querySelectorAll('.sample-tile').forEach(node => node.classList.toggle('selected', node === tile));
      const image = $('#input-preview'); image.src = `/api/samples/${encodeURIComponent(selectedSample)}/image`; image.hidden = false;
      $('#input-stage .empty-state').hidden = true;
      $('#input-meta').textContent = `CUHK test sketch · ${selectedSample}`;
      $('#generate-button').disabled = false;
      $('#result-message').textContent = ''; $('#output-preview').hidden = true;
      $('#output-stage .empty-state').hidden = false;
      $('#download-button').classList.add('disabled'); $('#download-button').setAttribute('aria-disabled','true');
    }));
  } catch (error) {
    container.innerHTML = '<div class="empty-panel">Sample list could not be loaded.</div>';
    console.error(error);
  }
}

function clearSampleSelection() {
  selectedSample = null;
  document.querySelectorAll('.sample-tile').forEach(tile => tile.classList.remove('selected'));
}
function handleFile(file) {
  if (!file) return;
  const allowed = ['image/png','image/jpeg','image/webp'];
  if (!allowed.includes(file.type)) { toast('Choose a PNG, JPG, or WEBP image.'); return; }
  if (file.size > 10 * 1024 * 1024) { toast('Image is larger than 10 MB.'); return; }
  selectedFile = file; clearSampleSelection();
  const preview = $('#input-preview');
  preview.src = URL.createObjectURL(file); preview.hidden = false;
  $('#input-stage .empty-state').hidden = true;
  $('#input-meta').textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
  $('#generate-button').disabled = false;
  $('#result-message').textContent = ''; $('#output-preview').hidden = true;
  $('#output-stage .empty-state').hidden = false;
  $('#download-button').classList.add('disabled'); $('#download-button').setAttribute('aria-disabled','true');
}
$('#image-input').addEventListener('change', event => handleFile(event.target.files[0]));
const dropzone = $('#dropzone');
['dragenter','dragover'].forEach(name => dropzone.addEventListener(name, event => { event.preventDefault(); dropzone.classList.add('dragover'); }));
['dragleave','drop'].forEach(name => dropzone.addEventListener(name, event => { event.preventDefault(); dropzone.classList.remove('dragover'); }));
dropzone.addEventListener('drop', event => handleFile(event.dataTransfer.files[0]));

async function generate() {
  if (!selectedFile && !selectedSample) return;
  const button = $('#generate-button'); button.disabled = true;
  $('#loading-overlay').hidden = false;
  $('#result-message').textContent = ''; $('#result-meta').textContent = 'Processing…';
  const body = new FormData();
  if (selectedFile) body.append('image', selectedFile);
  else body.append('sample_id', selectedSample);
  try {
    const result = await requestJson('/api/generate', {method:'POST', body});
    $('#output-preview').src = `${result.generated_url}&t=${Date.now()}`;
    $('#output-preview').hidden = false; $('#output-stage .empty-state').hidden = true;
    $('#download-button').href = result.generated_download_url; $('#download-button').classList.remove('disabled');
    $('#download-button').setAttribute('aria-disabled','false');
    $('#inference-time').textContent = `Model inference · ${Number(result.inference_ms).toFixed(0)} ms`;
    $('#result-meta').textContent = 'Generated successfully';
    $('#result-message').textContent = 'Portrait saved to your generation history.';
    $('#result-message').classList.add('success');
  } catch (error) {
    $('#result-meta').textContent = 'Generation failed';
    $('#result-message').classList.remove('success'); $('#result-message').textContent = error.message;
    toast(error.message);
  } finally {
    $('#loading-overlay').hidden = true; button.disabled = !(selectedFile || selectedSample);
  }
}
$('#generate-button').addEventListener('click', generate);
$('#download-button').addEventListener('click', event => { if ($('#download-button').classList.contains('disabled')) event.preventDefault(); });

async function loadHistory() {
  const grid = $('#history-grid'); grid.innerHTML = '<div class="empty-panel">Loading saved generations…</div>';
  try {
    const data = await requestJson('/api/history');
    if (!data.history.length) { grid.innerHTML = '<div class="empty-panel">No generations saved yet. Create a portrait in Studio to see it here.</div>'; return; }
    grid.innerHTML = data.history.map(row => `<article class="history-card"><div class="history-images"><img loading="lazy" src="${escapeHtml(row.input_url)}" alt="Original sketch"><img loading="lazy" src="${escapeHtml(row.generated_url)}" alt="Generated portrait"></div><div class="history-copy"><b>${escapeHtml(row.source_name || 'Sketch')}</b><small>${new Date(row.created_at).toLocaleString()} · ${Number(row.inference_ms).toFixed(0)} ms</small><div class="history-links"><a href="${escapeHtml(row.generated_download_url)}">↓ Download portrait</a><a href="${escapeHtml(row.sketch_download_url)}">↓ Download sketch</a></div></div></article>`).join('');
  } catch (error) { grid.innerHTML = `<div class="empty-panel">${escapeHtml(error.message)}</div>`; }
}
$('#refresh-history').addEventListener('click', loadHistory);

function drawChart(rows) {
  const canvas = $('#loss-chart'), ctx = canvas.getContext('2d');
  const ratio = window.devicePixelRatio || 1, width = canvas.clientWidth, height = 210;
  canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio); ctx.scale(ratio, ratio);
  ctx.clearRect(0,0,width,height);
  if (!rows.length) return;
  const vals = rows.flatMap(r => [Number(r.generator_loss), Number(r.discriminator_loss)]).filter(Number.isFinite);
  const max = Math.max(...vals, 1), left=34, right=10, top=14, bottom=27, plotW=width-left-right, plotH=height-top-bottom;
  ctx.font='9px DM Sans, sans-serif'; ctx.textBaseline='middle';
  for(let i=0;i<=4;i++){
    const y=top+plotH*i/4, value=max*(1-i/4);
    ctx.strokeStyle='#edf0f4';ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(width-right,y);ctx.stroke();
    ctx.fillStyle='#9aa3b2';ctx.textAlign='right';ctx.fillText(value.toFixed(max<5?1:0),left-7,y);
  }
  const line=(key,color)=>{ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();rows.forEach((r,i)=>{const x=left+(rows.length===1?plotW/2:plotW*i/(rows.length-1));const y=top+plotH*(1-Number(r[key])/max);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();rows.forEach((r,i)=>{const x=left+(rows.length===1?plotW/2:plotW*i/(rows.length-1));const y=top+plotH*(1-Number(r[key])/max);ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,2.5,0,Math.PI*2);ctx.fill();});};
  line('generator_loss','#596fe0');line('discriminator_loss','#e9a75a');
  ctx.fillStyle='#939cad';ctx.textAlign='center';rows.forEach((r,i)=>{if(rows.length<9||i%Math.ceil(rows.length/8)===0){const x=left+(rows.length===1?plotW/2:plotW*i/(rows.length-1));ctx.fillText(String(r.epoch),x,height-10);}});
}

async function loadTelemetry() {
  try {
    const [training, evaluation, previews] = await Promise.all([
      requestJson('/api/training/history'), requestJson('/api/evaluation'), requestJson('/api/training/previews')
    ]);
    const rows = training.history || [];
    $('#training-empty').hidden = rows.length > 0;
    drawChart(rows);
    if (rows.length) {
      const last = rows[rows.length-1];
      $('#run-details').innerHTML = `<div><span>Framework</span><b>TensorFlow ${escapeHtml((await requestJson('/api/models')).models[0].framework.replace('TensorFlow ',''))}</b></div><div><span>Dataset</span><b>CUHK paired subset</b></div><div><span>Train / validation</span><b>62 / 13 identities</b></div><div><span>Latest epoch</span><b>${escapeHtml(last.epoch)}</b></div><div><span>Validation L1</span><b>${Number(last.validation_l1).toFixed(4)}</b></div><div><span>Checkpoint</span><b>${evaluation.available ? 'Best validation' : 'Training run'}</b></div>`;
    }
    if (evaluation.available) renderEvaluation(evaluation.results);
    const previewEl = $('#training-previews');
    previewEl.innerHTML = previews.previews.length ? previews.previews.slice().reverse().map(p=>`<div class="training-preview"><img loading="lazy" src="${escapeHtml(p.url)}" alt="Training preview epoch ${escapeHtml(p.epoch)}"><span>Validation triplet · epoch ${escapeHtml(p.epoch)}</span></div>`).join('') : '<div class="empty-panel">No epoch previews yet.</div>';
  } catch (error) { console.error(error); }
}

function renderEvaluation(results) {
  const metrics = [
    ['MEAN PSNR', `${Number(results.mean_psnr_db).toFixed(2)} dB`, `${results.count} official test pairs`],
    ['MEAN SSIM', Number(results.mean_ssim).toFixed(3), 'Structural similarity'],
    ['MEAN MAE', Number(results.mean_mae_normalized).toFixed(4), 'Normalized to [−1, 1]'],
    ['MODEL INFERENCE', `${Number(results.mean_model_inference_ms_batch_1).toFixed(1)} ms`, 'Batch size 1 · model only']
  ];
  $('#evaluation-kpis').innerHTML = metrics.map(([label,value,note])=>`<div class="kpi-card"><small>${escapeHtml(label)}</small><b>${escapeHtml(value)}</b><span>${escapeHtml(note)}</span></div>`).join('');
  const examples = results.per_identity.slice(0,5);
  $('#evaluation-examples').innerHTML = examples.map(row=>{
    const dir = `/artifacts/evaluation/examples/${encodeURIComponent(`00${examples.indexOf(row)+1}`.slice(-3))}-${encodeURIComponent(row.identity)}`;
    return `<div class="eval-example"><img loading="lazy" src="${dir}/comparison.jpg" alt="Sketch, ground truth, and prediction for ${escapeHtml(row.identity)}"><span>${escapeHtml(row.identity)} · ${Number(row.psnr_db).toFixed(1)} dB PSNR · ${Number(row.ssim).toFixed(3)} SSIM</span></div>`;
  }).join('');
}

$('#theme-toggle').addEventListener('click', () => {
  document.body.classList.toggle('theme-dark');
  localStorage.setItem('s2v-theme', document.body.classList.contains('theme-dark') ? 'dark' : 'light');
});
if (localStorage.getItem('s2v-theme') === 'dark') document.body.classList.add('theme-dark');
checkHealth(); loadSamples();
window.addEventListener('resize', () => { if ($('#view-training').classList.contains('active-view')) loadTelemetry(); });
