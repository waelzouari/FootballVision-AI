const canvas = document.querySelector('#canvas');
const ctx = canvas.getContext('2d');
const elements = Object.fromEntries([...document.querySelectorAll('[id]')].map(el => [el.id, el]));
let manifest, suggestions = {frames:[]}, current = 0, image = new Image(), selected = null, dragStart = null, dirty = false;
const colors = { player: '#24e081', referee: '#ffffff', ball: '#ffd54a' };

async function start() {
  manifest = await fetch('/api/manifest', { cache: 'no-store' }).then(r => r.json());
  try { const response=await fetch('/api/suggestions',{cache:'no-store'}); if(response.ok)suggestions=await response.json(); } catch (_) {}
  bind(); await showFrame(0); updateProgress();
}
function bind() {
  elements.previousButton.onclick = () => showFrame(current - 1);
  elements.nextButton.onclick = () => showFrame(current + 1);
  elements.saveButton.onclick = save;
  elements.acceptSuggestionsButton.onclick = acceptSuggestions;
  elements.showSuggestionsInput.onchange = render;
  elements.deleteButton.onclick = removeSelected;
  elements.classSelect.onchange = updateSelected;
  elements.teamSelect.onchange = updateSelected;
  elements.trackInput.oninput = updateSelected;
  elements.ignoreInput.onchange = updateSelected;
  canvas.addEventListener('pointerdown', pointerDown);
  canvas.addEventListener('pointermove', pointerMove);
  canvas.addEventListener('pointerup', pointerUp);
  window.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') { event.preventDefault(); save(); }
    else if (event.key === 'Delete') removeSelected();
    else if (!['INPUT','SELECT'].includes(document.activeElement.tagName) && event.key.toLowerCase() === 'n') showFrame(current + 1);
    else if (!['INPUT','SELECT'].includes(document.activeElement.tagName) && event.key.toLowerCase() === 'p') showFrame(current - 1);
  });
  window.addEventListener('beforeunload', e => { if (dirty) { e.preventDefault(); e.returnValue = ''; } });
}
async function showFrame(index) {
  if (index < 0 || index >= manifest.frames.length) return;
  current = index; selected = null; dragStart = null;
  const frame = manifest.frames[current];
  await new Promise((resolve, reject) => { image.onload = resolve; image.onerror = reject; image.src = `/frames/${encodeURIComponent(frame.file)}`; });
  canvas.width = frame.width; canvas.height = frame.height;
  elements.frameTitle.textContent = `Image ${current + 1} / ${manifest.frames.length} · frame ${frame.frame_index}`;
  elements.frameTime.textContent = `${frame.timestamp_s.toFixed(2)} s · ${frame.width}×${frame.height}`;
  elements.previousButton.disabled = current === 0; elements.nextButton.disabled = current === manifest.frames.length - 1;
  render(); renderList(); syncEditor(); updateProgress();
}
function point(event) { const r=canvas.getBoundingClientRect(); return [Math.max(0,Math.min(canvas.width,(event.clientX-r.left)*canvas.width/r.width)),Math.max(0,Math.min(canvas.height,(event.clientY-r.top)*canvas.height/r.height))]; }
function pointerDown(event) {
  const [x,y]=point(event); const anns=frame().annotations;
  selected = [...anns].reverse().findIndex(a => x>=a.bbox_xyxy[0]&&x<=a.bbox_xyxy[2]&&y>=a.bbox_xyxy[1]&&y<=a.bbox_xyxy[3]);
  if (selected >= 0) selected = anns.length - 1 - selected; else { selected=null; dragStart=[x,y]; canvas.setPointerCapture(event.pointerId); }
  render(); renderList(); syncEditor();
}
function pointerMove(event) { if (!dragStart) return; render(point(event)); }
function pointerUp(event) {
  if (!dragStart) return; const end=point(event); const [x1,y1]=dragStart; dragStart=null;
  const box=[Math.min(x1,end[0]),Math.min(y1,end[1]),Math.max(x1,end[0]),Math.max(y1,end[1])].map(v=>Math.round(v*10)/10);
  if (box[2]-box[0]>=3 && box[3]-box[1]>=3) { frame().annotations.push({object_class:'player',bbox_xyxy:box,ignore:false,track_id:null,team:'unknown'}); selected=frame().annotations.length-1; markDirty(); }
  render(); renderList(); syncEditor();
}
function updateSelected() {
  if (selected === null) return; const a=frame().annotations[selected]; a.object_class=elements.classSelect.value; a.team=a.object_class==='player'?elements.teamSelect.value:'unknown'; a.ignore=elements.ignoreInput.checked; a.track_id=elements.trackInput.value===''?null:Number(elements.trackInput.value); markDirty(); render(); renderList(); syncEditor();
}
function removeSelected() { if (selected===null) return; frame().annotations.splice(selected,1); selected=null; markDirty(); render(); renderList(); syncEditor(); }
function syncEditor() {
  elements.editor.disabled = selected===null; if(selected===null)return; const a=frame().annotations[selected]; elements.classSelect.value=a.object_class; elements.teamSelect.value=a.team; elements.teamSelect.disabled=a.object_class!=='player'; elements.trackInput.value=a.track_id??''; elements.ignoreInput.checked=a.ignore;
}
function render(preview=null) {
  ctx.drawImage(image,0,0,canvas.width,canvas.height);
  if(elements.showSuggestionsInput.checked) visibleSuggestions().forEach(s=>drawSuggestion(s));
  frame().annotations.forEach((a,i)=>drawBox(a.bbox_xyxy,colors[a.object_class],i===selected,a.ignore));
  if(preview&&dragStart) drawBox([dragStart[0],dragStart[1],preview[0],preview[1]],'#57e596',true,false);
}
function drawBox(box,color,active,ignored) { const [x1,y1,x2,y2]=box; ctx.save(); ctx.strokeStyle=color; ctx.lineWidth=active?4:2; ctx.setLineDash(ignored?[8,5]:[]); ctx.strokeRect(x1,y1,x2-x1,y2-y1); ctx.fillStyle=color; ctx.font='bold 16px system-ui'; ctx.fillText(ignored?'IGNORE':'',x1+4,Math.max(18,y1-5)); ctx.restore(); }
function drawSuggestion(s){const [x1,y1,x2,y2]=s.bbox_xyxy;ctx.save();ctx.strokeStyle='#59e1df';ctx.lineWidth=2;ctx.setLineDash([9,6]);ctx.strokeRect(x1,y1,x2-x1,y2-y1);ctx.fillStyle='#59e1df';ctx.font='bold 14px system-ui';ctx.fillText(`${s.source_class} ${Math.round(s.confidence*100)}%`,x1+3,Math.max(16,y1-4));ctx.restore()}
function renderList() { const anns=frame().annotations; elements.annotationList.innerHTML=''; anns.forEach((a,i)=>{const b=document.createElement('button');b.className=`annotation-item ${i===selected?'active':''}`;b.innerHTML=`<span>${i+1}. ${a.object_class}${a.team!=='unknown'?` · ${a.team}`:''}</span><small>${a.ignore?'ignore':a.track_id!==null?`ID ${a.track_id}`:''}</small>`;b.onclick=()=>{selected=i;render();renderList();syncEditor()};elements.annotationList.appendChild(b)}); if(!anns.length) elements.annotationList.innerHTML='<small>Aucune annotation sur cette image.</small>'; }
function frame(){return manifest.frames[current]}
function markDirty(){dirty=true;elements.saveStatus.textContent='Modifications non sauvegardées';updateProgress()}
function updateProgress(){const done=manifest.frames.filter(f=>f.annotations.length>0).length;const boxes=manifest.frames.reduce((n,f)=>n+f.annotations.length,0);elements.progressText.textContent=`${done} / ${manifest.frames.length}`;elements.saveStatus.title=`${boxes} boîtes au total`;if(elements.suggestionStatus)elements.suggestionStatus.textContent=`${visibleSuggestions().length} suggestions non reprises sur cette image`}
function suggestionFrame(){return suggestions.frames?.find(f=>f.frame_index===frame().frame_index)?.suggestions??[]}
function iou(a,b){const x1=Math.max(a[0],b[0]),y1=Math.max(a[1],b[1]),x2=Math.min(a[2],b[2]),y2=Math.min(a[3],b[3]);const inter=Math.max(0,x2-x1)*Math.max(0,y2-y1);const ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter;return ua?inter/ua:0}
function visibleSuggestions(){return suggestionFrame().filter(s=>!frame().annotations.some(a=>a.object_class===s.object_class&&iou(a.bbox_xyxy,s.bbox_xyxy)>=.45))}
function acceptSuggestions(){const pending=visibleSuggestions();pending.forEach(s=>frame().annotations.push({object_class:s.object_class,bbox_xyxy:s.bbox_xyxy,ignore:false,track_id:null,team:'unknown'}));if(pending.length){selected=null;markDirty();render();renderList();syncEditor()}updateProgress()}
async function save(){elements.saveButton.disabled=true;elements.saveStatus.textContent='Sauvegarde…';try{const r=await fetch('/api/manifest',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(manifest)});const result=await r.json();if(!r.ok)throw new Error(result.error);dirty=false;elements.saveStatus.textContent='Sauvegardé · copie de sécurité créée';}catch(e){elements.saveStatus.textContent=`Erreur : ${e.message}`;}finally{elements.saveButton.disabled=false}}
start().catch(error => { document.body.innerHTML=`<pre>Impossible de charger l’interface : ${error.message}</pre>`; });
