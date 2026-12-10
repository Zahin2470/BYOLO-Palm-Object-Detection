"use strict";
const $ = id => document.getElementById(id);
const names = ["Dead","Grass","Healthy","Small","Yellow"];
const colors = ["#ca877b","#a78ccb","#579d76","#639ed6","#dab649"];
const metrics = {precision:"Precision", recall:"Recall", map50:"mAP@0.50", map50_95:"mAP@0.50:0.95"};
let queue = [], active = null, mode = "source", running = false, stop = false, evalReport = null;
const token = () => document.querySelector('[name=csrfmiddlewaretoken]').value;
function message(id, text, error=false) {
  $(id).textContent = text; $(id).classList.toggle("error",error);
}
function saveJson(data, filename) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
  a.download = filename; a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
async function post(url, data) {
  const response = await fetch(url,{method:"POST",body:data,headers:{"X-CSRFToken":token()},credentials:"same-origin"});
  if (!response.headers.get("content-type")?.includes("application/json")) throw Error("Request failed ("+response.status+"). Refresh the page and try again.");
  const body = await response.json();
  if (!response.ok) throw Error(body.error || "Request failed.");
  return body;
}
function stat(label, value, color) {
  const node=document.createElement("div"); node.className="stat";
  const b=document.createElement("b"); b.textContent=value;
  const span=document.createElement("span");
  if(color){const dot=document.createElement("i");dot.style.backgroundColor=color;span.append(dot);}
  span.append(label);node.append(b,span);return node;
}
function tableRow(values,heading=false) {
  const row=document.createElement("tr");
  for(const v of values){const c=document.createElement(heading?"th":"td");c.textContent=v;row.append(c);}
  return row;
}
function renderQueue() {
  $("queueSize").textContent=queue.length;
  $("queue").replaceChildren(...queue.map(item=>{
    const li=document.createElement("li"),btn=document.createElement("button");
    btn.type="button";btn.className="queueRow"+(item===active?" active":"");
    btn.setAttribute("aria-pressed",String(item===active));
    const thumb=document.createElement("img");thumb.src=item.src;thumb.alt="";thumb.loading="lazy";
    const name=document.createElement("span");name.textContent=item.file.name;
    const state=document.createElement("small");state.textContent=item.status;
    btn.append(thumb,name,state);btn.onclick=()=>{active=item;mode=item.report?"overlay":"source";render();};
    li.append(btn);return li;
  }));
  const done=queue.filter(i=>i.report).length;
  $("queueInfo").textContent=queue.length?done+" / "+queue.length+" completed":"20 MiB per image";
  $("clear").hidden=!queue.length;$("clear").disabled=running;$("stop").hidden=!running;
  $("run").disabled=running||!queue.some(i=>!i.report);
  $("run").firstChild.textContent=running?"Processing… ":queue.length>1?"Run batch ":"Run detection ";
  $("photo").disabled=$("confidence").disabled=running;
  $("saveJson").disabled=!done||running;
}
function render() {
  renderQueue();
  const r=active?.report, hasOverlay=!!r&&mode==="overlay";
  $("srcMode").classList.toggle("active",!hasOverlay);$("resMode").classList.toggle("active",hasOverlay);
  $("resMode").disabled=!r;$("idle").hidden=!!active;$("viewImage").hidden=!active;
  if(active){$("viewImage").src=hasOverlay?r.annotated_image:active.src;}else{$("viewImage").removeAttribute("src");}
  $("viewer").classList.toggle("processing",active?.status==="Running");
  $("viewImage").alt=hasOverlay?"Detection overlay for "+active.file.name:"Source UAV image";
  $("imageName").textContent=active?.file.name||"No image selected";
  $("imageInfo").textContent=active?.error || (r?r.image_size.width+" × "+r.image_size.height+" px · cutoff "+r.confidence_threshold.toFixed(2):active?.status||"—");
  $("saveImage").hidden=!r;
  if(r){$("saveImage").href=r.annotated_image;$("saveImage").download=active.file.name.replace(/\.[^.]+$/,"")+"-detections.jpg";}else{$("saveImage").removeAttribute("href");}
  $("summaryScope").textContent=active?"Selected image · "+active.file.name:"Selected image";
  $("counts").replaceChildren(stat("Palm crowns",r?.palm_count??"—"),stat("All detections",r?.total_detections??"—"),
    ...names.map((n,i)=>stat(n,r?.class_counts[n]??"—",colors[i])));
  $("details").hidden=!r?.detections.length;
  $("boxes").replaceChildren(...(r?.detections||[]).map(d=>tableRow([d.class_name,d.confidence.toFixed(3),d.xyxy.map(v=>v.toFixed(1)).join(", ")])));
}
function addFiles(files) {
  if(running) return;
  const skipped=[];
  for(const f of files){
    if(!/\.(jpe?g|png|webp)$/i.test(f.name)||f.size<=0||f.size>20*1024**2){skipped.push(f.name);continue;}
    if(queue.some(i=>i.file.name===f.name && i.file.size===f.size && i.file.lastModified===f.lastModified)) continue;
    if(queue.length>=100 || queue.reduce((n,i)=>n+i.file.size,0)+f.size>300*1024**2){skipped.push(f.name);continue;}
    queue.push({file:f,src:URL.createObjectURL(f),report:null,error:"",status:"Queued"});
  }
  if(!active) active=queue[0];
  message("feedback",skipped.length?"Skipped "+skipped.length+" file(s). Use JPEG, PNG or WebP up to 20 MiB. Batch limit: 100 files / 300 MiB.":"",!!skipped.length);
  render();
}
$("photo").onchange=e=>{addFiles(e.target.files);e.target.value="";};
for(const evt of ["dragover","dragleave","drop"]){$("drop").addEventListener(evt,e=>{
  e.preventDefault();$("drop").classList.toggle("over",evt==="dragover"&&!running);
  if(evt==="drop")addFiles(e.dataTransfer.files);
});}
$("clear").onclick=()=>{for(const i of queue)URL.revokeObjectURL(i.src);queue=[];active=null;mode="source";message("feedback","");render();};
$("confidence").oninput=()=>{const v=Number($("confidence").value);$("cutoff").value=v.toFixed(2);
  for(const i of queue){i.report=null;i.error="";i.status="Queued";}mode="source";
  message("feedback",queue.length?"Run the queue to apply the new cutoff.":"");render();
};
$("srcMode").onclick=()=>{mode="source";render();};$("resMode").onclick=()=>{mode="overlay";render();};
$("stop").onclick=()=>{stop=true;message("feedback","Stopping after the current image.");};
$("analysis").onsubmit=async e=>{
  e.preventDefault();if(running)return;
  running=true;stop=false;const pending=queue.filter(i=>!i.report);
  let failures=0;
  try {
    for(const item of pending){
      if(stop)break;
      item.status="Running";item.error="";render();
      message("feedback","Processing "+item.file.name+"…");
      const data=new FormData();data.set("image",item.file);data.set("confidence",$("confidence").value);
      try{item.report=await post($("analysis").action,data);item.status="Done";if(active===item)mode="overlay";}
      catch(err){item.error=err.message;item.status="Failed";failures++;}
    }
  }finally{running=false;render();
    const done=queue.filter(i=>i.report).length;
    message("feedback",(stop?"Stopped. ":"")+done+" of "+queue.length+" images complete."+(failures?" "+failures+" failed. Select a failed image for details.":""),!!failures);
  }
};
$("saveJson").onclick=()=>{
  const images=queue.map(i=>{
    if(!i.report)return {filename:i.file.name,status:i.status,error:i.error||undefined};
    const {annotated_image,...record}=i.report;return {status:i.status,...record};
  });
  saveJson({images,completed:images.filter(i=>i.status==="Done").length,palm_crowns:images.reduce((n,i)=>n+(i.palm_count||0),0),
    all_detections:images.reduce((n,i)=>n+(i.total_detections||0),0)},"byolo-palm-batch.json");
};
function drawEvaluation() {
  const r=evalReport;
  $("scores").replaceChildren(...Object.entries(metrics).map(([key,name])=>stat(name,r?r.metrics[key].toFixed(4):"—")));
  $("evalMeta").textContent=r?r.target+" · "+r.images+" of "+r.manifest_images+" manifest images · "+r.ground_truth_boxes+" annotated boxes":
    "Run an evaluation to measure this checkpoint and image set.";
  $("evalJson").hidden=$("perClass").hidden=!r;
  if(r){
    const table=document.createElement("table");
    table.append(tableRow(["Class","Precision","Recall","AP50","AP50:95"],true),
      ...Object.entries(r.per_class).map(([n,v])=>tableRow([n,...Object.keys(metrics).map(k=>v?v[k].toFixed(4):"—")])));
    $("perClass").replaceChildren(table);
  }
}
$("evaluate").onchange=()=>{evalReport=null;drawEvaluation();message("evalFeedback","");};
$("evaluate").onsubmit=async e=>{
  e.preventDefault();const form=e.currentTarget;if($("evalRun").disabled)return;
  const data=new FormData(form);if(!data.get("annotations")?.size)data.delete("annotations");
  const controls=[...form.querySelectorAll("input,select,button")];controls.forEach(c=>c.disabled=true);
  evalReport=null;drawEvaluation();
  message("evalFeedback","Evaluating the test images. Keep this tab open; see the VS Code terminal for batch progress.");
  try{evalReport=await post(form.action,data);message("evalFeedback","Evaluation complete.");}
  catch(err){message("evalFeedback",err.message,true);}
  finally{controls.forEach(c=>c.disabled=false);drawEvaluation();}
};
$("evalJson").onclick=()=>saveJson(evalReport,"byolo-palm-evaluation.json");
function navigate(){const test=location.hash==="#validate";$("validation").hidden=!test;$("detection").hidden=test;
  for(const [id,b] of [["detectNav",!test],["validateNav",test]]){if(b)$(id).setAttribute("aria-current","page");else $(id).removeAttribute("aria-current");}
}
window.addEventListener("hashchange",navigate);navigate();render();drawEvaluation();
