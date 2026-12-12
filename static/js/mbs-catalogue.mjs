const words = text => [...new Set(text.toLowerCase().match(/[a-z]{4,}/g) || [])];
const stop = new Set(words('patient medical procedure attendance service clinic assessed review reports history documented assessment plan performed provided consult consultation minutes management treatment follow current today clinical examination diagnosis findings results normal refers recorded private billing without advised abnormal reviewed performed confirmed including during general symptoms discussed'));
const uncertain = /\b(?:no|denies|declined|deferred|consider|considered|possible|history of|previous|previously|awaiting|arrange|ordered|refer|referred|planned|scheduled|will|recommend|recommended|did not)\b/i;
const futureHeading = /^(?:plan|history|background|past medical history|recommendations)\s*:/i;
export function buildIndex(rows) {
  const counts = new Map();
  const index = rows.map(row => {
    const terms = new Set(words(row.Description || ''));
    for (const word of terms) counts.set(word,(counts.get(word) || 0)+1);
    return {row,terms};
  });
  return {index,counts,byCode:new Map(rows.map(row=>[row.ItemNum,row]))};
}
export function suggest(catalogue,note) {
  const {index,counts,byCode} = catalogue;
  const clauses = note.split(/[.;\n]+/).map(s=>s.trim()).filter(Boolean);
  const performed = clauses.filter(s=>!uncertain.test(s) && !futureHeading.test(s));
  const terms = words(performed.join(' ')).filter(w=>!stop.has(w) && counts.has(w) && counts.get(w)<index.length/12);
  const candidates = [];
  for (const {row,terms:descriptor} of index) {
    const matched = terms.filter(w=>descriptor.has(w));
    if (!matched.length) continue;
    // Weak single-word disease matches generate many irrelevant specialist items.
    if(matched.length===1 && counts.get(matched[0])>12)continue;
    const score = matched.reduce((sum,w)=>sum+Math.log(index.length/counts.get(w)),0);
    candidates.push({row,score,reason:'Descriptor match: '+matched.slice(0,6).join(', ')+'. Verify the procedure, provider and setting.'});
  }
  // Apply structured candidates ahead of broad matches only when the note describes the service.
  const add = (code,reason,score=100) => {
    if (byCode.has(code)) candidates.push({row:byCode.get(code),score,reason});
  };
  const visit = performed.find(s=>/\b(?:face.to.face|in.person|in.rooms)\b/i.test(s) && /\b(?:consult(?:ation)?|attendance)\b/i.test(s) && !/procedure|biopsy|telehealth|phone|video/i.test(s));
  const minutes = visit?.match(/\b(\d+(?:\.\d+)?)\s*[- ]?min(?:ute)?s?\b/i);
  if (minutes && Number(minutes[1])>0 && Number(minutes[1])<=1440) {
    const n=Number(minutes[1]);
    const code=n<=5?'179':n<=25?'185':n<=45?'189':n<=60?'203':'301';
    add(code,'PFP in-room attendance candidate: '+n+' documented minutes. Confirm distinct attendance time, weekday clinic setting and provider eligibility.',120);
    if (/\bbulk[- ]bill(?:ed|ing)?\b/i.test(visit) && !/private|gap|mixed/i.test(visit))
      add(n<=5?'75857':'75875','MM6 incentive candidate for the documented bulk-billed attendance. Confirm the site and assignment.',115);
  }
  if (performed.some(s=>/\b(punch|shave|skin) biopsy\b/i.test(s) && /performed|obtained|taken|sent/i.test(s)))
    add('30071','Skin biopsy documented. Confirm an independent diagnostic biopsy and specimen sent for pathology.');
  if (performed.some(s=>/spirometry/i.test(s) && /pre.*post|bronchodilator/i.test(s)))
    add('11505','Spirometry documented. Check diagnostic intent, trace, recordings and 12-month limit.');
  if (performed.some(s=>/chronic condition.*plan|GPCCMP/i.test(s) && /reviewed|prepared/i.test(s))) {
    for(const s of performed.filter(s=>/chronic condition.*plan|GPCCMP/i.test(s))) {
      if (/reviewed/i.test(s)) add('393','Check eligibility, interval, plan updates and discussion with patient.');
      else if (/prepared/i.test(s)) add('392','Check usual practice, eligibility and completion of required plan elements.');
    }
  }
  const seen=new Set();
  return candidates.sort((a,b)=>b.score-a.score).filter(c=>{
    if(seen.has(c.row.ItemNum)) return false;
    seen.add(c.row.ItemNum); return true;
  }).slice(0,5);
}

function initialise() {
  const el=id=>document.getElementById(id);
  const edition=el('mbsEdition'), query=el('mbsQuery'), summary=el('mbsSummary');
  const toggle=el('mbsEnabled'), preference='vividmedi.mbs.autoEnabled';
  try {toggle.checked=localStorage.getItem(preference)!=='off';} catch {}
  el('mbsAutomatic').hidden=!toggle.checked;
  let activation=0;
  const today=new Intl.DateTimeFormat('en-CA',{timeZone:'Australia/Perth',year:'numeric',month:'2-digit',day:'2-digit'}).format(new Date());
  edition.value=today>='2027-01-01'?'2027-01-01':'2026-11-01';
  let catalogue, pending, generation=0, last='', shown=15, timer;
  function item(row,parent,reason) {
    const details=document.createElement('details'), heading=document.createElement('summary');
    heading.textContent=row.ItemNum+' · '+(row.Description || '').trim().slice(0,95);
    details.append(heading);
    for(const value of [reason,row.Description,row.ScheduleFee && 'Schedule fee $'+row.ScheduleFee,row.DerivedFee,
      ...['75','85','100'].filter(k=>row['Benefit'+k]).map(k=>k+'% benefit $'+row['Benefit'+k])].filter(Boolean)){
      const p=document.createElement('p'); p.textContent=value; details.append(p);
    }
    const link=document.createElement('a'); link.href='https://www9.health.gov.au/mbs/fullDisplay.cfm?type=item&q='+encodeURIComponent(row.ItemNum);
    link.target='_blank'; link.rel='noopener noreferrer'; link.textContent='Read official item and associated notes'; details.append(link);parent.append(details);
  }
  function search(){
    const target=el('mbsHits');target.replaceChildren();el('mbsMore').hidden=true;
    if(!catalogue)return;
    const q=query.value.trim().toLowerCase(); if(!q){target.textContent=catalogue.index.length+' items available';return;}
    const hits=catalogue.index.filter(({row})=>/^\d+$/.test(q)?row.ItemNum===q:q.split(/\s+/).every(w=>(row.Description+' '+row.Group).toLowerCase().includes(w)));
    target.append(hits.length+' results');for(const {row} of hits.slice(0,shown))item(row,target);
    el('mbsMore').hidden=hits.length<=shown;
  }
  async function load(){
    if(catalogue)return true;
    if(!pending){
      const version=edition.value, token=generation;
      pending=(async()=>{
        const res=await fetch('/static/mbs/'+version+'.json.gz');
        if(!res.ok)throw Error('schedule download failed');
        const bytes=await res.arrayBuffer();
        const json=new Uint8Array(bytes)[0]===31?await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json():JSON.parse(new TextDecoder().decode(bytes));
        if(token!==generation)return false;
        catalogue=buildIndex(json);search();return true;
      })().catch(()=>{if(token===generation){pending=null;summary.textContent='Schedule unavailable. Reopen the directory to retry.';}return false;});
    }
    return pending;
  }
  async function update(){
    if(!toggle.checked)return;
    const session=activation;
    const raw=el('clinicalInput').value.trim(), output=el('outputBox').textContent.trim();
    const note=raw || (/^(Output |Saved note )/.test(output)?'':output);
    const key=edition.value+'|'+note;last=key;
    const target=el('mbsCandidates');target.replaceChildren();
    if(!note){summary.textContent='Suggestions appear as you document the service.';return;}
    if(!await load() || last!==key || session!==activation)return;
    const hits=suggest(catalogue,note);
    const attendance=hits.some(c=>c.score===120);
    const missing=attendance?'':' For a time-based item, document the actual in-room attendance minutes separately from procedure time.';
    summary.textContent=(hits.length?'Candidates to verify':'No specific service identified')+' · schedule '+edition.value+'.'+missing;
    for(const hit of hits)item(hit.row,target,hit.reason);
  }
  window.vividMbsDraft=async note=>{
    if(!toggle.checked)return null;
    const session=activation;
    const version=edition.value;
    if(!await load() || edition.value!==version || session!==activation)return null;
    return {edition:version,codes:suggest(catalogue,note).map(c=>c.row.ItemNum)};
  };
  function schedule(){clearTimeout(timer);if(toggle.checked)timer=setTimeout(update,300);}
  toggle.addEventListener('change',()=>{
    activation++;
    clearTimeout(timer);
    try {localStorage.setItem(preference,toggle.checked?'on':'off');} catch {}
    el('mbsAutomatic').hidden=!toggle.checked;
    el('mbsCandidates').replaceChildren();
    if(toggle.checked)update();
  });
  el('clinicalInput').addEventListener('input',schedule);
  new MutationObserver(schedule).observe(el('outputBox'),{childList:true,subtree:true,characterData:true});
  // Dictation and saved-note restoration can assign textarea.value without an input event.
  let previous=el('clinicalInput').value;
  setInterval(()=>{if(!toggle.checked)return;const value=el('clinicalInput').value;if(value!==previous){previous=value;schedule();}},700);
  edition.addEventListener('change',()=>{generation++;pending=null;catalogue=null;shown=15;search();load();update();});
  el('mbsDirectory').addEventListener('toggle',()=>{if(el('mbsDirectory').open)load();});
  query.addEventListener('input',()=>{shown=15;search();});
  el('mbsMore').addEventListener('click',()=>{shown+=15;search();});
  update();
}
if(typeof document!=='undefined')initialise();
