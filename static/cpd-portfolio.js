(() => {
  const body = document.body;
  if (!body.classList.contains('cpd-shell')) return;
  const accessTheme = (() => { try { return localStorage.getItem('vm_login_theme'); } catch (_) { return null; } })();
  const theme = accessTheme === 'day' || accessTheme === 'night' ? accessTheme : (new Date().getHours() >= 6 && new Date().getHours() < 18 ? 'day' : 'night');
  document.documentElement.setAttribute('data-theme', theme);
  document.getElementById('themeToggle')?.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'day' ? 'night' : 'day';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('vm_login_theme', next); } catch (_) {}
  });

  const notice = document.getElementById('storageNotice');
  const api = async (url, options = {}) => {
    const headers = Object.assign({'X-Cpd-Portfolio':'1'}, options.headers || {});
    if (options.body && !(options.body instanceof FormData)) headers['Content-Type'] = 'application/json';
    const response = await fetch(url, Object.assign({}, options, {headers}));
    const data = await response.json().catch(() => ({}));
    if (!response.ok || data.ok === false) throw new Error(data.error || 'Could not save this change.');
    return data;
  };
  let model = {activities:[],certificates:[],portfolio:{}};
  const esc = (x) => String(x ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const activityForm = document.getElementById('activityForm');
  const status = (id, msg) => { const el=document.getElementById(id); if (el) el.textContent=msg; };
  const checkedRequirements = () => [...document.querySelectorAll('input[name="requirement"]:checked')].map(x=>x.value);
  const setRequirements = (list=[]) => document.querySelectorAll('input[name="requirement"]').forEach(x=>x.checked=list.includes(x.value));

  function renderActivities() {
    const el=document.getElementById('activitiesList');
    document.getElementById('activityCount').textContent=model.activities.length+' activit'+(model.activities.length===1?'y':'ies');
    if (!model.activities.length) { el.innerHTML='<p class="empty">No activities added yet.</p>'; return; }
    el.innerHTML=model.activities.map(a=>{
      const included=(model.portfolio.activity_ids||[]).includes(a.id);
      const files=(a.files||[]).length?'<div class="record-files">Evidence: '+a.files.map(f=>esc(f.name)).join(' · ')+'</div>':'';
      return '<article class="record"><div class="record-top"><input type="checkbox" aria-label="Include '+esc(a.title)+' in visitor portfolio" data-include-activity="'+esc(a.id)+'" '+(included?'checked':'')+'><div><h3>'+esc(a.title)+'</h3><p class="meta">'+[a.date,a.hours+' h',a.activity_type,a.category].filter(Boolean).map(esc).join(' · ')+'</p></div><div class="record-actions"><button type="button" data-edit="'+esc(a.id)+'">Edit</button><button type="button" data-delete="'+esc(a.id)+'">Delete</button></div></div>'+(a.learning?'<p class="meta">Learning: '+esc(a.learning)+'</p>':'')+files+'</article>';
    }).join('');
  }

  function renderCertificates() {
    const el=document.getElementById('certificatesList');
    if (!model.certificates.length) { el.innerHTML='<p class="empty">No certificates are saved in Education yet. Add them there, then return here to select them.</p>'; return; }
    el.innerHTML=model.certificates.map(c=>{
      const included=(model.portfolio.certificate_ids||[]).includes(c.id);
      const docs=(c.files||[]).length?'<div class="record-files">'+c.files.map(f=>esc(f.name)).join(' · ')+'</div>':'';
      return '<article class="record"><div class="record-top"><input type="checkbox" aria-label="Include '+esc(c.name)+' in visitor portfolio" data-include-cert="'+esc(c.id)+'" '+(included?'checked':'')+'><div><h3>'+esc(c.name)+'</h3><p class="meta">'+[c.date,c.provider].filter(Boolean).map(esc).join(' · ')+'</p></div></div>'+docs+'</article>';
    }).join('');
  }

  function fillForm(a) {
    document.getElementById('activityId').value=a?.id||'';
    document.getElementById('activityTitle').value=a?.title||'';
    document.getElementById('activityDate').value=a?.date||'';
    document.getElementById('activityHours').value=a?.hours??'';
    document.getElementById('activityType').value=a?.activity_type||'';
    document.getElementById('activityCategory').value=a?.category||'';
    document.getElementById('activityDescription').value=a?.description||'';
    document.getElementById('activityLearning').value=a?.learning||'';
    setRequirements(a?.requirements||[]);
    document.getElementById('activityFiles').value='';
    document.getElementById('saveActivity').textContent=a?'Update activity':'Save activity';
    document.getElementById('cancelEdit').hidden=!a;
    if (a) activityForm.scrollIntoView({behavior:'smooth',block:'start'});
  }
  async function uploadFiles(activityId, files) {
    for (const file of files) { const form=new FormData(); form.append('file',file); await api('/api/cpd-portfolio/activities/'+activityId+'/files',{method:'POST',body:form}); }
  }
  async function load() {
    try {
      const data=await api('/api/cpd-portfolio/admin');
      model=data;
      if (!data.enabled) { notice.textContent=data.reason||'Private server storage is not enabled.'; notice.hidden=false; }
      else notice.hidden=true;
      document.getElementById('portfolioName').value=data.portfolio?.name||'';
      document.getElementById('portfolioPeriod').value=data.portfolio?.period||'2026';
      renderActivities(); renderCertificates();
    } catch(e) { notice.textContent=e.message; notice.hidden=false; }
  }

  activityForm?.addEventListener('submit',async event=>{
    event.preventDefault();
    const id=document.getElementById('activityId').value;
    const body={title:document.getElementById('activityTitle').value,date:document.getElementById('activityDate').value,hours:document.getElementById('activityHours').value,activity_type:document.getElementById('activityType').value,category:document.getElementById('activityCategory').value,description:document.getElementById('activityDescription').value,learning:document.getElementById('activityLearning').value,requirements:checkedRequirements()};
    const files=[...document.getElementById('activityFiles').files];
    const button=document.getElementById('saveActivity'); button.disabled=true; status('activityStatus','Saving…');
    try {
      const result=await api(id?'/api/cpd-portfolio/activities/'+id:'/api/cpd-portfolio/activities',{method:id?'PATCH':'POST',body:JSON.stringify(body)});
      document.getElementById('activityId').value=result.activity.id; // if an upload fails, retrying updates this activity instead of adding a copy
      await uploadFiles(result.activity.id,files);
      fillForm(null); status('activityStatus','Saved.'); await load();
    } catch(e) { status('activityStatus',e.message); }
    finally { button.disabled=false; }
  });
  document.getElementById('cancelEdit')?.addEventListener('click',()=>fillForm(null));
  document.getElementById('activitiesList')?.addEventListener('click',async event=>{
    const edit=event.target.closest('[data-edit]'); const del=event.target.closest('[data-delete]');
    if (edit) fillForm(model.activities.find(x=>x.id===edit.dataset.edit));
    if (del&&confirm('Delete this activity and its evidence files?')) { try { await api('/api/cpd-portfolio/activities/'+del.dataset.delete,{method:'DELETE'}); await load(); } catch(e){alert(e.message);} }
  });
  document.getElementById('savePortfolio')?.addEventListener('click',async()=>{
    const btn=document.getElementById('savePortfolio'); btn.disabled=true; status('portfolioStatus','Saving…');
    try {
      const activity_ids=[...document.querySelectorAll('[data-include-activity]:checked')].map(x=>x.dataset.includeActivity);
      const certificate_ids=[...document.querySelectorAll('[data-include-cert]:checked')].map(x=>x.dataset.includeCert);
      await api('/api/cpd-portfolio/portfolio',{method:'PUT',body:JSON.stringify({name:document.getElementById('portfolioName').value,period:document.getElementById('portfolioPeriod').value,activity_ids,certificate_ids})});
      status('portfolioStatus','Saved. Visitor view updated.'); await load();
    } catch(e) { status('portfolioStatus',e.message); }
    finally { btn.disabled=false; }
  });
  load();
})();

