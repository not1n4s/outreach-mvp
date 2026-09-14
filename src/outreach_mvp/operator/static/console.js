"use strict";
const main = document.querySelector("main");
const modal = document.querySelector("#modal");
const modalContent = document.querySelector("#modal-content");
const navItems = [["overview","Overview","layout-dashboard"],["campaigns","Campaigns","folder"],["prospects","Prospects","building-2"],["review","Review Queue","clipboard-check"],["outreach","Outreach","mail"],["results","Results","chart-no-axes-combined"],["automation","Automation","workflow"],["health","System Health","activity"]];
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const icon = name => `<img src="/operator/assets/icons/${name}.svg" alt="">`;
const label = value => String(value || "unknown").replaceAll("_", " ");
const date = value => value ? new Date(value).toLocaleString(undefined,{dateStyle:"medium",timeStyle:"short"}) : "Not scheduled";
const number = value => new Intl.NumberFormat().format(value || 0);
let cache = {}, reviewPart = 0, selectedDraft = new URLSearchParams(location.search).get("draft");
let renderVersion = 0;

async function api(path, options = {}) {
  const response = await fetch("/v1" + path, {headers:{"Content-Type":"application/json"}, ...options});
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error?.message || (Array.isArray(data.detail) ? data.detail.map(e => `${e.loc.slice(1).join(".")}: ${e.msg}`).join("; ") : "Operation could not complete."));
  }
  return response.json();
}
const post = (path, body = {}) => api(path, {method:"POST", body:JSON.stringify(body)});
function toast(message) { const node=document.querySelector("#toast"); node.textContent=message;node.hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>node.hidden=true,6500); }
function badge(value) { const color=["completed","complete","qualified","approved","ready","sent","positive_reply"].includes(value)?"green":["pending_review","pending","hold","paused","insufficient_evidence","attention"].includes(value)?"amber":["failed","reject","rejected","offline"].includes(value)?"red":["running","replied","review"].includes(value)?"blue":"muted";return `<span class="badge ${color}">${esc(label(value))}</span>`; }
function button(text, action, id="", primary=false, symbol="") {return `<button class="button ${primary?"primary":""}" data-action="${action}" data-id="${esc(id)}">${symbol?icon(symbol):""}${esc(text)}</button>`;}
function heading(title, subtitle="", actions="") {return `<div class="page-heading"><div><div class="eyebrow">OUTREACH WORKSPACE</div><h1>${esc(title)}</h1>${subtitle?`<p class="subtitle">${esc(subtitle)}</p>`:""}</div><div class="actions">${actions}</div></div>`;}
function empty(title, message="", action="") {return `<div class="empty">${icon("inbox")}<strong>${esc(title)}</strong>${message?`<p>${esc(message)}</p>`:""}${action}</div>`;}
function table(headers, rows) {return `<div class="table-wrap"><table><thead><tr>${headers.map(h=>`<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(cell=>`<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;}
function metrics(items) {return `<div class="metrics">${items.map(([name,value,foot,symbol])=>`<div class="metric"><div class="metric-label">${esc(name)}${symbol?icon(symbol):""}</div><div class="metric-value">${number(value)}</div><div class="metric-foot">${esc(foot)}</div></div>`).join("")}</div>`;}
function select(name, title, options, value="") {return `<label>${esc(title)}<select name="${name}">${options.map(([v,t])=>`<option value="${esc(v)}" ${v===value?"selected":""}>${esc(t)}</option>`).join("")}</select></label>`;}
function section(title, content, link="") {return `<section><div class="section-head"><h2>${esc(title)}</h2>${link}</div>${content}</section>`;}
function campaignRows(campaigns) {return campaigns.map(c=>[`<a class="strong" href="/operator/campaigns/${encodeURIComponent(c.id)}">${esc(c.request.name)}</a><div class="small">${esc(c.request.niche)}</div>`,esc(c.request.geography),badge(c.state),esc(c.stage),esc(date(c.created_at))]);}
function prospectRows(prospects) {return prospects.map(p=>[`<a class="strong" href="/operator/prospects/${encodeURIComponent(p.id)}">${esc(p.name)}</a><div class="small">${esc(p.domain)}</div>`,esc(p.geography || "Unverified"),badge(p.qualification),`<strong>${p.score.toFixed(0)}</strong><div class="small">${esc(label(p.profile))}</div>`,badge(p.audit_status),esc(p.contacts.find(c=>c.kind==="email")?.value || "No published email")]);}
async function loadWorkspace() {const [campaigns,prospects,drafts] = await Promise.all([api("/campaigns"),api("/prospects"),api("/outreach")]);cache={...cache,campaigns,prospects,drafts};return cache;}

async function render(quiet = false) {
  const version=++renderVersion;
  const parts=location.pathname.replace(/^\/operator\/?/,"").split("/");
  const page=parts[0] || "overview", id=parts[1];
  document.querySelector("#breadcrumb").textContent="Workspace / " + (navItems.find(v=>v[0]===page)?.[1] || "Overview");
  document.title=`${navItems.find(v=>v[0]===page)?.[1] || "Overview"} | OUTREACH`;
  document.querySelector("#nav").innerHTML=navItems.map(([key,name,symbol],i)=>`${i===6?'<div class="nav-divider"></div>':""}<a class="nav-link ${page===key?"active":""}" href="/operator/${key}" ${page===key?'aria-current="page"':""}>${icon(symbol)}${name}</a>`).join("");
  if(!quiet)main.innerHTML='<div class="loading">Loading workspace...</div>';
  try {
    let html;
    if(page==="overview") html=await overview();
    else if(page==="campaigns") html=id?await campaignDetail(id):await campaignsView();
    else if(page==="prospects") html=id?await prospectDetail(id):await prospectsView();
    else if(page==="review") html=await reviewView();
    else if(page==="outreach") html=await outreachView();
    else if(page==="results") html=await resultsView();
    else if(page==="automation") html=await automationView();
    else if(page==="health") html=await healthView();
    else html=empty("Page not found");
    if(version!==renderVersion)return;
    main.innerHTML=html;
    bindFilters(page);
  }catch(error){ if(version===renderVersion)main.innerHTML=`<div class="page-error"><h2>Workspace unavailable</h2><p>${esc(error.message)}</p>${button("Try again","refresh","",false,"refresh-cw")}</div>`; }
}

async function overview(){
  const [m,{campaigns,prospects,drafts}]=await Promise.all([api("/metrics/overview"),loadWorkspace()]);
  const pending=drafts.filter(d=>d.state==="pending_review");
  const pipeline=[["Discovered",prospects.length],["Qualified",m.qualified_prospects],["Audited",prospects.filter(p=>p.audit_status==="complete").length],["Drafts ready",drafts.length],["Approved",m.approved],["Sent",m.sent]];
  return heading("Overview","Your campaigns, opportunities, and next decisions.",button("New campaign","new-campaign","",true,"plus"))+
    metrics([["Total prospects",m.total_prospects,`${m.new_prospects} awaiting qualification`,"users"],["Qualified prospects",m.qualified_prospects,`${m.under_audit} awaiting audit`,"building-2"],["Pending approval",m.pending_approval,`${m.approved} approved for sending`,"clipboard-check"],["Positive replies",m.positive_replies,`${m.meetings} meetings · ${m.conversions} clients`,"mail"]])+
    `<div class="split"><div>${section("Active campaigns",campaigns.length?table(["Campaign","Geography","State","Stage","Created"],campaignRows(campaigns.slice(0,5))):empty("No campaigns yet","Your workspace is ready for a first campaign.",button("Create campaign","new-campaign","",true,"plus")),`<a href="/operator/campaigns">All campaigns</a>`)}
    ${section("Needs your review",pending.length?table(["Prospect","Service","State"],pending.slice(0,4).map(d=>[`<a href="/operator/review?draft=${encodeURIComponent(d.id)}">${esc(prospects.find(p=>p.id===d.prospect_id)?.name || d.recipient)}</a>`,esc(d.service),badge(d.state)])):empty("Review queue is clear"),'<a href="/operator/review">Open review queue</a>')}</div>
    <div>${section("Pipeline",pipeline.map(([name,count])=>`<div class="pipeline-stage"><span>${name}</span><progress value="${count}" max="${Math.max(prospects.length,drafts.length,m.sent,1)}"></progress><strong>${count}</strong></div>`).join(""))}
    ${section("Outreach results",`<div class="mini-metrics"><span><strong>${m.sent}</strong>sent</span><span><strong>${m.replies}</strong>replies</span><span><strong>${m.meetings}</strong>meetings</span></div><div class="small">${m.active_campaigns} active campaigns</div>`)}</div></div>`;
}
async function campaignsView(){const {campaigns}=await loadWorkspace();return heading("Campaigns",`${campaigns.length} campaigns in your workspace`,button("New campaign","new-campaign","",true,"plus"))+(campaigns.length?table(["Campaign","Geography","State","Stage","Created"],campaignRows(campaigns)):empty("No campaigns yet","Create a campaign to begin.",button("New campaign","new-campaign","",true,"plus")));}
async function campaignDetail(id){
  const [c,{prospects,drafts}]=await Promise.all([api(`/campaigns/${id}`),loadWorkspace()]);cache.campaign=c;
  const ps=prospects.filter(p=>p.campaign_id===id), ds=drafts.filter(d=>d.campaign_id===id);
  const stages=["Niche Intelligence","Discovery","Qualification","Deep Audit","Pain Analysis","Opportunity Analysis","Offer Generation","Outreach Drafting","Review","Sending"];
  const current=c.state==="review"?8:Math.max(0,stages.indexOf(c.stage));
  return `<a class="subtle-link" href="/operator/campaigns">← Campaigns</a>`+heading(c.request.name,`${c.request.niche} / ${c.request.geography}`,`${c.state==="pending"?button("Run now","run-campaign",id,true,"play"):""}${["pending","running"].includes(c.state)?button("Pause","pause-campaign",id,false,"pause"):""}${badge(c.state)}`)+
    metrics([["Discovered",ps.length,`Target ${c.request.discovery_target}`,"building-2"],["Shortlisted",ps.filter(p=>p.qualification==="qualified").length,`Target ${c.request.shortlist_target}`,"users"],["Audits complete",ps.filter(p=>p.audit_status==="complete").length,"Prospect-specific evidence","shield-check"],["Drafts ready",ds.length,`${ds.filter(d=>d.state==="pending_review").length} pending review`,"mail"]])+
    `<div class="timeline">${stages.map((stage,i)=>`<div class="step ${i<current?"done":i===current?"current":""}"><span>${String(i+1).padStart(2,"0")}</span>${stage}</div>`).join("")}</div>`+
    `<div class="mini-metrics"><span><strong>Services</strong>${esc(c.request.available_services.join(" · "))}</span><span><strong>Scheduled</strong>${esc(date(c.next_run_at))}</span></div>`+
    c.issues.map(issue=>`<div class="note">${esc(issue)}</div>`).join("")+
    section("Campaign prospects",ps.length?table(["Company","Geography","Qualification","Score","Audit","Contact"],prospectRows(ps)):empty(c.state==="running"?"Campaign is running":"No prospects collected"),'<a href="/operator/prospects">All prospects</a>');
}
async function prospectsView(){const {campaigns}=await loadWorkspace();return heading("Prospects",`${cache.prospects.length} source-backed prospect records`)+`<div class="filters" id="prospect-filters"><label class="search">Search<input name="query" placeholder="Company, domain, niche, geography"></label>`+
 select("campaign","Campaign",[["","All campaigns"],...campaigns.map(c=>[c.id,c.request.name])])+select("qualification","Qualification",["","new","qualified","hold","reject"].map(v=>[v,v?label(v):"All states"]))+
 select("audit","Audit",["","pending","complete","insufficient_evidence","failed"].map(v=>[v,v?label(v):"All audits"]))+
 select("outreach","Outreach",["","pending_review","approved","sent","replied","rejected"].map(v=>[v,v?label(v):"All outreach"]))+
 `<label>Minimum score<input type="number" min="0" max="100" name="score" value="0"></label></div><div id="prospect-table"></div>`;}
async function prospectDetail(id){
  const [p,audit,{campaigns,drafts}]=await Promise.all([api(`/prospects/${id}`),api(`/prospects/${id}/audit`),loadWorkspace()]);
  cache.prospect=p;cache.audit=audit;
  const draft=drafts.find(d=>d.prospect_id===id), campaign=campaigns.find(c=>c.id===p.campaign_id);
  return `<a class="subtle-link" href="/operator/prospects">← Prospects</a>`+heading(p.name,p.domain,`${badge(p.qualification)}${draft?`<a class="button primary" href="/operator/review?draft=${encodeURIComponent(draft.id)}">${icon("mail")}Review outreach</a>`:""}`)+
    `<div class="detail-grid"><aside><dl class="details"><div><dt>Campaign</dt><dd><a href="/operator/campaigns/${p.campaign_id}">${esc(campaign?.request.name)}</a></dd></div><div><dt>Website</dt><dd><a href="${esc(p.website)}" target="_blank" rel="noopener noreferrer">${esc(p.domain)} ${icon("external-link")}</a></dd></div><div><dt>Geography</dt><dd>${esc(p.geography || "Unverified")}</dd></div><div><dt>Prospect type</dt><dd>${esc(label(p.profile))}</dd></div><div><dt>Opportunity priority</dt><dd>${p.score.toFixed(0)} / 100</dd></div><div><dt>Audit status</dt><dd>${badge(p.audit_status)}</dd></div>${p.contacts.map(c=>`<div><dt>${esc(label(c.kind))}</dt><dd class="contact-line">${esc(c.value)}</dd></div>`).join("")}</dl></aside><div>`+
    section("Audited opportunities",audit?.opportunities.length?audit.opportunities.map(o=>`<article class="opportunity"><div class="status-line"><h3>${esc(o.pain)}</h3>${badge("inference")}</div><p class="small">${esc(o.rationale)}</p><div class="quote">${esc(audit.facts.find(f=>f.id===o.evidence_ids[0])?.source.evidence_text)}</div><strong>${esc(o.service)}</strong><div class="scores"><span>Confidence ${Math.round(o.confidence*100)}%</span><span>Commercial significance ${o.commercial_significance}/100</span><span>Service fit ${o.service_fit}/100</span></div></article>`).join(""):empty("No defensible opportunity yet",p.audit_status==="insufficient_evidence"?"Available evidence does not justify an outreach draft.":"Audit has not produced an opportunity."))+
    section("Qualification",p.score_components.length?table(["Component","Contribution","Reason"],p.score_components.map(c=>[esc(c.name),`${Math.round(c.value*c.weight)} / ${c.weight}`,esc(c.reason)])):empty("Not qualified yet"))+
    section("Source evidence",p.evidence.length?table(["Observed fact","Source","Retrieved"],p.evidence.map(f=>[`<strong>${esc(f.claim)}</strong><details><summary>Source quotation</summary><div class="quote">${esc(f.source.evidence_text)}</div></details>`,`<a href="${esc(f.source.url)}" target="_blank" rel="noopener noreferrer">${esc(new URL(f.source.url).hostname)} ${icon("external-link")}</a>`,esc(date(f.source.retrieved_at))])):empty("No evidence collected"))+
    (draft?section("Outreach",`<h3>${esc(draft.message.subject)}</h3><div class="message-body">${esc(draft.message.body)}</div>${badge(draft.state)}`):"")+`</div></div>`;
}
async function reviewView(){
  const {drafts,prospects}=await loadWorkspace();
  const pending=drafts.filter(d=>d.state==="pending_review");
  const selected=drafts.find(d=>d.id===selectedDraft) || pending[0];cache.selected=selected;
  if(!selected)return heading("Review Queue","Prospect evidence and final outreach decisions.")+empty("No drafts awaiting review");
  const prospect=prospects.find(p=>p.id===selected.prospect_id);const audit=await api(`/prospects/${selected.prospect_id}/audit`);cache.audit=audit;
  const choices=pending.some(d=>d.id===selected.id)?pending:[selected,...pending];
  const message=reviewPart===0?selected.message:selected.followups[reviewPart-1];
  return heading("Review Queue",`${pending.length} drafts awaiting your decision`,badge(selected.state))+
    `<div class="review-layout"><div class="review-list">${choices.map(d=>`<a class="review-item ${d.id===selected.id?"selected":""}" href="/operator/review?draft=${encodeURIComponent(d.id)}"><strong>${esc(prospects.find(p=>p.id===d.prospect_id)?.name || d.recipient)}</strong><div class="small">${esc(d.service)}</div><div class="small">${esc(d.recipient)}</div></a>`).join("")}</div>
    <article class="review-reader"><div class="section-head"><div><h2><a href="/operator/prospects/${selected.prospect_id}">${esc(prospect?.name)}</a></h2><div class="small">To: ${esc(selected.recipient)}</div></div><strong>${prospect?.score.toFixed(0)}<span class="small"> /100</span></strong></div>
    <h3>${esc(selected.pain)}</h3><div class="small">Commercial hypothesis · ${esc(selected.service)}</div><div class="quote">${esc(selected.supporting_quote)}</div><div class="small">${esc(selected.offer)}</div>
    <div class="tabs" role="tablist">${["Initial email","Follow-up 1","Follow-up 2"].map((t,i)=>`<button class="tab ${reviewPart===i?"active":""}" data-action="review-part" data-id="${i}" role="tab" aria-selected="${reviewPart===i}">${t}</button>`).join("")}</div>
    <h3>${esc(message.subject)}</h3><div class="message-body">${esc(message.body)}</div>
    <div class="check-row">${icon("shield-check")}Prospect evidence linked · published contact · revision ${selected.revision}</div>
    <div class="actions">${["pending_review","approved","rejected"].includes(selected.state)?button("Approve","approve",selected.id,true,"check")+button("Edit","edit-draft",selected.id,false,"pencil")+button("Reject","reject",selected.id,false,"x"):""}${["approved","sent"].includes(selected.state)?`<a class="button" href="/v1/outreach/${selected.id}/export?part=${reviewPart}">${icon("download")}Export email</a>`+button("Send","send-dialog",selected.id,false,"send"):""}</div></article></div>`;
}
async function outreachView(){const {drafts,prospects}=await loadWorkspace();return heading("Outreach",`${drafts.length} prospect-specific conversations`,badge("human_review"))+`<div class="filters" id="outreach-filters">${select("state","Status",["","pending_review","approved","scheduled","sent","replied","rejected","failed"].map(v=>[v,v?label(v):"All messages"]))}<label class="search">Search<input name="query" placeholder="Recipient, service or subject"></label></div><div id="outreach-table"></div>`;}
async function resultsView(){
  const [m,groups,events,{drafts}]=await Promise.all([api("/metrics/results"),api("/metrics/compare"),api("/outcomes"),loadWorkspace()]);cache.outcomes=events;
  return heading("Results","Observed replies, meetings, and commercial outcomes.",drafts.length?button("Record outcome","outcome-dialog","",true,"plus"):"")+
    metrics([["Emails sent",m.sent,"SMTP receipts + operator records","send"],["Replies",m.replies,`${Math.round(m.reply_rate*100)}% reply rate`,"mail"],["Positive replies",m.positive_replies,"Recorded positive responses","circle-check"],["Meetings",m.meetings,`${m.conversions} clients / conversions`,"users"]])+
    `<div class="filters" id="comparison-filters">${select("group","Compare by",["campaign","niche","profile","pain","service","offer","message_style","signal_pattern"].map(v=>[v,label(v)]))}</div><div id="comparison-table">${comparisonTable(groups)}</div>`+
    (m.low_sample?'<div class="small">Fewer than 30 sent messages. Results are descriptive; no scoring weights have been changed.</div>':"")+
    section("Outcome history",events.length?table(["Recorded","Prospect / recipient","Outcome","Notes"],events.slice(0,100).map(e=>[esc(date(e.created_at)),esc(drafts.find(d=>d.id===e.draft_id)?.recipient),badge(e.kind),esc(e.note)])):empty("No outcomes recorded"));
}
function comparisonTable(groups){return groups.length?table(["Group","Drafts","Sent","Positive","Meetings","Clients"],groups.map(g=>[esc(g.group),g.drafts,g.sent,g.positive_replies,g.meetings,g.conversions])):empty("No campaign results yet");}
async function automationView(){
  const data=await api("/automation");cache.campaigns=data.campaigns;
  return heading("Automation","Campaign scheduling and the local execution queue.",badge(data.last_tick?"ready":"attention"))+
    `<div class="mini-metrics"><span><strong>Scheduler</strong>n8n</span><span><strong>Last heartbeat</strong>${data.last_tick?esc(date(data.last_tick)):"Not received"}</span><span><strong>Mode</strong>Sequential</span></div>`+
    section("Campaign queue",data.campaigns.length?table(["Campaign","State","Auto run","Scheduled for","Action"],data.campaigns.map(c=>[`<a href="/operator/campaigns/${c.id}">${esc(c.request.name)}</a>`,badge(c.state),c.auto_run?badge("enabled"):badge("off"),esc(date(c.next_run_at)),c.state==="pending"?`<div class="actions">${button("Schedule","schedule-dialog",c.id,false,"clock")}${button("Run now","run-campaign",c.id,true,"play")}</div>`:c.state==="running"?button("Pause","pause-campaign",c.id,false,"pause"):"—"])):empty("No campaigns queued"));
}
async function healthView(){const h=await api("/system/health");cache.health=h;return heading("System Health",`Checked ${date(h.checked_at)}`,button("Check again","refresh","",false,"refresh-cw"))+
    h.checks.map(c=>`<div class="health-row"><strong class="health-name">${icon(c.name==="SQLite"?"folder":"activity")}${esc(c.name)}</strong>${badge(c.status)}<span class="health-detail">${esc(c.detail)}</span></div>`).join("")+
    `<div class="mini-metrics"><span><strong>Model</strong>${esc(h.model)}</span><span><strong>Real sending</strong>${h.sending_enabled?"Configured; explicit approval required":"Disabled"}</span><span><strong>Scheduler heartbeat</strong>${h.scheduler_last_tick?esc(date(h.scheduler_last_tick)):"Not received"}</span></div>`+
    section("Recent campaign issues",h.issues.length?h.issues.map(i=>`<h3>${esc(i.campaign)} · ${esc(i.stage)}</h3>${i.issues.map(s=>`<div class="note">${esc(s)}</div>`).join("")}`).join(""):empty("No campaign issues recorded"));}

function bindFilters(page){
  if(page==="prospects" && document.querySelector("#prospect-filters")){
    const node=document.querySelector("#prospect-filters");
    const update=()=>{const value=n=>node.querySelector(`[name="${n}"]`).value;const q=value("query").toLowerCase();const ps=cache.prospects.filter(p=>{
      const campaign=cache.campaigns.find(c=>c.id===p.campaign_id);const draft=cache.drafts.find(d=>d.prospect_id===p.id);
      return (!value("campaign")||value("campaign")===p.campaign_id)&&(!value("qualification")||p.qualification===value("qualification"))&&(!value("audit")||p.audit_status===value("audit"))&&(!value("outreach")||draft?.state===value("outreach"))&&p.score>=Number(value("score"))&&`${p.name} ${p.domain} ${p.geography} ${campaign?.request.niche} ${campaign?.request.geography} ${draft?.service}`.toLowerCase().includes(q);
    });document.querySelector("#prospect-table").innerHTML=ps.length?table(["Company","Geography","Qualification","Score","Audit","Contact"],prospectRows(ps))+`<div class="row-count">${ps.length} prospects</div>`:empty("No matching prospects");};node.addEventListener("input",update);update();
  }
  if(page==="outreach"){
    const node=document.querySelector("#outreach-filters");
    const update=()=>{const state=node.querySelector("select").value,query=node.querySelector("input").value.toLowerCase();const ds=cache.drafts.filter(d=>(!state||d.state===state)&&`${d.recipient} ${d.service} ${d.message.subject}`.toLowerCase().includes(query));document.querySelector("#outreach-table").innerHTML=ds.length?table(["Prospect / recipient","Subject","Service","Status","Review"],ds.map(d=>[`<strong>${esc(cache.prospects.find(p=>p.id===d.prospect_id)?.name)}</strong><div class="small">${esc(d.recipient)}</div>`,esc(d.message.subject),esc(d.service),badge(d.state),`<a href="/operator/review?draft=${encodeURIComponent(d.id)}">Open conversation</a>`])):empty("No outreach in this view");};node.addEventListener("input",update);update();
  }
  document.querySelector("#comparison-filters select")?.addEventListener("change",async event=>{try{document.querySelector("#comparison-table").innerHTML=comparisonTable(await api(`/metrics/compare?group_by=${encodeURIComponent(event.target.value)}`));}catch(e){toast(e.message);}});
}
function openModal(title, html){modalContent.innerHTML=`<h2>${esc(title)}</h2>${html}`;modal.showModal();}
function newCampaign(){openModal("New campaign",`<form id="campaign-form"><div class="form-grid"><label class="full">Campaign name<input name="name" required maxlength="160" placeholder="Ohio growth outreach"></label><label>Niche<input name="niche" required placeholder="HVAC contractors"></label><label>Geography<input name="geography" required placeholder="Ohio"></label><label class="full">Available services<textarea name="services" required placeholder="Website development&#10;Lead capture automation"></textarea></label><label>Discovery target<input name="discovery_target" type="number" value="250" min="1" max="350" required></label><label>Shortlist target<input name="shortlist_target" type="number" value="40" min="1" max="50" required></label><label class="full">Cities / search areas (optional)<textarea name="locations" placeholder="Columbus, Ohio&#10;Cleveland, Ohio&#10;Cincinnati, Ohio"></textarea></label></div><div class="form-footer"><button class="button primary" type="submit">Create campaign</button></div></form>`);document.querySelector("#campaign-form").onsubmit=async event=>{event.preventDefault();const data=new FormData(event.target);try{const c=await post("/campaigns",{name:data.get("name"),niche:data.get("niche"),geography:data.get("geography"),available_services:data.get("services").split(/\r?\n/).map(s=>s.trim()).filter(Boolean),discovery_target:Number(data.get("discovery_target")),shortlist_target:Number(data.get("shortlist_target")),discovery_locations:data.get("locations").split(/\r?\n/).map(s=>s.trim()).filter(Boolean)});modal.close();navigate(`/operator/campaigns/${c.id}`);}catch(e){toast(e.message);}};}
function editDraft(){const draft=cache.selected;openModal("Edit outreach",`<form id="edit-form"><label>Subject<input name="subject" value="${esc(draft.message.subject)}" required maxlength="200"></label><label>Initial email<textarea name="body" rows="9" required>${esc(draft.message.body)}</textarea></label>${draft.followups.map((f,i)=>`<label>Follow-up ${i+1} subject<input name="subject${i}" value="${esc(f.subject)}" required maxlength="200"></label><label>Follow-up ${i+1}<textarea name="body${i}" rows="5" required>${esc(f.body)}</textarea></label>`).join("")}<div class="form-footer"><button class="button primary" type="submit">Save for review</button></div></form>`);document.querySelector("#edit-form").onsubmit=async event=>{event.preventDefault();const data=new FormData(event.target);try{await post(`/outreach/${draft.id}/review`,{action:"edit",expected_revision:draft.revision,message:{subject:data.get("subject"),body:data.get("body")},followups:[0,1].map(i=>({subject:data.get(`subject${i}`),body:data.get(`body${i}`)}))});modal.close();toast("Edits saved. Approval required.");render();}catch(e){toast(e.message);}};}
function scheduleDialog(id){const c=cache.campaigns.find(c=>c.id===id);openModal("Campaign schedule",`<form id="schedule-form"><h3>${esc(c.request.name)}</h3><label class="check-label"><input type="checkbox" name="auto_run" ${c.auto_run?"checked":""}>Auto run</label><label>Run at (local time)<input type="datetime-local" name="time"></label><div class="form-footer"><button class="button primary" type="submit">Save schedule</button></div></form>`);document.querySelector("#schedule-form").onsubmit=async event=>{event.preventDefault();const data=new FormData(event.target);try{await post(`/campaigns/${id}/schedule`,{auto_run:data.has("auto_run"),next_run_at:data.get("time")?new Date(data.get("time")).toISOString():null});modal.close();toast("Schedule saved.");render();}catch(e){toast(e.message);}};}
function outcomeDialog(){const drafts=cache.drafts.filter(d=>["approved","sent","replied"].includes(d.state));if(!drafts.length){toast("No approved or sent outreach available.");return;}openModal("Record observed outcome",`<form id="outcome-form">${select("draft","Conversation",drafts.map(d=>[d.id,d.recipient+" · "+d.message.subject]))}${select("kind","Outcome",["sent","delivered","replied","positive_reply","negative_reply","meeting","converted","no_response","unsubscribe","not_now","wrong_person","question","out_of_office","failed"].map(k=>[k,label(k)]))}<label>Notes / reply<textarea name="note" rows="4"></textarea></label><label>Revenue (conversion only)<input name="revenue" type="number" min="0" step="0.01"></label><div class="form-footer"><button class="button primary" type="submit">Record outcome</button></div></form>`);const key=crypto.randomUUID();document.querySelector("#outcome-form").onsubmit=async event=>{event.preventDefault();const data=new FormData(event.target);try{await post(`/outreach/${data.get("draft")}/outcomes`,{idempotency_key:key,kind:data.get("kind"),note:data.get("note"),revenue:data.get("revenue")===""?null:Number(data.get("revenue"))});modal.close();toast("Outcome recorded.");render();}catch(e){toast(e.message);}};}
async function sendDialog(){const d=cache.selected;const health=await api("/system/health");if(!health.sending_enabled){toast("Sending is disabled. Sender mailbox configuration is required.");return;}openModal("Authorize one real email",`<p>Recipient: <strong>${esc(d.recipient)}</strong></p><div class="note">This sends ${reviewPart===0?"the initial email":`follow-up ${reviewPart}`} from your configured mailbox.</div><form id="send-form"><label class="check-label"><input type="checkbox" required>I authorize sending this reviewed message now.</label><div class="form-footer"><button class="button primary" type="submit">Send one email</button></div></form>`);document.querySelector("#send-form").onsubmit=async event=>{event.preventDefault();event.submitter.disabled=true;try{await post(`/outreach/${d.id}/send`,{authorize_send:true,expected_revision:d.revision,part:reviewPart});modal.close();toast("Email sent.");render();}catch(e){toast(e.message);event.submitter.disabled=false;}};}
function navigate(path){history.pushState({},"",path);selectedDraft=new URLSearchParams(location.search).get("draft");reviewPart=0;document.body.classList.remove("menu-open");render();window.scrollTo(0,0);}
document.addEventListener("click",async event=>{
  const anchor=event.target.closest("a");
  if(anchor?.getAttribute("href")?.startsWith("/operator")&&!event.ctrlKey&&!event.metaKey){event.preventDefault();navigate(anchor.getAttribute("href"));return;}
  const node=event.target.closest("[data-action]");if(!node)return;
  const action=node.dataset.action,id=node.dataset.id;
  try{
    if(action==="new-campaign")newCampaign();
    else if(action==="refresh")render();
    else if(action==="edit-draft")editDraft();
    else if(action==="schedule-dialog")scheduleDialog(id);
    else if(action==="outcome-dialog")outcomeDialog();
    else if(action==="send-dialog")await sendDialog();
    else if(action==="review-part"){reviewPart=Number(id);selectedDraft=cache.selected.id;render();}
    else if(action==="approve"||action==="reject"){node.disabled=true;await post(`/outreach/${id}/review`,{action,expected_revision:cache.selected.revision});toast(action==="approve"?"Approved. Nothing has been sent.":"Draft rejected.");render();}
    else if(action==="pause-campaign"){await post(`/campaigns/${id}/pause`);toast("Pause requested. The active bounded operation may finish first.");render();}
    else if(action==="run-campaign"){node.disabled=true;toast("Campaign execution started on the local server.");const operation=post(`/campaigns/${id}/run`);setTimeout(()=>render(),600);await operation;toast("Campaign execution finished. Review its results.");render();}
  }catch(error){toast(error.message);node.disabled=false;}
});
document.querySelector("#menu").onclick=()=>document.body.classList.toggle("menu-open");
window.addEventListener("popstate",()=>{selectedDraft=new URLSearchParams(location.search).get("draft");reviewPart=0;render();});
setInterval(()=>{
  const view=location.pathname.replace(/^\/operator\/?/,"").split("/")[0] || "overview";
  if(!document.hidden && !modal.open && ["overview","campaigns","automation"].includes(view))render(true);
},10000);
render();
