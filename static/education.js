/*
 * Vivid Medi – Education tab (learning hub)
 * Renders into <div id="education-tab">. Self-contained: no server calls.
 * Data is stored in this browser only (localStorage key below); use Export to back up.
 * Certificates: when the server has persistent storage (/api/education/certificates reports enabled),
 * they are saved to the account and available on any logged-in device. Otherwise files are stored in
 * this browser's IndexedDB (CERT_DB below) with metadata in localStorage.
 * The case logbook is for DE-IDENTIFIED learning records only.
 */
(function () {
  "use strict";

  const STORAGE_KEY = "vivid_education_v1";
  const CERT_DB = "vivid_education_files";
  const CERT_STORE = "files";
  const CERT_MAX_BYTES = 50 * 1024 * 1024; // per file
  // Types that are safe to preview in a new tab. Everything else (incl. HTML/SVG) is download-only.
  const CERT_PREVIEW_TYPES = /^(application\/pdf|image\/(png|jpe?g|gif|webp|bmp|avif)|text\/plain)$/i;
  const STATUSES = ["Not started", "Planned", "In progress", "Complete", "RPL applied", "RPL granted"];
  const DONE_STATUSES = ["Complete", "RPL granted"];

  // ACRRM Rural Generalist Fellowship requirements (Training Handbook v6.x, Jan 2026; Training Program Requirements policy, Jan 2026).
  const REQUIREMENT_GROUPS = [
    {
      title: "Core Generalist Training (3 years FTE)",
      items: [
        { id: "primary", name: "Primary care", detail: "12 months FTE in an accredited ACRRM CGT post. Continuity: ≥2 days/week averaged, or blocks of ≥3 months." },
        { id: "secondary", name: "Secondary (inpatient) care", detail: "3 months FTE: rural hospital placement, 60 inpatient RG shifts, or VMO admitting rights (~3 inpatients/week for 12+ months)." },
        { id: "emergency", name: "Emergency care", detail: "3 months FTE: ED placement, 60 ED shifts, or 12 months of 1-in-4 after-hours/weekend ED cover at a 24/7 hospital." },
        { id: "rural", name: "Rural / remote practice", detail: "12 months FTE living and working in an MMM 4–7 community (MMM 3 case by case)." },
        { id: "paeds", name: "Paediatrics", detail: "10-week term, or 50-case log (age ≤16) in GP, ED or integrated rural hospital placement." },
        { id: "obstetrics", name: "Obstetrics", detail: "10-week term, or 25 antenatal + 25 postnatal cases logged, plus intrapartum care via logged deliveries or simulation (REOT, PIMS, CRANA MEC)." },
        { id: "anaesthetics", name: "Anaesthetics", detail: "10-week term, 10 half-day sessions with an anaesthetist + 50 logged procedures, integrated rural hospital + log, or ProStart / ACRGA. GP placement alone does not count." }
      ]
    },
    {
      title: "Advanced Specialised Training (12 months FTE)",
      items: [
        { id: "ast", name: "AST discipline", detail: "One year FTE (two for Surgery) in an accredited AST post. Options include Emergency Medicine, Remote Medicine, Aboriginal & Torres Strait Islander Health, Mental Health, Anaesthetics, O&G, Paediatrics, Population Health." }
      ]
    },
    {
      title: "Education requirements",
      items: [
        { id: "edprogram", name: "ACRRM Fellowship Education Program", detail: "Orientation, cultural training (JCTS), workshops and online modules." },
        { id: "rest", name: "Rural Emergency Skills Training (REST)", detail: "Required ACRRM emergency course." },
        { id: "als2", name: "Advanced Life Support 2 (ALS2)", detail: "Once during training or within 3 years before Fellowship. Also required for WACHS credentialing." }
      ]
    },
    {
      title: "Assessments",
      items: [
        { id: "supervisor", name: "Supervisor reports", detail: "Regular reports from your supervisor." },
        { id: "cbd", name: "Case Based Discussions (CBD)", detail: "Workplace-based assessment." },
        { id: "minicex", name: "Mini-CEX", detail: "Mini Clinical Evaluation Exercises." },
        { id: "msf", name: "Multi-Source Feedback (MSF)", detail: "Feedback from colleagues and staff." },
        { id: "logbook", name: "Procedural skills logbook", detail: "Keep it current from day one." },
        { id: "mcq", name: "MCQ exam", detail: "Check enrolment windows on the ACRRM assessment dates page." },
        { id: "stamps", name: "StAMPS", detail: "Structured Assessment using Multiple Patient Scenarios." }
      ]
    }
  ];

  const LOG_CATEGORIES = [
    { id: "paeds", label: "Paediatric case (≤16 yrs)", target: 50 },
    { id: "antenatal", label: "Antenatal case", target: 25 },
    { id: "postnatal", label: "Postnatal case", target: 25 },
    { id: "intrapartum", label: "Intrapartum (delivery or simulation)", target: 0 },
    { id: "anaesthetic", label: "Anaesthetic procedure", target: 50 },
    { id: "skin", label: "Skin procedure / excision", target: 0 },
    { id: "emergency", label: "Emergency presentation", target: 0 },
    { id: "procedure", label: "Other procedure", target: 0 },
    { id: "other", label: "Other learning case", target: 0 }
  ];

  const DEFAULT_COURSES = [
    { name: "ALS2 (Advanced Life Support Level 2)", note: "Needed for WACHS credentialing and ACRRM." },
    { name: "REST (Rural Emergency Skills Training)", note: "ACRRM education requirement." },
    { name: "Intrapartum simulation (REOT / PIMS / CRANA MEC)", note: "Covers the intrapartum part of the obstetric requirement." },
    { name: "PFP foundation general practice modules", note: "Due within 3 months of starting the PFP." },
    { name: "Cultural training (JCTS)", note: "Part of the ACRRM education program." },
    { name: "Anaesthetics pathway (sessions / ProStart)", note: "10 half-day sessions + 50 logged procedures, or a certificate route." },
    { name: "ACRRM MCQ", note: "" },
    { name: "ACRRM StAMPS", note: "" }
  ];

  const DEFAULT_MILESTONES = [
    { date: "2026-12-03", label: "ACRRM offers released" },
    { date: "2027-01-12", label: "Start PFP – Kalbarri" },
    { date: "2027-04-12", label: "PFP foundation modules due (approx. 3 months)" },
    { date: "2027-08-02", label: "ACRRM training commences (AGPT)" }
  ];

  const RESOURCES = [
    { group: "ACRRM", title: "Fellowship Training Handbook", url: "https://www.acrrm.org.au/docs/default-source/all-files/handbook-fellowship-training.pdf" },
    { group: "ACRRM", title: "Training Program Requirements policy", url: "https://www.acrrm.org.au/docs/default-source/all-files/training-program-requirements-policy.pdf" },
    { group: "ACRRM", title: "Assessment dates & enrolments", url: "https://acrrm.org.au/fellowship/discover-fellowship/assessment-dates-and-enrolments" },
    { group: "ACRRM", title: "Core Generalist Training overview", url: "https://www.acrrm.org.au/fellowship/discover-fellowship/core-training" },
    { group: "PFP & funding", title: "Pre-Fellowship Program (Dept of Health)", url: "https://www.health.gov.au/our-work/pre-fellowship-program" },
    { group: "PFP & funding", title: "GP training incentive payments", url: "https://www.health.gov.au/our-work/gp-training-incentive-payments" },
    { group: "PFP & funding", title: "Rural Health West – events & courses", url: "https://ruralhealthwest.com.au/events/" },
    { group: "PFP & funding", title: "Rural Health West – financial support", url: "https://ruralhealthwest.com.au/t27k" },
    { group: "Practice", title: "MBS Online (item lookup)", url: "https://www.mbsonline.gov.au" },
    { group: "Practice", title: "RACGP – AI scribes guidance", url: "https://www.racgp.org.au/running-a-practice/technology/artificial-intelligence-ai/artificial-intelligence-ai-scribes" }
  ];

  const SECTIONS = [
    { id: "overview", label: "Overview" },
    { id: "training", label: "ACRRM Tracker" },
    { id: "logbook", label: "Case Logbook" },
    { id: "courses", label: "Courses" },
    { id: "certificates", label: "Certificates" },
    { id: "notes", label: "Study Notes" },
    { id: "resources", label: "Resources" }
  ];

  let state = null;
  let root = null;
  let activeSection = "overview";
  let editingNoteId = null;
  let logFilter = "all";
  let noteSearch = "";
  let presSearch = "";
  let presCategory = "all";
  let presOpenId = null;
  let libMode = "presentations";
  let procOpenId = null;
  let procCategory = "all";
  let pendingCertFiles = [];
  let certMode = "checking"; // "checking" | "server" | "local"
  let serverCerts = [];
  let certBusy = false;
  const CERT_API = "/api/education/certificates";

  // StudyMate lessons are separate from the bundled reference library and
  // imported into browser-local Education state, never as a replacement backup.
  const STUDYMATE_CATEGORY = "Veterans & military health";
  const STUDYMATE_SCHEMA = "studymate-veteran-gp-1";
  const STUDYMATE_FIELDS = [
    ["takeaways","Key takeaways"],
    ["clinical_context","Clinical context and mechanism"],
    ["assessment","Consultation and assessment"],
    ["red_flags","Red flags and escalation"],
    ["investigations","Investigations"],
    ["management","Management"],
    ["veteran_care","Veteran-specific considerations"],
    ["dva","DVA / RPBS / referrals"],
    ["rural_care","Kalbarri / rural practice considerations"],
    ["follow_up","Follow-up and safety netting"],
    ["case","Illustrative consultation scenario"],
    ["recall","Active recall: questions and answers"],
    ["verification","Points to verify before clinical use"]
  ];
  function studyMateString(value, max, label) {
    if (typeof value !== "string" || !value.trim() || value.length > max) throw new Error("Missing or invalid " + label + ".");
    return value.trim();
  }
  function studyMateURL(value) {
    if (!value || value === "Not supplied") return "";
    const url = new URL(value);
    if (!/^https?:$/.test(url.protocol) || url.username || url.password) throw new Error("Invalid source link.");
    return url.origin + url.pathname;
  }
  // v1.1/1.2 Save note JSON produces topic/tags/body with fixed section headings.
  // Accept that exact format, not arbitrary notes or whole Education backups.
  function legacyStudyMate(data) {
    if (!data || typeof data.topic !== "string" || typeof data.tags !== "string" ||
        !/\bStudyMate\b/i.test(data.tags) || typeof data.body !== "string" || data.body.length > 100000) {
      throw new Error("Choose a StudyMate lesson JSON, not an Education backup.");
    }
    const body = data.body.replace(/\r\n/g, "\n");
    const firstHeading = "\n\n" + STUDYMATE_FIELDS[0][1] + "\n";
    const first = body.indexOf(firstHeading);
    if (first < 0) throw new Error("This lesson does not use the StudyMate GP lesson format.");
    const header = body.slice(0, first);
    function meta(label) {
      const line = header.split("\n").find(function (l) { return l.indexOf(label + ": ") === 0; });
      return line ? line.slice(label.length + 2).trim() : "";
    }
    if (!/^AI draft\b/.test(meta("Status"))) throw new Error("Only completed StudyMate GP lessons can be imported.");
    const sections = {};
    let position = first;
    STUDYMATE_FIELDS.forEach(function (field, i) {
      const marker = "\n\n" + field[1] + "\n";
      if (body.indexOf(marker, position) !== position) throw new Error("Missing section: " + field[1]);
      const start = position + marker.length;
      const next = "\n\n" + (STUDYMATE_FIELDS[i+1] ? STUDYMATE_FIELDS[i+1][1] : "Clinical use note") + "\n";
      const end = body.indexOf(next, start);
      if (end < 0) throw new Error("Incomplete lesson: " + field[1]);
      sections[field[0]] = body.slice(start, end);
      position = end;
    });
    return { schema_version: STUDYMATE_SCHEMA, title: data.topic, status: "AI draft",
      generated_on: meta("Generated"), source: { title: meta("Source"), url: meta("Source URL"), input_truncated: /^Partial source/.test(meta("Input coverage")) }, sections: sections };
  }
  function studyMateCategories() {
    const d = window.VIVID_PRESENTATIONS;
    return Array.from(new Set(((d && d.categories) || []).concat(STUDYMATE_CATEGORY)));
  }
  function studyMateParent(kind, id) {
    const d = kind === "presentations" ? window.VIVID_PRESENTATIONS : kind === "procedures" ? window.VIVID_PROCEDURES : null;
    return d && Array.isArray(d.items) ? d.items.find(function (it) { return it.id === id; }) : null;
  }
  function validateStudyMate(data, restoring) {
    if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error("Invalid lesson file.");
    if (data.schema_version !== STUDYMATE_SCHEMA) data = legacyStudyMate(data);
    if (data.status !== "AI draft") throw new Error("Only completed StudyMate GP lesson drafts can be imported.");
    const category = data.category == null ? STUDYMATE_CATEGORY : studyMateString(data.category, 100, "destination category");
    if (!restoring && !studyMateCategories().includes(category)) throw new Error("Unknown Education destination category. Select a current VividMedi category.");
    let parentKind = "", parentId = "";
    if (data.parent_kind || data.parent_id) {
      parentKind = studyMateString(data.parent_kind, 20, "topic type");
      parentId = studyMateString(data.parent_id, 100, "topic ID");
      if (!["presentations","procedures"].includes(parentKind) || !/^[a-z0-9_-]+$/i.test(parentId)) throw new Error("Invalid linked topic.");
      const parent = studyMateParent(parentKind, parentId);
      if (!restoring && !parent) throw new Error("Linked topic is not available. Select another topic or a standalone lesson in StudyMate.");
      if (!restoring && parentKind === "presentations" && parent && parent.category !== category) throw new Error("The selected topic belongs to a different category.");
    }
    const source = data.source;
    if (!source || typeof source !== "object" || typeof source.input_truncated !== "boolean") throw new Error("Missing source information.");
    const generated = studyMateString(data.generated_on, 10, "lesson date");
    if (!/^\d{4}-\d{2}-\d{2}$/.test(generated)) throw new Error("Invalid lesson date.");
    const sections = {};
    let count = 0;
    if (!data.sections || typeof data.sections !== "object") throw new Error("Missing lesson sections.");
    STUDYMATE_FIELDS.forEach(function (field) {
      sections[field[0]] = studyMateString(data.sections[field[0]], 12000, field[1]);
      count += sections[field[0]].length;
    });
    if (count > 65000) throw new Error("Lesson content is too long.");
    return { schema_version: STUDYMATE_SCHEMA, title: studyMateString(data.title, 300, "title"), status: "AI draft", category: category, parent_kind: parentKind, parent_id: parentId,
      generated_on: generated, source: { title: studyMateString(source.title, 500, "source title"), url: studyMateURL(source.url), input_truncated: source.input_truncated }, sections: sections };
  }
  function storedStudyMate(data) {
    if (!Array.isArray(data)) return [];
    const seen = new Set();
    return data.slice(0, 100).flatMap(function (entry) {
      try {
        if (!entry || typeof entry.id !== "string" || !/^studymate-[a-z0-9]+$/i.test(entry.id) || seen.has(entry.id)) return [];
        const lesson = validateStudyMate(entry, true);
        seen.add(entry.id);
        return [Object.assign(lesson, { id: entry.id })];
      } catch (e) { return []; }
    });
  }
  function studyMatePresentation(lesson) {
    const s = lesson.sections;
    return { id: lesson.id, title: lesson.title, category: lesson.category || STUDYMATE_CATEGORY,
      tags: ["StudyMate", "rural GP", "Kalbarri"].concat(lesson.category === STUDYMATE_CATEGORY ? ["veteran", "DVA"] : []), overview: "AI-generated educational draft — source and clinical guidance require verification.",
      keyFacts: s.takeaways, patho: s.clinical_context, approach: s.assessment, redFlags: s.red_flags,
      investigations: s.investigations, management: s.management, veteranCare: s.veteran_care, dva: s.dva,
      kalbarri: s.rural_care, followUp: s.follow_up, scenario: s.case, recall: s.recall, verify: s.verification,
      sources: [{ title: lesson.source.title, url: lesson.source.url }], procedures: [], studyMate: lesson };
  }
  function studyMateMessage(text) {
    const el = root && root.querySelector("#eduStudyMateStatus");
    if (el) el.textContent = text;
    else window.alert(text);
  }
  async function importStudyMateFile(input) {
    const file = input.files && input.files[0];
    input.value = "";
    if (!file) return;
    if (file.size > 256 * 1024) { studyMateMessage("Choose a StudyMate lesson JSON smaller than 256 KB."); return; }
    try {
      const lesson = validateStudyMate(JSON.parse(await file.text()));
      if (state.studyMateLessons.length >= 100) throw new Error("100 imported lessons maximum. Delete an older import first.");
      if (state.studyMateLessons.some(function (existing) { return existing.category === lesson.category && existing.parent_kind === lesson.parent_kind && existing.parent_id === lesson.parent_id && existing.title === lesson.title && existing.source.url === lesson.source.url && JSON.stringify(existing.sections) === JSON.stringify(lesson.sections); })) throw new Error("This exact lesson has already been imported.");
      const parent = studyMateParent(lesson.parent_kind, lesson.parent_id);
      if (!window.confirm("Add “" + lesson.title + "” to " + lesson.category + (parent ? " and link to “" + parent.title + "”" : "") + "?\n\nSource: " + lesson.source.title + "\n" + (lesson.source.input_truncated ? "Partial source used.\n" : "") + "\nConfirm that this is educational material with no identifiable patient information. This remains an AI draft; check against current guidance before clinical use.")) return;
      const entry = Object.assign(lesson, { id: "studymate-" + uid() });
      const next = Object.assign({}, state, { studyMateLessons: state.studyMateLessons.concat(entry) });
      // Do not change memory or report success unless the existing Education
      // state plus this new entry has been written successfully.
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      state = next;
      setSaveStatus("Saved on this device");
      libMode = "presentations"; presCategory = entry.category; presSearch = ""; presOpenId = entry.id;
      renderPresLibrary();
    } catch (e) {
      studyMateMessage(e instanceof SyntaxError ? "This file is not valid JSON." : (e.message || "Could not import lesson."));
    }
  }
  function deleteStudyMate(id) {
    const entry = state.studyMateLessons.find(function (l) { return l.id === id; });
    if (!entry || !window.confirm("Remove imported lesson “" + entry.title + "”? Other Education records will not change.")) return;
    try {
      const next = Object.assign({}, state, { studyMateLessons: state.studyMateLessons.filter(function (l) { return l.id !== id; }) });
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next)); state = next;
      setSaveStatus("Saved on this device");
      presOpenId = null; presCategory = entry.category; renderPresLibrary();
    } catch (e) { window.alert("Could not remove lesson: " + e.message); }
  }

  function presData() {
    const d = window.VIVID_PRESENTATIONS;
    return d && Array.isArray(d.items) ? Object.assign({}, d, { categories: Array.from(new Set(studyMateCategories().concat((state ? state.studyMateLessons : []).map(function(l) { return l.category; })))), items: d.items.concat((state ? state.studyMateLessons : []).map(studyMatePresentation)) }) : null;
  }

  // ---------- helpers ----------
  function uid() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 8); }
  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" }[c];
    });
  }
  function todayISO() {
    const d = new Date();
    return d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
  }
  function parseLocalDate(iso) {
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso || "");
    return m ? new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3])) : null;
  }
  function daysUntil(iso) {
    const d = parseLocalDate(iso);
    if (!d) return null;
    const t = parseLocalDate(todayISO());
    return Math.round((d - t) / 86400000);
  }
  function formatDate(iso) {
    const d = parseLocalDate(iso);
    return d ? d.toLocaleDateString("en-AU", { day: "numeric", month: "short", year: "numeric" }) : "";
  }
  function safeUrl(url) {
    try {
      const u = new URL(String(url).trim());
      return u.protocol === "https:" || u.protocol === "http:" ? u.href : null;
    } catch (e) { return null; }
  }
  function statusOptions(current) {
    return STATUSES.map(function (s) {
      return '<option value="' + esc(s) + '"' + (s === current ? " selected" : "") + ">" + esc(s) + "</option>";
    }).join("");
  }
  function categoryLabel(id) {
    const c = LOG_CATEGORIES.find(function (x) { return x.id === id; });
    return c ? c.label : id;
  }
  function download(filename, text, type) {
    const blob = new Blob([text], { type: type || "application/octet-stream" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 0);
  }

  // ---------- storage ----------
  function defaults() {
    return {
      version: 1,
      requirements: {},
      log: [],
      courses: DEFAULT_COURSES.map(function (c) { return { id: uid(), name: c.name, note: c.note, status: "Not started", date: "", cost: "", funding: "" }; }),
      milestones: DEFAULT_MILESTONES.map(function (m) { return { id: uid(), date: m.date, label: m.label }; }),
      notes: [],
      studyMateLessons: [],
      links: [],
      certificates: []
    };
  }
  function normalise(data) {
    const base = defaults();
    if (!data || typeof data !== "object") return base;
    return {
      version: 1,
      requirements: data.requirements && typeof data.requirements === "object" ? data.requirements : {},
      log: Array.isArray(data.log) ? data.log : [],
      courses: Array.isArray(data.courses) ? data.courses : base.courses,
      milestones: Array.isArray(data.milestones) ? data.milestones : base.milestones,
      notes: Array.isArray(data.notes) ? data.notes : [],
      studyMateLessons: storedStudyMate(data.studyMateLessons),
      links: Array.isArray(data.links) ? data.links : [],
      certificates: Array.isArray(data.certificates) ? data.certificates : []
    };
  }
  function load() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      return raw ? normalise(JSON.parse(raw)) : defaults();
    } catch (e) {
      return defaults();
    }
  }
  function save() {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
      setSaveStatus("Saved on this device");
    } catch (e) {
      setSaveStatus("Could not save in this browser – use Export to keep a copy.");
    }
  }
  function setSaveStatus(text) {
    const el = root && root.querySelector("#eduSaveStatus");
    if (el) el.textContent = text;
  }

  // ---------- rendering ----------
  function renderShell() {
    root.innerHTML =
      '<div class="edu-intro">' +
        '<div><div class="section-title" style="margin:0">Education</div>' +
        "<p>Your learning hub for the PFP and ACRRM Fellowship: track requirements, log de-identified cases, plan courses and keep study notes. " +
        'Tracker, logbook and notes are stored in this browser. <span id="eduSaveStatus"></span></p></div>' +
        '<div class="edu-backup">' +
          '<button class="edu-btn" type="button" data-action="export-json">Export backup</button>' +
          '<button class="edu-btn" type="button" data-action="import-json">Import backup</button>' +
          '<button class="edu-btn" type="button" data-action="print">Print</button>' +
          '<input type="file" id="eduImportFile" accept="application/json,.json" hidden>' +
        "</div>" +
      "</div>" +
      '<nav class="edu-subnav" aria-label="Education sections">' +
        SECTIONS.map(function (s) {
          return '<button type="button" data-action="section" data-section="' + s.id + '"' + (s.id === activeSection ? ' class="active"' : "") + ">" + esc(s.label) + "</button>";
        }).join("") +
      "</nav>" +
      SECTIONS.map(function (s) {
        return '<section class="edu-section' + (s.id === activeSection ? " active" : "") + '" id="edu-' + s.id + '"></section>';
      }).join("");
  }

  function renderAll() {
    renderOverview();
    renderTraining();
    renderLogbook();
    renderCourses();
    renderCertificates();
    renderNotes();
    renderResources();
  }

  function requirementStats() {
    let total = 0, done = 0;
    REQUIREMENT_GROUPS.forEach(function (g) {
      g.items.forEach(function (item) {
        total++;
        const r = state.requirements[item.id];
        if (r && DONE_STATUSES.indexOf(r.status) !== -1) done++;
      });
    });
    return { total: total, done: done };
  }

  function logCount(categoryId) {
    return state.log.filter(function (e) { return e.category === categoryId; }).length;
  }

  function progressBar(value, target) {
    const pct = target > 0 ? Math.min(100, Math.round((value / target) * 100)) : 0;
    return '<div class="edu-bar" role="progressbar" aria-valuemin="0" aria-valuemax="' + target + '" aria-valuenow="' + value + '"><span style="width:' + pct + '%"></span></div>';
  }

  function renderOverview() {
    const el = root.querySelector("#edu-overview");
    const stats = requirementStats();
    const milestones = state.milestones.slice().sort(function (a, b) { return String(a.date).localeCompare(String(b.date)); });
    const targeted = LOG_CATEGORIES.filter(function (c) { return c.target > 0; });

    el.innerHTML =
      '<div class="edu-grid">' +
        '<div class="edu-card"><h3>Key dates</h3>' +
          (milestones.length ? milestones.map(function (m) {
            const d = daysUntil(m.date);
            let pill = "";
            if (d !== null) {
              if (d < 0) pill = '<span class="edu-pill done">Done</span>';
              else if (d === 0) pill = '<span class="edu-pill soon">Today</span>';
              else pill = '<span class="edu-pill' + (d <= 30 ? " soon" : "") + '">' + d + " day" + (d === 1 ? "" : "s") + "</span>";
            }
            return '<div class="edu-row"><div><div class="edu-row-title">' + esc(m.label) + '</div><div class="edu-row-sub">' + esc(formatDate(m.date)) + "</div></div>" +
              '<div style="display:flex;gap:6px;align-items:center">' + pill + '<button class="edu-btn small danger" type="button" data-action="delete-milestone" data-id="' + esc(m.id) + '" aria-label="Delete date">×</button></div></div>';
          }).join("") : '<div class="edu-empty">No dates yet.</div>') +
          '<div class="edu-form edu-form-2"><input type="date" id="eduMilestoneDate"><input type="text" id="eduMilestoneLabel" placeholder="What is happening?"></div>' +
          '<button class="edu-btn primary" type="button" data-action="add-milestone">Add date</button>' +
        "</div>" +
        '<div class="edu-card"><h3>Fellowship progress</h3>' +
          '<div class="edu-stat"><div class="edu-stat-top"><span>Requirements complete</span><span>' + stats.done + " / " + stats.total + "</span></div>" + progressBar(stats.done, stats.total) + "</div>" +
          "<h4>Logbook targets</h4>" +
          targeted.map(function (c) {
            const n = logCount(c.id);
            return '<div class="edu-stat"><div class="edu-stat-top"><span>' + esc(c.label) + "</span><span>" + n + " / " + c.target + "</span></div>" + progressBar(n, c.target) + "</div>";
          }).join("") +
          '<p class="edu-muted">Targets reflect the ACRRM GP-placement routes for paediatrics, obstetrics and anaesthetics. Prior hospital terms may be recognised instead (RPL).</p>' +
        "</div>" +
        '<div class="edu-card"><h3>Quick add</h3>' +
          '<p class="edu-muted">Jump straight to the most common tasks.</p>' +
          '<button class="edu-btn" type="button" data-action="section" data-section="logbook">Log a case</button>' +
          '<button class="edu-btn" type="button" data-action="section" data-section="notes">Write a study note</button>' +
          '<button class="edu-btn" type="button" data-action="section" data-section="courses">Update courses</button>' +
          '<button class="edu-btn" type="button" data-action="section" data-section="training">Update ACRRM tracker</button>' +
          '<button class="edu-btn" type="button" data-action="section" data-section="resources">Clinical library: presentations &amp; procedures</button>' +
        "</div>" +
      "</div>";
  }

  function renderTraining() {
    const el = root.querySelector("#edu-training");
    const stats = requirementStats();
    el.innerHTML =
      '<div class="edu-card" style="margin-bottom:14px"><div class="edu-stat"><div class="edu-stat-top"><span>Overall</span><span>' + stats.done + " / " + stats.total + " complete</span></div>" + progressBar(stats.done, stats.total) + "</div>" +
      '<p class="edu-muted">Summarised from the ACRRM Training Handbook (Jan 2026). Always confirm details against the current handbook and with your training team.</p></div>' +
      '<div class="edu-grid">' +
      REQUIREMENT_GROUPS.map(function (g) {
        return '<div class="edu-card"><h3>' + esc(g.title) + "</h3>" +
          g.items.map(function (item) {
            const r = state.requirements[item.id] || {};
            return '<div class="edu-row"><div><div class="edu-row-title">' + esc(item.name) + '</div><div class="edu-row-sub">' + esc(item.detail) + "</div>" +
              '<input class="edu-note-input" type="text" placeholder="Notes (e.g. where/when, RPL evidence)" value="' + esc(r.note || "") + '" data-field="req-note" data-id="' + item.id + '"></div>' +
              '<select class="edu-status" data-field="req-status" data-id="' + item.id + '" aria-label="Status for ' + esc(item.name) + '">' + statusOptions(r.status || "Not started") + "</select></div>";
          }).join("") +
          "</div>";
      }).join("") +
      "</div>";
  }

  function renderLogbook() {
    const el = root.querySelector("#edu-logbook");
    const entries = state.log
      .filter(function (e) { return logFilter === "all" || e.category === logFilter; })
      .slice()
      .sort(function (a, b) { return String(b.date).localeCompare(String(a.date)) || String(b.created || "").localeCompare(String(a.created || "")); });

    el.innerHTML =
      '<div class="edu-warning"><strong>De-identified only.</strong> Do not enter names, dates of birth, addresses, Medicare or record numbers, or any detail that could identify a patient. Record age band, presentation and what you did or learned.</div>' +
      '<div class="edu-grid" style="margin-top:14px">' +
        '<div class="edu-card"><h3>Add entry</h3><div class="edu-form">' +
          '<div class="edu-form-2"><input type="date" id="eduLogDate" value="' + todayISO() + '" aria-label="Date">' +
          '<select id="eduLogCategory" aria-label="Category">' + LOG_CATEGORIES.map(function (c) { return '<option value="' + c.id + '">' + esc(c.label) + "</option>"; }).join("") + "</select></div>" +
          '<div class="edu-form-2"><input type="text" id="eduLogSetting" placeholder="Setting (e.g. Kalbarri GP, Health Centre ED)"><input type="text" id="eduLogSupervisor" placeholder="Supervisor (optional)"></div>' +
          '<textarea id="eduLogSummary" placeholder="e.g. 4yo, febrile illness, examined, safety-netted. Learning: ..."></textarea>' +
          '<button class="edu-btn primary" type="button" data-action="add-log">Add to logbook</button>' +
        "</div></div>" +
        '<div class="edu-card"><h3>Totals</h3>' +
          LOG_CATEGORIES.map(function (c) {
            const n = logCount(c.id);
            return c.target > 0
              ? '<div class="edu-stat"><div class="edu-stat-top"><span>' + esc(c.label) + "</span><span>" + n + " / " + c.target + "</span></div>" + progressBar(n, c.target) + "</div>"
              : '<div class="edu-stat-top"><span>' + esc(c.label) + "</span><span>" + n + "</span></div>";
          }).join("") +
          '<button class="edu-btn" type="button" data-action="export-log-csv">Export logbook (CSV)</button>' +
        "</div>" +
      "</div>" +
      '<div class="edu-card" style="margin-top:14px"><div class="edu-item-top"><h3>Entries (' + entries.length + ")</h3>" +
        '<select id="eduLogFilter" style="max-width:260px" aria-label="Filter entries"><option value="all">All categories</option>' +
        LOG_CATEGORIES.map(function (c) { return '<option value="' + c.id + '"' + (logFilter === c.id ? " selected" : "") + ">" + esc(c.label) + "</option>"; }).join("") +
        "</select></div>" +
        '<div class="edu-list">' +
        (entries.length ? entries.map(function (e) {
          return '<div class="edu-item"><div class="edu-item-top"><div><span class="edu-pill">' + esc(categoryLabel(e.category)) + '</span> <span class="edu-muted">' + esc(formatDate(e.date)) +
            (e.setting ? " · " + esc(e.setting) : "") + (e.supervisor ? " · Sup: " + esc(e.supervisor) : "") + "</span></div>" +
            '<button class="edu-btn small danger" type="button" data-action="delete-log" data-id="' + esc(e.id) + '" aria-label="Delete entry">×</button></div>' +
            '<div class="edu-item-body">' + esc(e.summary) + "</div></div>";
        }).join("") : '<div class="edu-empty">No entries yet.</div>') +
        "</div></div>";
  }

  function renderCourses() {
    const el = root.querySelector("#edu-courses");
    el.innerHTML =
      '<div class="edu-card"><h3>Courses</h3>' +
      '<p class="edu-muted">Track dates, costs and who is paying (practice, Rural Health West grant, PD allowance, self).</p>' +
      (state.courses.length ? state.courses.map(function (c) {
        return '<div class="edu-row"><div><div class="edu-row-title">' + esc(c.name) + "</div>" + (c.note ? '<div class="edu-row-sub">' + esc(c.note) + "</div>" : "") +
          '<div class="edu-form-2" style="margin-top:6px">' +
            '<input type="date" value="' + esc(c.date || "") + '" data-field="course-date" data-id="' + esc(c.id) + '" aria-label="Course date">' +
            '<input type="text" value="' + esc(c.cost || "") + '" placeholder="Cost ($)" data-field="course-cost" data-id="' + esc(c.id) + '" aria-label="Cost">' +
          "</div>" +
          '<input class="edu-note-input" type="text" value="' + esc(c.funding || "") + '" placeholder="Funding / reimbursement" data-field="course-funding" data-id="' + esc(c.id) + '"></div>' +
          '<div style="display:grid;gap:6px;justify-items:end"><select class="edu-status" data-field="course-status" data-id="' + esc(c.id) + '" aria-label="Status for ' + esc(c.name) + '">' + statusOptions(c.status || "Not started") + "</select>" +
          '<button class="edu-btn small" type="button" data-action="course-cert" data-id="' + esc(c.id) + '">Add certificate</button>' +
          '<button class="edu-btn small danger" type="button" data-action="delete-course" data-id="' + esc(c.id) + '">Remove</button></div></div>';
      }).join("") : '<div class="edu-empty">No courses yet.</div>') +
      '<div class="edu-form edu-form-2" style="margin-top:8px"><input type="text" id="eduCourseName" placeholder="Add a course (e.g. APLS, EMST)"><button class="edu-btn primary" type="button" data-action="add-course">Add course</button></div>' +
      "</div>";
  }

  // ---------- certificate file storage (IndexedDB) ----------
  let certDbPromise = null;
  function certDb() {
    if (certDbPromise) return certDbPromise;
    certDbPromise = new Promise(function (resolve, reject) {
      if (!window.indexedDB) { reject(new Error("IndexedDB unavailable")); return; }
      const req = window.indexedDB.open(CERT_DB, 1);
      req.onupgradeneeded = function () {
        if (!req.result.objectStoreNames.contains(CERT_STORE)) req.result.createObjectStore(CERT_STORE);
      };
      req.onsuccess = function () { resolve(req.result); };
      req.onerror = function () { reject(req.error); };
    });
    certDbPromise.catch(function () { certDbPromise = null; });
    return certDbPromise;
  }
  function certTx(mode, fn) {
    return certDb().then(function (db) {
      return new Promise(function (resolve, reject) {
        const tx = db.transaction(CERT_STORE, mode);
        const store = tx.objectStore(CERT_STORE);
        let result;
        Promise.resolve(fn(store)).then(function (r) { result = r; });
        tx.oncomplete = function () { resolve(result); };
        tx.onerror = function () { reject(tx.error); };
        tx.onabort = function () { reject(tx.error || new Error("Transaction aborted")); };
      });
    });
  }
  function certPutFiles(entries) { // entries: [{id, blob}]
    return certTx("readwrite", function (store) { entries.forEach(function (e) { store.put(e.blob, e.id); }); });
  }
  function certGetFile(id) {
    return certTx("readonly", function (store) {
      return new Promise(function (resolve) {
        const r = store.get(id);
        r.onsuccess = function () { resolve(r.result || null); };
        r.onerror = function () { resolve(null); };
      });
    });
  }
  function certDeleteFiles(ids) {
    if (!ids.length) return Promise.resolve();
    return certTx("readwrite", function (store) { ids.forEach(function (id) { store.delete(id); }); });
  }
  function formatBytes(n) {
    if (!n && n !== 0) return "";
    if (n < 1024) return n + " B";
    if (n < 1024 * 1024) return (n / 1024).toFixed(0) + " KB";
    return (n / (1024 * 1024)).toFixed(1) + " MB";
  }
  function fileIcon(name, type) {
    const ext = (String(name).split(".").pop() || "").toLowerCase();
    if (/^image\//.test(type) || ["png", "jpg", "jpeg", "heic", "heif", "gif", "webp", "bmp", "tif", "tiff"].indexOf(ext) !== -1) return "🖼";
    if (type === "application/pdf" || ext === "pdf") return "📄";
    return "📎";
  }

  function renderCertificates() {
    const el = root.querySelector("#edu-certificates");
    const courseNames = state.courses.map(function (c) { return c.name; }).filter(Boolean);
    el.innerHTML =
      '<div class="edu-grid">' +
        '<div class="edu-card"><h3>Build your CPD portfolio</h3>' +
          '<p class="edu-muted">Add learning activities, attach evidence and choose which records appear in a read-only visitor portfolio.</p>' +
          '<a class="edu-btn primary" href="/cpd-portfolio/manage" style="display:inline-flex;align-items:center;justify-content:center;text-decoration:none">Open portfolio builder →</a>' +
        "</div>" +
        '<div class="edu-card"><h3>Add a certificate</h3>' +
          '<div class="edu-form">' +
            '<label class="edu-label" for="eduCertName">Course name</label>' +
            '<input type="text" id="eduCertName" list="eduCertCourseList" placeholder="e.g. ALS2, APLS, EMST, REST" autocomplete="off">' +
            '<datalist id="eduCertCourseList">' + courseNames.map(function (n) { return '<option value="' + esc(n) + '"></option>'; }).join("") + "</datalist>" +
            '<div class="edu-form-2">' +
              '<div><label class="edu-label" for="eduCertDate">Date completed (optional)</label><input type="date" id="eduCertDate"></div>' +
              '<div><label class="edu-label" for="eduCertProvider">Provider (optional)</label><input type="text" id="eduCertProvider" placeholder="e.g. ALSA, ACRRM"></div>' +
            "</div>" +
            '<label class="edu-dropzone" id="eduCertDrop" for="eduCertFiles" tabindex="0">' +
              '<input type="file" id="eduCertFiles" multiple class="edu-visually-hidden">' +
              '<span class="edu-drop-icon" aria-hidden="true">⬆</span>' +
              "<strong>Drag &amp; drop files here</strong>" +
              '<span class="edu-muted">or <span class="edu-drop-link">browse</span> to choose. PDF, images (incl. HEIC), Word, any file type, up to 50 MB each.</span>' +
            "</label>" +
            '<div id="eduCertPending"></div>' +
            '<button class="edu-btn primary" type="button" data-action="save-cert">Save certificate</button>' +
            '<div class="edu-muted" id="eduCertMsg" role="status"></div>' +
          "</div>" +
          '<p class="edu-muted" id="eduCertStorageNote"></p>' +
        "</div>" +
        '<div class="edu-card"><h3>Saved certificates (' + certItems().length + ")</h3>" +
          '<div id="eduCertMigrate"></div>' +
          '<div id="eduCertList"></div>' +
        "</div>" +
      "</div>";
    renderCertPending();
    renderCertList();
  }

  function renderCertPending() {
    const el = root.querySelector("#eduCertPending");
    if (!el) return;
    el.innerHTML = pendingCertFiles.length
      ? '<div class="edu-file-list">' + pendingCertFiles.map(function (f, i) {
          return '<div class="edu-file"><span class="edu-file-name">' + fileIcon(f.name, f.type) + " " + esc(f.name) + '</span><span class="edu-muted">' + formatBytes(f.size) + "</span>" +
            '<button class="edu-btn small danger" type="button" data-action="cert-remove-pending" data-index="' + i + '" aria-label="Remove ' + esc(f.name) + '">×</button></div>';
        }).join("") + "</div>"
      : "";
  }

  function certItems() { return certMode === "server" ? serverCerts : state.certificates; }

  function renderCertStorageNote() {
    const note = root.querySelector("#eduCertStorageNote");
    if (note) {
      note.innerHTML = certMode === "server"
        ? "☁ Saved to your Vivid Medi account: available on any device you log in from."
        : certMode === "checking"
          ? "Checking storage…"
          : "Files are saved in this browser on this device. Use <strong>Export backup</strong> to keep a copy or move them to another device.";
    }
    const mig = root.querySelector("#eduCertMigrate");
    if (mig) {
      const local = state.certificates.length;
      mig.innerHTML = certMode === "server" && local
        ? '<div class="edu-migrate"><div><strong>' + local + " certificate" + (local === 1 ? " is" : "s are") + " saved only on this device.</strong>" +
          '<div class="edu-muted">Move ' + (local === 1 ? "it" : "them") + " to your account so you can see " + (local === 1 ? "it" : "them") + " everywhere.</div></div>" +
          '<button class="edu-btn primary small" type="button" data-action="cert-migrate">Move to my account</button></div>'
        : "";
    }
  }

  function renderCertList() {
    renderCertStorageNote();
    const el = root.querySelector("#eduCertList");
    if (!el) return;
    if (certMode === "checking") { el.innerHTML = '<div class="edu-empty">Loading…</div>'; return; }
    const items = certItems().slice().sort(function (a, b) {
      return String(b.date || b.created || "").localeCompare(String(a.date || a.created || ""));
    });
    el.innerHTML = items.length ? items.map(function (c) {
      const meta = [c.date ? formatDate(c.date) : "", c.provider || ""].filter(Boolean).join(" · ");
      return '<div class="edu-item">' +
        '<div class="edu-item-top"><div style="flex:1;min-width:0">' +
          '<input class="edu-cert-title" type="text" value="' + esc(c.name) + '" data-field="cert-name" data-id="' + esc(c.id) + '" aria-label="Course name">' +
          (meta ? '<div class="edu-row-sub">' + esc(meta) + "</div>" : "") +
        "</div>" +
        '<button class="edu-btn small danger" type="button" data-action="delete-cert" data-id="' + esc(c.id) + '" aria-label="Delete certificate">Delete</button></div>' +
        '<div class="edu-file-list">' + (c.files || []).map(function (f) {
          const canView = CERT_PREVIEW_TYPES.test(f.type || "");
          return '<div class="edu-file"><span class="edu-file-name">' + fileIcon(f.name, f.type) + " " + esc(f.name) + '</span><span class="edu-muted">' + formatBytes(f.size) + "</span>" +
            '<span class="edu-file-actions">' +
              (canView ? '<button class="edu-btn small" type="button" data-action="cert-open" data-id="' + esc(c.id) + '" data-file="' + esc(f.id) + '">View</button>' : "") +
              '<button class="edu-btn small" type="button" data-action="cert-download" data-id="' + esc(c.id) + '" data-file="' + esc(f.id) + '">Download</button>' +
              '<button class="edu-btn small danger" type="button" data-action="cert-delete-file" data-id="' + esc(c.id) + '" data-file="' + esc(f.id) + '" aria-label="Delete ' + esc(f.name) + '">×</button>' +
            "</span></div>";
        }).join("") + "</div>" +
        '<label class="edu-btn small edu-add-files">+ Add files<input type="file" multiple class="edu-visually-hidden" data-field="cert-add-files" data-id="' + esc(c.id) + '"></label>' +
      "</div>";
    }).join("") : '<div class="edu-empty">No certificates saved yet.</div>';
    const title = root.querySelector("#edu-certificates .edu-card:nth-child(2) h3");
    if (title) title.textContent = "Saved certificates (" + certItems().length + ")";
  }

  // ---------- certificate server API ----------
  function certApi(method, url, body) {
    const opts = { method: method, credentials: "same-origin", headers: { "X-Vivid-Edu": "1", "Accept": "application/json" } };
    if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
    return fetch(url, opts).then(function (res) {
      return res.json().catch(function () { return {}; }).then(function (data) {
        if (!res.ok || data.ok === false) {
          const err = new Error(res.status === 401 ? "Your login has expired. Log in again and retry." : (data.error || "Request failed (" + res.status + ")"));
          err.status = res.status;
          throw err;
        }
        return data;
      });
    });
  }
  function certUpload(certId, file, onProgress) {
    return new Promise(function (resolve, reject) {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", CERT_API + "/" + encodeURIComponent(certId) + "/files");
      xhr.setRequestHeader("X-Vivid-Edu", "1");
      xhr.withCredentials = true;
      xhr.upload.onprogress = function (e) { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total); };
      xhr.onload = function () {
        let data = {};
        try { data = JSON.parse(xhr.responseText); } catch (e) { /* ignore */ }
        if (xhr.status >= 200 && xhr.status < 300 && data.file) resolve(data.file);
        else reject(new Error(xhr.status === 401 ? "Your login has expired. Log in again and retry."
          : xhr.status === 413 ? file.name + " is too large." : (data.error || "Upload failed (" + xhr.status + ")")));
      };
      xhr.onerror = function () { reject(new Error("Upload failed: check your connection.")); };
      const form = new FormData();
      form.append("file", file, file.name);
      xhr.send(form);
    });
  }
  function certFileUrl(certId, fileId, asDownload) {
    return CERT_API + "/" + encodeURIComponent(certId) + "/files/" + encodeURIComponent(fileId) + (asDownload ? "?download=1" : "");
  }
  function refreshServerCerts() {
    return certApi("GET", CERT_API).then(function (data) {
      if (data.enabled) { certMode = "server"; serverCerts = Array.isArray(data.certificates) ? data.certificates : []; }
      else certMode = "local";
    }).catch(function () { certMode = "local"; }).then(function () { renderCertList(); });
  }
  // Uploads files one at a time (keeps each request under the server limit) with a progress message.
  function uploadAll(certId, files, label) {
    const metas = [];
    return files.reduce(function (p, file, i) {
      return p.then(function () {
        return certUpload(certId, file, function (frac) {
          certMessage((label || "Uploading") + " " + (i + 1) + " of " + files.length + " (" + Math.round(frac * 100) + "%)…");
        }).then(function (meta) { metas.push(meta); });
      });
    }, Promise.resolve()).then(function () { return metas; });
  }

  function certMessage(text) {
    const el = root.querySelector("#eduCertMsg");
    if (el) el.textContent = text || "";
  }

  function addPendingFiles(fileList) {
    const files = Array.prototype.slice.call(fileList || []);
    const skipped = [];
    files.forEach(function (f) {
      if (f.size > CERT_MAX_BYTES) { skipped.push(f.name); return; }
      if (!pendingCertFiles.some(function (p) { return p.name === f.name && p.size === f.size && p.lastModified === f.lastModified; })) pendingCertFiles.push(f);
    });
    renderCertPending();
    certMessage(skipped.length ? "Skipped (over 50 MB): " + skipped.join(", ") : "");
  }

  function fileMeta(f) {
    return { id: uid(), name: f.name || "certificate", type: f.type || "", size: f.size || 0 };
  }

  function storeFiles(files) {
    const metas = files.map(fileMeta);
    return certPutFiles(metas.map(function (m, i) { return { id: m.id, blob: files[i] }; })).then(function () {
      if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(function () {});
      return metas;
    });
  }

  function findCertFile(btn) {
    const c = certItems().find(function (x) { return x.id === btn.getAttribute("data-id"); });
    const f = c && (c.files || []).find(function (x) { return x.id === btn.getAttribute("data-file"); });
    return { cert: c, file: f };
  }

  function blobToDataUrl(blob) {
    return new Promise(function (resolve, reject) {
      const r = new FileReader();
      r.onload = function () { resolve(String(r.result)); };
      r.onerror = function () { reject(r.error); };
      r.readAsDataURL(blob);
    });
  }
  function dataUrlToBlob(dataUrl) {
    const m = /^data:([^;,]*)(;base64)?,(.*)$/.exec(dataUrl || "");
    if (!m) return null;
    const bin = m[2] ? atob(m[3]) : decodeURIComponent(m[3]);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Blob([bytes], { type: m[1] || "application/octet-stream" });
  }

  function renderNotes() {
    const el = root.querySelector("#edu-notes");
    const editing = editingNoteId ? state.notes.find(function (n) { return n.id === editingNoteId; }) : null;
    el.innerHTML =
      '<div class="edu-grid">' +
        '<div class="edu-card"><h3>' + (editing ? "Edit note" : "New study note") + '</h3><div class="edu-form">' +
          '<input type="text" id="eduNoteTopic" placeholder="Topic (e.g. Paediatric fever, MBS skin items)" value="' + esc(editing ? editing.topic : "") + '">' +
          '<input type="text" id="eduNoteTags" placeholder="Tags, comma separated (e.g. paeds, ED, billing)" value="' + esc(editing ? editing.tags : "") + '">' +
          '<textarea id="eduNoteBody" style="min-height:180px" placeholder="Key points, guideline references, pearls...">' + esc(editing ? editing.body : "") + "</textarea>" +
          '<div style="display:flex;gap:8px;flex-wrap:wrap"><button class="edu-btn primary" type="button" data-action="save-note">' + (editing ? "Save changes" : "Save note") + "</button>" +
          (editing ? '<button class="edu-btn" type="button" data-action="cancel-note">Cancel</button>' : "") + "</div>" +
        "</div></div>" +
        '<div class="edu-card"><h3 id="eduNotesHeading">Notes</h3>' +
          '<input type="search" id="eduNoteSearch" placeholder="Search notes" value="' + esc(noteSearch) + '">' +
          '<div class="edu-list" id="eduNotesList"></div>' +
        "</div>" +
      "</div>";
    renderNotesList();
  }

  function renderNotesList() {
    const list = root.querySelector("#eduNotesList");
    if (!list) return;
    const q = noteSearch.trim().toLowerCase();
    const notes = state.notes
      .filter(function (n) { return !q || ((n.topic || "") + " " + (n.tags || "") + " " + (n.body || "")).toLowerCase().indexOf(q) !== -1; })
      .slice()
      .sort(function (a, b) { return String(b.updated || "").localeCompare(String(a.updated || "")); });
    const heading = root.querySelector("#eduNotesHeading");
    if (heading) heading.textContent = "Notes (" + notes.length + ")";
    list.innerHTML = notes.length ? notes.map(function (n) {
      return '<div class="edu-item"><div class="edu-item-top"><div><div class="edu-row-title">' + esc(n.topic || "Untitled") + "</div>" +
        (n.tags ? '<div class="edu-muted">' + String(n.tags).split(",").map(function (t) { return t.trim(); }).filter(Boolean).map(function (t) { return '<span class="edu-pill">' + esc(t) + "</span>"; }).join(" ") + "</div>" : "") + "</div>" +
        '<div style="display:flex;gap:6px"><button class="edu-btn small" type="button" data-action="copy-note" data-id="' + esc(n.id) + '">Copy</button>' +
        '<button class="edu-btn small" type="button" data-action="edit-note" data-id="' + esc(n.id) + '">Edit</button>' +
        '<button class="edu-btn small danger" type="button" data-action="delete-note" data-id="' + esc(n.id) + '" aria-label="Delete note">×</button></div></div>' +
        '<div class="edu-item-body">' + esc(n.body) + "</div></div>";
    }).join("") : '<div class="edu-empty">' + (q ? "No matching notes." : "No notes yet.") + "</div>";
  }

  function renderResources() {
    const el = root.querySelector("#edu-resources");
    const groups = {};
    RESOURCES.forEach(function (r) { (groups[r.group] = groups[r.group] || []).push(r); });
    el.innerHTML =
      '<div id="eduPresLibrary" style="margin-bottom:14px"></div>' +
      '<div class="edu-grid">' +
      Object.keys(groups).map(function (g) {
        return '<div class="edu-card edu-links"><h3>' + esc(g) + "</h3>" +
          groups[g].map(function (r) { return '<a href="' + esc(r.url) + '" target="_blank" rel="noopener noreferrer">' + esc(r.title) + " ↗</a>"; }).join("") + "</div>";
      }).join("") +
      '<div class="edu-card edu-links"><h3>My links</h3>' +
        (state.links.length ? state.links.map(function (l) {
          return '<div class="edu-item-top"><a href="' + esc(l.url) + '" target="_blank" rel="noopener noreferrer">' + esc(l.title) + ' ↗</a><button class="edu-btn small danger" type="button" data-action="delete-link" data-id="' + esc(l.id) + '" aria-label="Delete link">×</button></div>';
        }).join("") : '<div class="edu-empty">Add courses, podcasts or guidelines you use.</div>') +
        '<div class="edu-form"><input type="text" id="eduLinkTitle" placeholder="Title"><input type="url" id="eduLinkUrl" placeholder="https://..."><button class="edu-btn primary" type="button" data-action="add-link">Add link</button></div>' +
      "</div></div>";
    renderPresLibrary();
  }

  // ---------- Clinical library: presentations + procedures ----------
  function procData() {
    const d = window.VIVID_PROCEDURES;
    return d && Array.isArray(d.items) ? d : null;
  }

  function sourceLinks(sources) {
    return (sources || []).map(function (s) {
      const url = s.url ? safeUrl(s.url) : null;
      return url ? '<li><a href="' + esc(url) + '" target="_blank" rel="noopener noreferrer">' + esc(s.title) + " ↗</a></li>" : "<li>" + esc(s.title) + "</li>";
    }).join("");
  }

  function bulletList(items, ordered) {
    const tag = ordered ? "ol" : "ul";
    return "<" + tag + ' class="edu-bullets">' + (items || []).map(function (t) { return "<li>" + esc(t) + "</li>"; }).join("") + "</" + tag + ">";
  }

  function section(title, items, cls, ordered) {
    if (!items || (Array.isArray(items) && !items.length)) return "";
    const body = Array.isArray(items) ? bulletList(items, ordered) : '<p class="edu-para" style="white-space:pre-wrap">' + esc(items) + "</p>";
    return '<section class="edu-pres-section' + (cls ? " " + cls : "") + '"><h4>' + esc(title) + "</h4>" + body + "</section>";
  }

  function renderPresLibrary() {
    const host = root.querySelector("#eduPresLibrary");
    if (!host) return;
    const data = presData();
    const procs = procData();
    if (!data) {
      host.innerHTML = '<div class="edu-card"><h3>Clinical library</h3><div class="edu-empty">The clinical library did not load.</div></div>';
      return;
    }
    if (libMode === "presentations" && presOpenId) { renderPresDetail(host, data); return; }
    if (libMode === "procedures" && procOpenId && procs) { renderProcDetail(host, procs); return; }
    const isPres = libMode === "presentations";
    const cats = isPres ? data.categories : (procs ? procs.categories : []);
    const currentCat = isPres ? presCategory : procCategory;
    host.innerHTML =
      '<div class="edu-card">' +
        '<div><h3>Clinical library</h3>' +
        '<p class="edu-muted" style="margin:4px 0 0">Teaching outlines with a Kalbarri/rural lens. Sources checked ' + esc(formatDate(data.reviewed)) + '. Confirm doses and thresholds against the linked source, eTG and WACHS policy before acting.</p></div>' +
        '<div class="edu-seg" role="tablist" aria-label="Library type">' +
          '<button type="button" role="tab" aria-selected="' + isPres + '" class="' + (isPres ? "active" : "") + '" data-action="lib-mode" data-mode="presentations">Presentations (' + data.items.length + ")</button>" +
          '<button type="button" role="tab" aria-selected="' + !isPres + '" class="' + (!isPres ? "active" : "") + '" data-action="lib-mode" data-mode="procedures">Procedures (' + (procs ? procs.items.length : 0) + ")</button>" +
        "</div>" +
        '<div style="margin:12px 0;display:flex;align-items:center;gap:10px;flex-wrap:wrap">' +
          '<button type="button" class="edu-btn primary" id="eduVeteransShortcut" aria-pressed="' + (isPres && currentCat === STUDYMATE_CATEGORY) + '" data-action="open-veterans">Veterans &amp; military health (' + data.items.filter(function (it) { return it.category === STUDYMATE_CATEGORY; }).length + ')</button>' +
          '<span class="edu-muted">Veteran GP presentations and imported StudyMate lessons</span></div>' +
        (isPres
          ? '<details class="edu-kalbarri"><summary>'  + esc(data.kalbarri.title) + "</summary>" + bulletList(data.kalbarri.points) +
            '<div class="edu-links"><h4>Sources</h4><ul class="edu-sources">' + sourceLinks(data.kalbarri.sources) + "</ul></div></details>"
          : (procs ? '<details class="edu-kalbarri"><summary>Before any procedure: consent, safety and local anaesthetic doses</summary>' + bulletList(procs.general) +
            '<div class="edu-links"><h4>Sources</h4><ul class="edu-sources">' + sourceLinks(procs.generalSources) + "</ul></div></details>" : "")) +
        '<div class="edu-form-2"><input type="search" id="eduPresSearch" placeholder="' + (isPres ? "Search presentations (e.g. chest pain, snake, croup)" : "Search procedures (e.g. knee, suture, fish hook)") + '" value="' + esc(presSearch) + '" aria-label="Search library">' +
        '<select id="eduPresCategory" aria-label="Filter by category"><option value="all">All categories</option>' +
          cats.map(function (c) { return '<option value="' + esc(c) + '"' + (currentCat === c ? " selected" : "") + ">" + esc(c) + "</option>"; }).join("") +
        "</select></div>" +
        (isPres ? '<div id="eduStudyMateTools" style="margin:12px 0">' +
          '<button type="button" class="edu-btn primary" data-action="import-studymate">Import StudyMate lesson</button>' +
          '<input type="file" id="eduStudyMateFile" data-studymate-destinations="1" accept=".json,application/json" hidden>' +
          '<p class="edu-muted" style="margin:6px 0 0">Add a GP lesson JSON to its selected category or linked clinical topic. Existing education records stay intact. Imports are AI drafts saved in this browser.</p>' +
          '<p id="eduStudyMateStatus" class="edu-muted" role="status"></p></div>' : "") +
        '<div class="edu-pres-grid" id="eduPresList"></div>' +
      "</div>";
    renderPresList();
  }

  function renderPresList() {
    const list = root.querySelector("#eduPresList");
    if (!list) return;
    const q = presSearch.trim().toLowerCase();
    const isPres = libMode === "presentations";
    const source = isPres ? presData() : procData();
    if (!source) { list.innerHTML = '<div class="edu-empty">Not available.</div>'; return; }
    const cat = isPres ? presCategory : procCategory;
    const shortcut = root.querySelector("#eduVeteransShortcut");
    if (shortcut) shortcut.setAttribute("aria-pressed", String(isPres && cat === STUDYMATE_CATEGORY));
    const importTools = root.querySelector("#eduStudyMateTools");
    if (importTools) importTools.hidden = false;
    const items = source.items.filter(function (it) {
      if (cat !== "all" && it.category !== cat) return false;
      if (!q) return true;
      return (it.title + " " + it.category + " " + (it.tags || []).join(" ") + " " + (it.overview || it.summary || "")).toLowerCase().indexOf(q) !== -1;
    }).slice().sort(function (a, b) { return a.title.localeCompare(b.title); });
    list.innerHTML = items.length ? items.map(function (it) {
      return '<button type="button" class="edu-pres-item" data-action="' + (isPres ? "open-pres" : "open-proc") + '" data-id="' + esc(it.id) + '">' +
        '<span class="edu-row-title">' + esc(it.title) + '</span><span class="edu-muted">' + esc(it.category) + (it.studyMate ? " · StudyMate AI draft" : "") +
        (lectureCount(isPres ? "presentations" : "procedures", it.id) ? ' · <span class="edu-has-video">▶ ' + lectureCount(isPres ? "presentations" : "procedures", it.id) + " video" + (lectureCount(isPres ? "presentations" : "procedures", it.id) > 1 ? "s" : "") + "</span>" : "") +
        "</span></button>";
    }).join("") : '<div class="edu-empty">Nothing matches.</div>';
  }

  function linkedStudyMateLessons(kind, id) {
    const lessons = state.studyMateLessons.filter(function (l) { return l.parent_kind === kind && l.parent_id === id; });
    if (!lessons.length) return "";
    return '<section class="edu-pres-section"><h4>StudyMate lessons (' + lessons.length + ')</h4>' +
      '<div class="edu-chips">' + lessons.map(function (l) {
        return '<button type="button" class="edu-chip" data-action="goto-pres" data-id="' + esc(l.id) + '">' + esc(l.title) + ' · AI draft →</button>';
      }).join("") + '</div></section>';
  }
  function linkedStudyMateParent(lesson) {
    if (!lesson) return "";
    const p = studyMateParent(lesson.parent_kind, lesson.parent_id);
    return p ? '<div class="edu-chips"><span class="edu-muted">Linked topic:</span><button type="button" class="edu-chip" data-action="' + (lesson.parent_kind === "procedures" ? "goto-proc" : "goto-pres") + '" data-id="' + esc(p.id) + '">' + esc(p.title) + ' →</button></div>' : "";
  }
  function procedureChips(ids) {
    const procs = procData();
    if (!procs || !ids || !ids.length) return "";
    const chips = ids.map(function (id) {
      const p = procs.items.find(function (x) { return x.id === id; });
      return p ? '<button type="button" class="edu-chip" data-action="goto-proc" data-id="' + esc(p.id) + '">' + esc(p.title) + " →</button>" : "";
    }).join("");
    return chips ? '<div class="edu-chips"><span class="edu-muted">Related procedures:</span>' + chips + "</div>" : "";
  }

  function relatedPresentations(procId) {
    const data = presData();
    if (!data) return "";
    const rel = data.items.filter(function (it) { return (it.procedures || []).indexOf(procId) !== -1; });
    return rel.length ? '<div class="edu-chips"><span class="edu-muted">Used in:</span>' + rel.map(function (it) {
      return '<button type="button" class="edu-chip" data-action="goto-pres" data-id="' + esc(it.id) + '">' + esc(it.title) + " →</button>";
    }).join("") + "</div>" : "";
  }

  // ---------- lecture videos (static/education-lectures.js) ----------
  const YT_ID = /^[A-Za-z0-9_-]{11}$/;
  function lectureList(kind, id) {
    const L = window.VIVID_LECTURES;
    const list = L && L[kind] && L[kind][id];
    return Array.isArray(list) ? list.filter(function (v) { return v && (YT_ID.test(v.id) || (v.src && MEDIA_NAME.test(v.src))); }) : [];
  }
  const MEDIA_NAME = /^[a-z0-9][a-z0-9-]{0,80}\.(mp4|jpg)$/;
  const MEDIA_BASE = "/api/education/media/";
  const VIDEO_RATES = [1, 1.5, 2, 2.5, 3];
  const RATE_KEY = "vivid_video_rate";
  function savedRate() {
    try { const r = parseFloat(localStorage.getItem(RATE_KEY)); return VIDEO_RATES.indexOf(r) >= 0 ? r : 1; } catch (e) { return 1; }
  }
  function rateLabel(r) { return String(r).replace(".5", "½") + "×"; }
  function localVideo(v, attrs, tools) {
    const rate = savedRate();
    const poster = v.poster && MEDIA_NAME.test(v.poster) ? ' poster="' + MEDIA_BASE + esc(v.poster) + '"' : "";
    return '<figure class="edu-video edu-video-local"' + (attrs || "") + ">" +
      '<video class="edu-local-video" controls preload="metadata" playsinline controlslist="nodownload" data-rate="' + rate + '"' + poster + '>' +
        '<source src="' + MEDIA_BASE + esc(v.src) + '" type="video/mp4">' +
      "</video>" +
      '<div class="edu-speed" role="group" aria-label="Playback speed"><span class="edu-muted">Speed</span>' +
        VIDEO_RATES.map(function (r) {
          return '<button type="button" class="edu-speed-btn' + (r === rate ? " is-on" : "") + '" data-action="video-speed" data-rate="' + r + '" aria-pressed="' + (r === rate) + '">' + rateLabel(r) + "</button>";
        }).join("") +
      "</div>" +
      '<figcaption><strong>' + esc(v.title) + "</strong>" +
        '<span class="edu-muted">' + esc(v.channel || "") + (v.duration ? " · " + esc(v.duration) : "") + "</span>" +
        (v.note ? '<span class="edu-video-note">' + esc(v.note) + "</span>" : "") +
      "</figcaption>" + (tools || "") + "</figure>";
  }
  function fmtTime(s) {
    s = Math.max(0, Math.floor(s || 0));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(sec).padStart(2, "0");
  }
  function closeBigVideo() {
    const fig = document.querySelector(".edu-video.is-big");
    if (fig) {
      fig.classList.remove("is-big");
      const b = fig.querySelector('[data-action="video-enlarge"]');
      if (b) { b.textContent = "⤢ Enlarge"; b.setAttribute("aria-pressed", "false"); }
    }
    const bd = document.getElementById("eduVideoBackdrop");
    if (bd) bd.remove();
    document.documentElement.classList.remove("edu-video-lock");
  }
  if (!window.__vividBigHook) {
    window.__vividBigHook = true;
    document.addEventListener("keydown", function (e) { if (e.key === "Escape" && document.querySelector(".edu-video.is-big")) closeBigVideo(); });
  }
  function applyRate(video) {
    const r = parseFloat(video.getAttribute("data-rate")) || 1;
    video.defaultPlaybackRate = r; video.playbackRate = r;
  }
  if (!window.__vividRateHook) {
    window.__vividRateHook = true;
    document.addEventListener("loadedmetadata", function (e) { if (e.target && e.target.classList && e.target.classList.contains("edu-local-video")) applyRate(e.target); }, true);
    document.addEventListener("play", function (e) { if (e.target && e.target.classList && e.target.classList.contains("edu-local-video")) applyRate(e.target); }, true);
  }
  function lectureCount(kind, id) { return lectureList(kind, id).length; }
  function videoKey(v) { return String(v.id || v.src || "").replace(/[^A-Za-z0-9_-]/g, "_"); }
  function draftKey(kind, id, v) { return "vivid_vnote_" + kind + "_" + id + "_" + videoKey(v); }
  function readDraft(key) { try { return localStorage.getItem(key) || ""; } catch (e) { return ""; } }
  function videoTools(kind, id, v) {
    const key = draftKey(kind, id, v);
    const draft = readDraft(key);
    return '<div class="edu-video-tools">' +
        '<button type="button" class="edu-btn small" data-action="video-enlarge" aria-pressed="false" title="Enlarge video">⤢ Enlarge</button>' +
        '<button type="button" class="edu-btn small" data-action="video-notes" aria-expanded="' + (draft ? "true" : "false") + '">✎ Notes' + (draft ? " •" : "") + "</button>" +
      "</div>" +
      '<div class="edu-vnotes"' + (draft ? "" : " hidden") + ">" +
        '<label class="edu-vnotes-label" for="vn_' + esc(key) + '">Notes on “' + esc(v.title) + '”</label>' +
        '<textarea id="vn_' + esc(key) + '" class="edu-vnotes-text" data-draft="' + esc(key) + '" rows="6" placeholder="Key points, doses, things to look up… (drafts save automatically)">' + esc(draft) + "</textarea>" +
        '<div class="edu-vnotes-actions">' +
          (v.src ? '<button type="button" class="edu-btn small" data-action="video-stamp" title="Insert the current video time">⏱ Time</button>' : "") +
          '<button type="button" class="edu-btn small primary" data-action="video-note-save">Save to study notes</button>' +
          '<span class="edu-muted edu-vnotes-status" aria-live="polite"></span>' +
        "</div>" +
      "</div>";
  }
  function lectureSection(kind, id) {
    const list = lectureList(kind, id);
    if (!list.length) return "";
    return '<section class="edu-lectures" aria-label="Lecture videos"><h4>Watch' + (list.length > 1 ? " · " + list.length + " videos" : "") + "</h4>" +
      '<div class="edu-video-grid">' + list.map(function (v, i) {
        const groupHead = v.group && (i === 0 || list[i - 1].group !== v.group) ? '<h5 class="edu-video-group">' + esc(v.group) + "</h5>" : "";
        return groupHead + videoFigure(kind, id, v);
      }).join("") + "</div></section>";
  }
  function videoFigure(kind, id, v) {
        const attrs = ' data-kind="' + esc(kind) + '" data-item="' + esc(id) + '" data-vkey="' + esc(videoKey(v)) + '" data-vtitle="' + esc(v.title) + '"';
        if (v.src) return localVideo(v, attrs, videoTools(kind, id, v));
        return '<figure class="edu-video"' + attrs + ">" +
          '<button type="button" class="edu-video-frame" data-action="play-video" data-vid="' + esc(v.id) + '" data-title="' + esc(v.title) + '" aria-label="Play: ' + esc(v.title) + '">' +
            '<span class="edu-thumb" style="background-image:url(https://i.ytimg.com/vi/' + esc(v.id) + '/hqdefault.jpg)"></span>' +
            '<span class="edu-play" aria-hidden="true"><svg viewBox="0 0 24 24" width="22" height="22"><path d="M8 5l12 7-12 7z" fill="currentColor"/></svg></span>' +
          "</button>" +
          '<figcaption><strong>' + esc(v.title) + '</strong><span class="edu-muted">' + esc(v.channel || "") + "</span>" +
            (v.note ? '<span class="edu-video-note">' + esc(v.note) + "</span>" : "") +
            '<a href="https://www.youtube.com/watch?v=' + esc(v.id) + '" target="_blank" rel="noopener noreferrer">Open on YouTube ↗</a>' +
          "</figcaption>" + videoTools(kind, id, v) + "</figure>";
  }

  function renderPresDetail(host, data) {
    closeBigVideo();
    const it = data.items.find(function (x) { return x.id === presOpenId; });
    if (!it) { presOpenId = null; renderPresLibrary(); return; }
    host.innerHTML =
      '<div class="edu-card edu-pres-detail">' +
        '<div class="edu-item-top"><button class="edu-btn" type="button" data-action="close-pres">← All presentations</button>' +
        '<div style="display:flex;gap:8px;flex-wrap:wrap"><button class="edu-btn" type="button" data-action="pres-to-note" data-id="' + esc(it.id) + '">Save to study notes</button>' +
        (it.studyMate ? '<button class="edu-btn danger" type="button" data-action="delete-studymate" data-id="' + esc(it.id) + '">Remove imported lesson</button>' : "") +
        '<button class="edu-btn" type="button" data-action="print">Print</button></div></div>' +
        '<div><span class="edu-pill">' + esc(it.category) + '</span><h3 class="edu-detail-title">' + esc(it.title) + "</h3>" +
        '<p class="edu-lead">' + esc(it.overview) + "</p></div>" +
        (it.studyMate ? '<div class="edu-pres-section danger"><h4>StudyMate AI draft — not independently verified</h4><p class="edu-para">Generated ' + esc(it.studyMate.generated_on) + '. ' + (it.studyMate.source.input_truncated ? "Only part of the supplied source was processed. " : "Check the original publication. ") + 'Verify clinical claims, DVA/RPBS rules, doses and local escalation pathways before using this material. Educational use only.</p></div>' : "") +
        linkedStudyMateParent(it.studyMate) + linkedStudyMateLessons("presentations", it.id) +
        procedureChips(it.procedures) +
        lectureSection("presentations", it.id) +
        '<div class="edu-pres-sections">' +
          section("Pathophysiology", it.patho, "patho") +
          section("Key facts, scores & doses", it.keyFacts, "facts") +
          section("Approach / history", it.approach) +
          section("Examination", it.exam) +
          section("Investigations", it.investigations) +
          section("Management", it.management) +
          section("Red flags – don't miss", it.redFlags, "danger") +
          section("Clinical pearls", it.pearls, "pearls") +
          section("Veteran-specific considerations", it.veteranCare) +
          section("DVA / RPBS / referrals", it.dva) +
          section("Kalbarri / rural context", it.kalbarri, "local") +
          section("Follow-up and safety netting", it.followUp) +
          section("Illustrative consultation scenario", it.scenario) +
          section("Active recall: questions and answers", it.recall) +
          section("Points to verify before clinical use", it.verify, "danger") +
        "</div>" +
        section("Referral & retrieval – Kalbarri, including after hours", it.referral, "local referral") +
        '<div class="edu-links"><h4>Sources</h4><ul class="edu-sources">' + sourceLinks(it.sources) + "</ul></div>" +
        '<p class="edu-muted">Educational summary, not a protocol. Check doses, thresholds and local WACHS policy, and get senior/ETS advice for unwell patients.</p>' +
      "</div>";
    host.scrollIntoView({ block: "start", behavior: "smooth" });
  }

  function renderProcDetail(host, procs) {
    closeBigVideo();
    const p = procs.items.find(function (x) { return x.id === procOpenId; });
    if (!p) { procOpenId = null; renderPresLibrary(); return; }
    host.innerHTML =
      '<div class="edu-card edu-pres-detail">' +
        '<div class="edu-item-top"><button class="edu-btn" type="button" data-action="close-proc">← All procedures</button>' +
        '<div style="display:flex;gap:8px;flex-wrap:wrap"><button class="edu-btn" type="button" data-action="proc-to-note" data-id="' + esc(p.id) + '">Save to study notes</button>' +
        '<button class="edu-btn" type="button" data-action="log-proc" data-id="' + esc(p.id) + '">Log this procedure</button>' +
        '<button class="edu-btn" type="button" data-action="print">Print</button></div></div>' +
        '<div><span class="edu-pill">' + esc(p.category) + '</span><h3 class="edu-detail-title">' + esc(p.title) + "</h3>" +
        '<p class="edu-lead">' + esc(p.summary) + "</p></div>" +
        linkedStudyMateLessons("procedures", p.id) +
        relatedPresentations(p.id) +
        lectureSection("procedures", p.id) +
        '<div class="edu-pres-sections">' +
          section("Indications", p.indications) +
          section("Contraindications / when to refer", p.contraindications, "danger") +
          section("Equipment", p.equipment) +
        "</div>" +
        '<section class="edu-pres-section steps"><h4>Step by step</h4>' + bulletList(p.steps, true) + "</section>" +
        '<div class="edu-pres-sections">' +
          section("Aftercare & patient advice", p.aftercare, "local") +
          section("Pitfalls", p.pitfalls, "pearls") +
        "</div>" +
        '<div class="edu-links"><h4>Sources</h4><ul class="edu-sources">' + sourceLinks(p.sources) + "</ul></div>" +
        '<p class="edu-muted">Learn and perform procedures under appropriate supervision and within your credentialing. Check doses against product information or eTG.</p>' +
      "</div>";
    host.scrollIntoView({ block: "start", behavior: "smooth" });
  }

  function listText(title, items, ordered) {
    if (!items) return "";
    if (!Array.isArray(items)) return title + ":\n" + items;
    return title + ":\n" + items.map(function (t, i) { return (ordered ? (i + 1) + ". " : "- ") + t; }).join("\n");
  }

  function presentationAsText(it) {
    return [
      it.overview,
      listText("Pathophysiology", it.patho),
      listText("Key facts, scores & doses", it.keyFacts),
      listText("Approach / history", it.approach),
      listText("Examination", it.exam),
      listText("Investigations", it.investigations),
      listText("Management", it.management),
      listText("Red flags", it.redFlags),
      listText("Clinical pearls", it.pearls),
      listText("Veteran-specific considerations", it.veteranCare),
      listText("DVA / RPBS / referrals", it.dva),
      listText("Kalbarri / rural context", it.kalbarri),
      listText("Follow-up and safety netting", it.followUp),
      listText("Illustrative consultation scenario", it.scenario),
      listText("Active recall", it.recall),
      listText("Points to verify before clinical use", it.verify),
      listText("Referral & retrieval – Kalbarri", it.referral),
      listText("Sources", (it.sources || []).map(function (s) { return s.title + (s.url ? " – " + s.url : ""); }))
    ].filter(Boolean).join("\n\n");
  }

  function procedureAsText(p) {
    return [
      p.summary,
      listText("Indications", p.indications),
      listText("Contraindications", p.contraindications),
      listText("Equipment", p.equipment),
      listText("Steps", p.steps, true),
      listText("Aftercare", p.aftercare),
      listText("Pitfalls", p.pitfalls),
      listText("Sources", (p.sources || []).map(function (s) { return s.title + (s.url ? " – " + s.url : ""); }))
    ].filter(Boolean).join("\n\n");
  }

  // ---------- actions ----------
  function value(id) { const el = root.querySelector("#" + id); return el ? el.value.trim() : ""; }

  const actions = {
    "section": function (btn) {
      activeSection = btn.getAttribute("data-section");
      root.querySelectorAll(".edu-subnav button").forEach(function (b) { b.classList.toggle("active", b.getAttribute("data-section") === activeSection); });
      root.querySelectorAll(".edu-section").forEach(function (s) { s.classList.toggle("active", s.id === "edu-" + activeSection); });
    },
    "add-milestone": function () {
      const date = value("eduMilestoneDate"), label = value("eduMilestoneLabel");
      if (!date || !label) return alertInline("eduMilestoneLabel", "Add a date and a description.");
      state.milestones.push({ id: uid(), date: date, label: label });
      save(); renderOverview();
    },
    "delete-milestone": function (btn) {
      state.milestones = state.milestones.filter(function (m) { return m.id !== btn.getAttribute("data-id"); });
      save(); renderOverview();
    },
    "add-log": function () {
      const summary = value("eduLogSummary");
      if (!summary) return alertInline("eduLogSummary", "Add a short de-identified summary.");
      state.log.push({
        id: uid(), created: new Date().toISOString(),
        date: value("eduLogDate") || todayISO(), category: value("eduLogCategory") || "other",
        setting: value("eduLogSetting"), supervisor: value("eduLogSupervisor"), summary: summary
      });
      save(); renderLogbook(); renderOverview();
    },
    "delete-log": function (btn) {
      if (!window.confirm("Delete this logbook entry?")) return;
      state.log = state.log.filter(function (e) { return e.id !== btn.getAttribute("data-id"); });
      save(); renderLogbook(); renderOverview();
    },
    "export-log-csv": function () {
      const rows = [["Date", "Category", "Setting", "Supervisor", "Summary"]].concat(
        state.log.slice().sort(function (a, b) { return String(a.date).localeCompare(String(b.date)); })
          .map(function (e) { return [e.date, categoryLabel(e.category), e.setting || "", e.supervisor || "", e.summary || ""]; })
      );
      const csv = rows.map(function (r) {
        return r.map(function (c) {
          let s = String(c == null ? "" : c);
          if (/^[=+\-@]/.test(s)) s = "'" + s; // avoid spreadsheet formula injection
          return '"' + s.replace(/"/g, '""') + '"';
        }).join(",");
      }).join("\r\n");
      download("vivid-medi-logbook-" + todayISO() + ".csv", csv, "text/csv");
    },
    "add-course": function () {
      const name = value("eduCourseName");
      if (!name) return alertInline("eduCourseName", "Enter a course name.");
      state.courses.push({ id: uid(), name: name, note: "", status: "Planned", date: "", cost: "", funding: "" });
      save(); renderCourses();
    },
    "delete-course": function (btn) {
      if (!window.confirm("Remove this course?")) return;
      state.courses = state.courses.filter(function (c) { return c.id !== btn.getAttribute("data-id"); });
      save(); renderCourses();
    },
    "course-cert": function (btn) {
      const c = state.courses.find(function (x) { return x.id === btn.getAttribute("data-id"); });
      actions.section({ getAttribute: function () { return "certificates"; } });
      const name = root.querySelector("#eduCertName");
      if (name && c) { name.value = c.name; }
      const date = root.querySelector("#eduCertDate");
      if (date && c && c.date && !date.value) date.value = c.date;
      const drop = root.querySelector("#eduCertDrop"); if (drop) drop.focus();
    },
    "cert-remove-pending": function (btn) {
      pendingCertFiles.splice(Number(btn.getAttribute("data-index")), 1);
      renderCertPending();
    },
    "save-cert": function (btn) {
      const name = value("eduCertName");
      if (!name) return alertInline("eduCertName", "Type the name of the course.");
      if (!pendingCertFiles.length) { certMessage("Add at least one file (drag & drop or browse)."); return; }
      if (certBusy || certMode === "checking") return;
      btn.disabled = true; btn.textContent = "Saving…";
      const files = pendingCertFiles.slice();
      if (certMode === "server") {
        certBusy = true;
        let created = null;
        certApi("POST", CERT_API, { name: name, date: value("eduCertDate"), provider: value("eduCertProvider") })
          .then(function (data) { created = data.certificate; return uploadAll(created.id, files); })
          .then(function () {
            pendingCertFiles = [];
            return refreshServerCerts().then(function () { renderCertificates(); certMessage("Saved “" + name + "” to your account ✓"); });
          })
          .catch(function (e) {
            btn.disabled = false; btn.textContent = "Save certificate";
            // Keep the files that did not make it so they can be retried.
            refreshServerCerts();
            certMessage(e.message + (created ? " The certificate was created; add the missing files with “+ Add files”." : ""));
          })
          .then(function () { certBusy = false; });
        return;
      }
      storeFiles(files).then(function (metas) {
        state.certificates.push({
          id: uid(), name: name, date: value("eduCertDate"), provider: value("eduCertProvider"),
          files: metas, created: new Date().toISOString()
        });
        save();
        pendingCertFiles = [];
        renderCertificates();
        certMessage("Saved “" + name + "” ✓");
      }).catch(function (e) {
        btn.disabled = false; btn.textContent = "Save certificate";
        certMessage(e && e.name === "QuotaExceededError"
          ? "This browser is out of storage space. Delete old files or export a backup."
          : "Could not save files in this browser (private browsing can block storage).");
      });
    },
    "cert-open": function (btn) {
      const found = findCertFile(btn);
      if (!found.file) return;
      if (certMode === "server") { window.open(certFileUrl(found.cert.id, found.file.id, false), "_blank", "noopener"); return; }
      const win = window.open("", "_blank"); // open synchronously so popup blockers allow it
      certGetFile(found.file.id).then(function (blob) {
        if (!blob) { if (win) win.close(); window.alert("File not found in this browser. Import your backup to restore it."); return; }
        const typed = CERT_PREVIEW_TYPES.test(found.file.type) ? new Blob([blob], { type: found.file.type }) : blob;
        const url = URL.createObjectURL(typed);
        if (win) win.location.href = url; else window.location.assign(url);
        setTimeout(function () { URL.revokeObjectURL(url); }, 60000);
      });
    },
    "cert-download": function (btn) {
      const found = findCertFile(btn);
      if (!found.file) return;
      if (certMode === "server") {
        const link = document.createElement("a");
        link.href = certFileUrl(found.cert.id, found.file.id, true);
        link.download = found.file.name;
        document.body.appendChild(link); link.click(); link.remove();
        return;
      }
      certGetFile(found.file.id).then(function (blob) {
        if (!blob) { window.alert("File not found in this browser. Import your backup to restore it."); return; }
        const a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([blob], { type: "application/octet-stream" }));
        a.download = found.file.name;
        document.body.appendChild(a); a.click();
        setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 0);
      });
    },
    "cert-delete-file": function (btn) {
      const found = findCertFile(btn);
      if (!found.file || !window.confirm("Delete " + found.file.name + "?")) return;
      if (certMode === "server") {
        certApi("DELETE", certFileUrl(found.cert.id, found.file.id, false))
          .then(refreshServerCerts).catch(function (e) { window.alert(e.message); });
        return;
      }
      found.cert.files = found.cert.files.filter(function (f) { return f.id !== found.file.id; });
      save(); renderCertList();
      certDeleteFiles([found.file.id]).catch(function () {});
    },
    "delete-cert": function (btn) {
      const c = certItems().find(function (x) { return x.id === btn.getAttribute("data-id"); });
      if (!c || !window.confirm("Delete the certificate “" + c.name + "” and its files?")) return;
      if (certMode === "server") {
        certApi("DELETE", CERT_API + "/" + encodeURIComponent(c.id))
          .then(refreshServerCerts).catch(function (e) { window.alert(e.message); });
        return;
      }
      state.certificates = state.certificates.filter(function (x) { return x !== c; });
      save(); renderCertList();
      certDeleteFiles((c.files || []).map(function (f) { return f.id; })).catch(function () {});
    },
    "cert-migrate": function (btn) {
      if (certMode !== "server" || certBusy || !state.certificates.length) return;
      certBusy = true;
      btn.disabled = true; btn.textContent = "Moving…";
      const local = state.certificates.slice();
      local.reduce(function (p, c, idx) {
        return p.then(function () {
          return Promise.all((c.files || []).map(function (f) {
            return certGetFile(f.id).then(function (blob) {
              return blob ? new File([blob], f.name, { type: f.type || blob.type || "" }) : null;
            });
          })).then(function (files) {
            files = files.filter(Boolean);
            return certApi("POST", CERT_API, { name: c.name, date: c.date || "", provider: c.provider || "" })
              .then(function (data) { return uploadAll(data.certificate.id, files, "Moving “" + c.name + "” (" + (idx + 1) + "/" + local.length + "): file"); })
              .then(function () {
                // Only remove the local copy once the server has everything.
                state.certificates = state.certificates.filter(function (x) { return x.id !== c.id; });
                save();
                return certDeleteFiles((c.files || []).map(function (f) { return f.id; })).catch(function () {});
              });
          });
        });
      }, Promise.resolve()).then(function () {
        certMessage("Moved to your account ✓");
      }).catch(function (e) {
        certMessage(e.message + " Anything not moved is still saved on this device.");
      }).then(function () {
        certBusy = false;
        return refreshServerCerts();
      });
    },
    "save-note": function () {
      const topic = value("eduNoteTopic"), tags = value("eduNoteTags"), body = value("eduNoteBody");
      if (!topic && !body) return alertInline("eduNoteBody", "Add a topic or some notes.");
      const now = new Date().toISOString();
      const existing = editingNoteId && state.notes.find(function (n) { return n.id === editingNoteId; });
      if (existing) { existing.topic = topic; existing.tags = tags; existing.body = body; existing.updated = now; }
      else state.notes.push({ id: uid(), topic: topic, tags: tags, body: body, created: now, updated: now });
      editingNoteId = null;
      save(); renderNotes();
    },
    "cancel-note": function () { editingNoteId = null; renderNotes(); },
    "edit-note": function (btn) { editingNoteId = btn.getAttribute("data-id"); renderNotes(); const t = root.querySelector("#eduNoteTopic"); if (t) t.focus(); },
    "delete-note": function (btn) {
      if (!window.confirm("Delete this note?")) return;
      state.notes = state.notes.filter(function (n) { return n.id !== btn.getAttribute("data-id"); });
      const wasEditing = editingNoteId === btn.getAttribute("data-id");
      if (wasEditing) editingNoteId = null;
      save();
      if (wasEditing) renderNotes(); else renderNotesList();
    },
    "copy-note": function (btn) {
      const n = state.notes.find(function (x) { return x.id === btn.getAttribute("data-id"); });
      if (n && navigator.clipboard) navigator.clipboard.writeText((n.topic ? n.topic + "\n\n" : "") + n.body).catch(function () {});
    },
    "add-link": function () {
      const title = value("eduLinkTitle"), url = safeUrl(value("eduLinkUrl"));
      if (!url) return alertInline("eduLinkUrl", "Enter a full web address starting with https://");
      state.links.push({ id: uid(), title: title || url, url: url });
      save(); renderResources();
    },
    "delete-link": function (btn) {
      state.links = state.links.filter(function (l) { return l.id !== btn.getAttribute("data-id"); });
      save(); renderResources();
    },
    "video-enlarge": function (btn) {
      const fig = btn.closest(".edu-video");
      if (!fig) return;
      if (fig.classList.contains("is-big")) { closeBigVideo(); return; }
      closeBigVideo();
      const bd = document.createElement("div");
      bd.id = "eduVideoBackdrop"; bd.className = "edu-video-backdrop";
      bd.addEventListener("click", closeBigVideo);
      document.body.appendChild(bd);
      fig.classList.add("is-big");
      document.documentElement.classList.add("edu-video-lock");
      btn.textContent = "✕ Close"; btn.setAttribute("aria-pressed", "true");
    },
    "video-notes": function (btn) {
      const fig = btn.closest(".edu-video");
      const panel = fig && fig.querySelector(".edu-vnotes");
      if (!panel) return;
      const open = panel.hasAttribute("hidden");
      if (open) panel.removeAttribute("hidden"); else panel.setAttribute("hidden", "");
      fig.classList.toggle("notes-open", open);
      btn.setAttribute("aria-expanded", String(open));
      if (open) { const ta = panel.querySelector("textarea"); if (ta) ta.focus(); }
    },
    "video-stamp": function (btn) {
      const fig = btn.closest(".edu-video");
      const video = fig && fig.querySelector("video");
      const ta = fig && fig.querySelector(".edu-vnotes-text");
      if (!video || !ta) return;
      const stamp = "[" + fmtTime(video.currentTime) + "] ";
      const pos = ta.selectionStart != null ? ta.selectionStart : ta.value.length;
      const before = ta.value.slice(0, pos), after = ta.value.slice(pos);
      const lead = before && !/\n$/.test(before) ? "\n" : "";
      ta.value = before + lead + stamp + after;
      ta.focus();
      const caret = (before + lead + stamp).length;
      ta.setSelectionRange(caret, caret);
      try { localStorage.setItem(ta.getAttribute("data-draft"), ta.value); } catch (e) { /* storage unavailable */ }
    },
    "video-note-save": function (btn) {
      const fig = btn.closest(".edu-video");
      const ta = fig && fig.querySelector(".edu-vnotes-text");
      const status = fig && fig.querySelector(".edu-vnotes-status");
      if (!ta) return;
      const text = ta.value.trim();
      if (!text) { if (status) status.textContent = "Write something first."; ta.focus(); return; }
      const kind = fig.getAttribute("data-kind"), itemId = fig.getAttribute("data-item");
      const source = kind + ":" + itemId;
      const data = kind === "procedures" ? procData() : presData();
      const it = data && data.items.find(function (x) { return x.id === itemId; });
      const title = it ? it.title : itemId;
      const now = new Date();
      const iso = now.toISOString();
      const entry = "▶ " + (fig.getAttribute("data-vtitle") || "Lecture") + " — " + now.toLocaleDateString() + "\n" + text;
      let note = state.notes.find(function (n) { return n.source === source; });
      if (note) {
        note.body = (note.body ? note.body.replace(/\s+$/, "") + "\n\n" : "") + entry;
        note.updated = iso;
      } else {
        note = { id: uid(), topic: title + " – lecture notes", tags: "lecture notes, " + (kind === "procedures" ? "procedure" : "presentation") + (it && it.category ? ", " + it.category : ""), body: entry, source: source, created: iso, updated: iso };
        state.notes.push(note);
      }
      save(); renderNotes();
      ta.value = "";
      try { localStorage.removeItem(ta.getAttribute("data-draft")); } catch (e) { /* storage unavailable */ }
      const nb = fig.querySelector('[data-action="video-notes"]'); if (nb) nb.textContent = "✎ Notes";
      if (status) status.textContent = "Saved to study notes under “" + note.topic + "” ✓";
    },
    "video-speed": function (btn) {
      const r = parseFloat(btn.getAttribute("data-rate"));
      if (VIDEO_RATES.indexOf(r) < 0) return;
      const fig = btn.closest(".edu-video-local");
      const video = fig && fig.querySelector("video");
      if (video) { video.setAttribute("data-rate", String(r)); applyRate(video); }
      fig.querySelectorAll(".edu-speed-btn").forEach(function (b) {
        const on = parseFloat(b.getAttribute("data-rate")) === r;
        b.classList.toggle("is-on", on); b.setAttribute("aria-pressed", String(on));
      });
      try { localStorage.setItem(RATE_KEY, String(r)); } catch (e) { /* storage unavailable */ }
    },
    "play-video": function (btn) {
      const vid = btn.getAttribute("data-vid");
      if (!YT_ID.test(vid || "")) return;
      const frame = document.createElement("iframe");
      frame.className = "edu-video-iframe";
      frame.src = "https://www.youtube-nocookie.com/embed/" + vid + "?autoplay=1&rel=0&modestbranding=1&playsinline=1";
      frame.title = btn.getAttribute("data-title") || "Lecture video";
      frame.allow = "accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; fullscreen";
      frame.allowFullscreen = true;
      frame.referrerPolicy = "strict-origin-when-cross-origin";
      frame.loading = "lazy";
      btn.replaceWith(frame);
    },
    "open-veterans": function () {
      libMode = "presentations"; presCategory = STUDYMATE_CATEGORY; presSearch = "";
      presOpenId = null; procOpenId = null; renderPresLibrary();
    },
    "import-studymate": function () {
      const input = root.querySelector("#eduStudyMateFile");
      if (input) input.click();
    },
    "delete-studymate": function (btn) { deleteStudyMate(btn.getAttribute("data-id")); },
    "open-pres": function (btn) { presOpenId = btn.getAttribute("data-id"); renderPresLibrary(); },
    "close-pres": function () {
      presOpenId = null; renderPresLibrary();
      const box = root.querySelector("#eduPresSearch"); if (box) box.focus();
    },
    "open-proc": function (btn) { procOpenId = btn.getAttribute("data-id"); renderPresLibrary(); },
    "close-proc": function () {
      procOpenId = null; renderPresLibrary();
      const box = root.querySelector("#eduPresSearch"); if (box) box.focus();
    },
    "lib-mode": function (btn) {
      libMode = btn.getAttribute("data-mode") === "procedures" ? "procedures" : "presentations";
      presSearch = "";
      presOpenId = null;
      procOpenId = null;
      renderPresLibrary();
    },
    "goto-proc": function (btn) { libMode = "procedures"; procOpenId = btn.getAttribute("data-id"); renderPresLibrary(); },
    "goto-pres": function (btn) { libMode = "presentations"; presOpenId = btn.getAttribute("data-id"); renderPresLibrary(); },
    "pres-to-note": function (btn) {
      const data = presData();
      const it = data && data.items.find(function (x) { return x.id === btn.getAttribute("data-id"); });
      if (!it) return;
      const now = new Date().toISOString();
      state.notes.push({ id: uid(), topic: it.title, tags: "presentation, " + it.category, body: presentationAsText(it), created: now, updated: now });
      save(); renderNotes();
      btn.textContent = "Saved to study notes ✓";
      btn.disabled = true;
    },
    "proc-to-note": function (btn) {
      const procs = procData();
      const p = procs && procs.items.find(function (x) { return x.id === btn.getAttribute("data-id"); });
      if (!p) return;
      const now = new Date().toISOString();
      state.notes.push({ id: uid(), topic: p.title, tags: "procedure, " + p.category, body: procedureAsText(p), created: now, updated: now });
      save(); renderNotes();
      btn.textContent = "Saved to study notes ✓";
      btn.disabled = true;
    },
    "log-proc": function (btn) {
      const procs = procData();
      const p = procs && procs.items.find(function (x) { return x.id === btn.getAttribute("data-id"); });
      if (!p) return;
      const skin = ["excision", "punch-biopsy", "shave-biopsy", "cryotherapy"].indexOf(p.id) !== -1;
      actions.section({ getAttribute: function () { return "logbook"; } });
      const cat = root.querySelector("#eduLogCategory"); if (cat) cat.value = skin ? "skin" : "procedure";
      const sum = root.querySelector("#eduLogSummary");
      if (sum) { sum.value = p.title + ": "; sum.focus(); }
    },
    "export-json": function (btn) {
      const fileMetas = [];
      state.certificates.forEach(function (c) { (c.files || []).forEach(function (f) { fileMetas.push(f); }); });
      if (!fileMetas.length) {
        download("vivid-medi-education-" + todayISO() + ".json", JSON.stringify(state, null, 2), "application/json");
        return;
      }
      const label = btn.textContent; btn.disabled = true; btn.textContent = "Preparing…";
      const files = {};
      Promise.all(fileMetas.map(function (f) {
        return certGetFile(f.id).then(function (blob) {
          return blob ? blobToDataUrl(blob).then(function (d) { files[f.id] = d; }) : null;
        });
      })).then(function () {
        const out = Object.assign({}, state, { certificateFiles: files });
        download("vivid-medi-education-" + todayISO() + ".json", JSON.stringify(out), "application/json");
      }).catch(function () {
        window.alert("Could not read certificate files; exporting without them.");
        download("vivid-medi-education-" + todayISO() + ".json", JSON.stringify(state, null, 2), "application/json");
      }).then(function () { btn.disabled = false; btn.textContent = label; });
    },
    "import-json": function () {
      const input = root.querySelector("#eduImportFile");
      if (input) input.click();
    },
    "print": function () { window.print(); }
  };

  function alertInline(inputId, message) {
    const el = root.querySelector("#" + inputId);
    if (el) { el.setCustomValidity(message); el.reportValidity(); setTimeout(function () { el.setCustomValidity(""); }, 2500); }
  }

  function onClick(event) {
    const btn = event.target.closest("[data-action]");
    if (!btn || !root.contains(btn)) return;
    const fn = actions[btn.getAttribute("data-action")];
    if (fn) fn(btn);
  }

  function onChange(event) {
    const el = event.target;
    if (el.id === "eduLogFilter") { logFilter = el.value; renderLogbook(); return; }
    if (el.id === "eduPresCategory") { if (libMode === "procedures") procCategory = el.value; else presCategory = el.value; renderPresList(); return; }
    if (el.id === "eduStudyMateFile") { importStudyMateFile(el); return; }
    if (el.id === "eduImportFile") { importFile(el); return; }
    if (el.id === "eduCertFiles") { addPendingFiles(el.files); el.value = ""; return; }
    const field = el.getAttribute("data-field");
    if (!field) return;
    const id = el.getAttribute("data-id");
    if (field === "req-status" || field === "req-note") {
      const r = state.requirements[id] || (state.requirements[id] = { status: "Not started", note: "" });
      if (field === "req-status") r.status = el.value; else r.note = el.value;
      save();
      if (field === "req-status") { renderOverview(); renderTraining(); }
      return;
    }
    if (field === "cert-name" && certMode === "server") {
      const cert = serverCerts.find(function (c) { return c.id === id; });
      if (!cert) return;
      if (!el.value.trim()) { el.value = cert.name; return; }
      certApi("PATCH", CERT_API + "/" + encodeURIComponent(id), { name: el.value.trim() })
        .then(function (data) { cert.name = data.certificate.name; })
        .catch(function (e) { el.value = cert.name; window.alert(e.message); });
      return;
    }
    if (field === "cert-add-files" && certMode === "server") {
      const files = Array.prototype.slice.call(el.files || []).filter(function (f) { return f.size <= CERT_MAX_BYTES; });
      el.value = "";
      if (!files.length || certBusy) return;
      certBusy = true;
      uploadAll(id, files).then(function () { certMessage("Files added ✓"); })
        .catch(function (e) { certMessage(e.message); })
        .then(function () { certBusy = false; return refreshServerCerts(); });
      return;
    }
    if (field === "cert-name") {
      const cert = state.certificates.find(function (c) { return c.id === id; });
      if (cert && el.value.trim()) { cert.name = el.value.trim(); save(); }
      else if (cert) el.value = cert.name;
      return;
    }
    if (field === "cert-add-files") {
      const cert = state.certificates.find(function (c) { return c.id === id; });
      const files = Array.prototype.slice.call(el.files || []).filter(function (f) { return f.size <= CERT_MAX_BYTES; });
      el.value = "";
      if (!cert || !files.length) return;
      storeFiles(files).then(function (metas) {
        cert.files = (cert.files || []).concat(metas);
        save(); renderCertList();
      }).catch(function () { window.alert("Could not save files in this browser."); });
      return;
    }
    const course = state.courses.find(function (c) { return c.id === id; });
    if (!course) return;
    if (field === "course-status") course.status = el.value;
    if (field === "course-date") course.date = el.value;
    if (field === "course-cost") course.cost = el.value;
    if (field === "course-funding") course.funding = el.value;
    save();
  }

  function onInput(event) {
    if (event.target.classList && event.target.classList.contains("edu-vnotes-text")) {
      const ta = event.target;
      try { if (ta.value) localStorage.setItem(ta.getAttribute("data-draft"), ta.value); else localStorage.removeItem(ta.getAttribute("data-draft")); } catch (e) { /* storage unavailable */ }
      const st = ta.closest(".edu-vnotes").querySelector(".edu-vnotes-status"); if (st) st.textContent = ta.value ? "Draft saved" : "";
      return;
    }
    if (event.target.id === "eduNoteSearch") {
      noteSearch = event.target.value;
      renderNotesList();
    }
    if (event.target.id === "eduPresSearch") {
      presSearch = event.target.value;
      renderPresList();
    }
  }

  function importFile(input) {
    const file = input.files && input.files[0];
    input.value = "";
    if (!file) return;
    if (file.size > 500 * 1024 * 1024) { window.alert("That file is too large to be an Education backup."); return; }
    const reader = new FileReader();
    reader.onload = function () {
      try {
        const data = JSON.parse(String(reader.result));
        if (!data || typeof data !== "object" || !("requirements" in data || "log" in data || "notes" in data)) throw new Error("not a backup");
        if (!window.confirm("Replace your current Education data with this backup?")) return;
        const incoming = data.certificateFiles && typeof data.certificateFiles === "object" ? data.certificateFiles : {};
        const next = normalise(data);
        const entries = [];
        next.certificates.forEach(function (c) {
          (c.files || []).forEach(function (f) {
            const blob = typeof incoming[f.id] === "string" ? dataUrlToBlob(incoming[f.id]) : null;
            if (blob) entries.push({ id: f.id, blob: blob });
          });
        });
        const done = function () { state = next; save(); renderAll(); };
        if (entries.length) certPutFiles(entries).then(done).catch(function () {
          window.alert("Restored your data, but certificate files could not be saved in this browser.");
          done();
        });
        else done();
      } catch (e) {
        window.alert("Could not read that file. Choose a backup exported from the Education tab.");
      }
    };
    reader.readAsText(file);
  }

  function init() {
    root = document.getElementById("education-tab");
    if (!root || root.getAttribute("data-edu-ready") === "1") return;
    root.setAttribute("data-edu-ready", "1");
    state = load();
    renderShell();
    renderAll();
    refreshServerCerts();
    root.addEventListener("click", onClick);
    root.addEventListener("change", onChange);
    root.addEventListener("input", onInput);
    root.addEventListener("dragover", onDragOver);
    root.addEventListener("dragleave", onDragLeave);
    root.addEventListener("drop", onDrop);
    root.addEventListener("keydown", function (e) {
      if (e.target.id === "eduCertDrop" && (e.key === "Enter" || e.key === " ")) {
        e.preventDefault();
        const input = root.querySelector("#eduCertFiles"); if (input) input.click();
      }
    });
  }

  function dropZoneFor(event) { return event.target.closest && event.target.closest("#eduCertDrop"); }
  function onDragOver(event) {
    const zone = dropZoneFor(event);
    if (!zone) return;
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    zone.classList.add("dragging");
  }
  function onDragLeave(event) {
    const zone = dropZoneFor(event);
    if (zone && !zone.contains(event.relatedTarget)) zone.classList.remove("dragging");
  }
  function onDrop(event) {
    const zone = dropZoneFor(event);
    if (!zone) return;
    event.preventDefault();
    zone.classList.remove("dragging");
    if (event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files.length) addPendingFiles(event.dataTransfer.files);
  }

  window.VividEducation = { init: init };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
