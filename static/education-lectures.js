/*
 * Vivid Medi – Education: lecture videos embedded in presentations and procedures.
 * Each original video id was checked live against YouTube oEmbed (exists + embedding allowed) on 2026-11-30.
 * Kalbarri additions (2026-12-31) checked against listings only. Playback unverified.
 * Fields: id (YouTube video id), title, channel, note (why it's worth watching).
 * Optional group: shows the videos under sub-headings.
 * Self-hosted entries use src/poster (files in media/education/, served only to signed-in users) and duration.
 */
window.VIVID_LECTURES = {
  checked: "2026-12-01",
  presentations: {
    "t2dm": [
      {"id":"t-99Tat86es","title":"WA Aboriginal Eye Health Forum 2024 - Culturally safe, self-management diabetes education","channel":"Rural Health West","note":"Plan culturally safe diabetes education with patients and families."},
      {"id":"H7KHVoTQUww","title":"Type 2 diabetes prevention and remission","channel":"RACGP","note":"Prepare a conversation about realistic goals and ongoing monitoring."},
      {"id":"4lGdjwuS3vg","title":"Type 2 diabetes management and support","channel":"RACGP","note":"Plan a diabetes review after a gap in care and identify follow-up support."}
    ],
    "hypertension": [
      {"id":"lIcZWzth0xQ","title":"Pressure rising – controversies and updates in hypertension","channel":"Heart Foundation","note":"Review difficult blood pressure decisions at chronic care appointments."}
    ],
    "back-pain": [
      {"id":"ZfBL3FuYAss","title":"Launch of the Low Back Pain Clinical Care Standard","channel":"ACSQHC"},
      {"id":"wxghYttkwu0","title":"Balancing different approaches to treating low back pain","channel":"Australian Physiotherapy Association"},
      {"id":"Cv9vteCdVMo","title":"Back pain webinar","channel":"Musculoskeletal Health Australia","note":"Listen for ways to explain back pain and address questions about returning to activity."}
    ],
    "ear": [
      {"id":"j4Ieg_3zV5k","title":"Sound Scouts","channel":"Rural Health West","note":"Review a hearing screening tool for children."},
      {"id":"3SAxGejGVv4","title":"Primary care for otitis media in Aboriginal children","channel":"Rural Health West","note":"Identify barriers to follow-up and plan how hearing reviews will be tracked."}
    ],
    "uti": [
      {"id":"P-TGHXjYRN0","title":"Asymptomatic bacteriuria versus UTI in long-term care","channel":"Surrey-North Delta Division of Family Practice","note":"Review how symptoms affect interpretation of urine results in older adults."}
    ],
    "sore-throat": [
      {"id":"WfVzsDC-IGM","title":"What are acute rheumatic fever and rheumatic heart disease?","channel":"RHDGuidelines"},
      {"id":"bLHdwTtBb0w","title":"Primary prevention of acute rheumatic fever and RHD","channel":"RHDGuidelines","note":"Review risk assessment and follow-up for a sore throat in a high-risk patient."}
    ],
    "head-injury": [
      {"id":"ZEmPAhMMK9o","title":"Concussion in Sport Australia – Advice for Medical Practitioners","channel":"Australian Sports Commission"},
      {"id":"O5hQSCq6IM8","title":"Traumatic intracranial haemorrhage","channel":"Core EM","note":"Practise a retrieval call for deteriorating head trauma where CT is off site."}
    ],
    "heat": [
      {"id":"H30_SDeQYig","title":"Heat Stroke and Other Heat-Related Illness","channel":"EBMedicine"},
      {"id":"ZFjH6Zmo59A","title":"Exertional heat stroke","channel":"UConn","note":"Brief introduction for a collapse on a gorge walk. Pair with the cooling demonstration in Procedures."}
    ],
    "marine": [
      {"id":"19EPbtJyRds","title":"Recognising and treating marine envenomations","channel":"University of California Television","note":"Compare injury patterns."}
    ],
    "paeds-gastro": [
      {"id":"a4h1n-wZ7H0","title":"Rehydration in the paediatric ED","channel":"Emergency Medicine: Medical Education","note":"Plan reassessment and safety-netting for a child who lives a long drive from care."}
    ],
    "child-breathing": [
      {"id":"-JOwlWbBoyU","title":"High flow nasal cannula in bronchiolitis : Franz Babl at DFTB18","channel":"Don't Forget The Bubbles"},
      {"id":"HkJvs1WJBL4","title":"Bronchiolitis - Paediatric Emergencies 2024","channel":"Paediatric Emergencies"},
      {"id":"Efb_FPvlkG8","title":"Module 6: Upper Airway Obstruction","channel":"Stanford Center for Health Education"},
      {"id":"5NjnMwHLzdo","title":"Croup","channel":"OPENPediatrics","note":"Practise describing airway severity to a remote senior."}
    ],
    "veterans-general-practice": [
      {"id":"m2FXcTn5SVo","title":"Supporting Veteran Mental Health | Module 1 – Veteran Mental Health And Treatments That Work","channel":"Phoenix Australia"},
      {"id":"LPyxBfIcycI","title":"Managing Post Traumatic Stress Disorder in General Practice | With John Cooper and Penny Burns","channel":"Phoenix Australia"},
      {"id":"NKOCozwH7aQ","title":"Supporting Veteran Mental Health | Module 3 – Supporting Veteran And Families’ Mental Health","channel":"Phoenix Australia"},
      {"id":"efHozjYVTdo","title":"Veteran experience and transition","channel":"The Cove – Australian Army","note":"Consider how transition out of Defence shapes a first GP appointment."}
    ],
    // ---- General practice (Australian GP education; all checked via oEmbed 2026-12-01) ----
    "gp-chronic-care": [
      {"id":"N17pQDNDGZI","title":"Supporting your registrar to better manage patients with chronic pain","channel":"GP Supervision Australia","note":"Discuss a longitudinal pain management plan with your supervisor."},
      {"id":"Z1kCWBh8ftU","title":"Chronic Disease Management in General Practice","channel":"WA Primary Health Alliance","note":"Map responsibilities for chronic care reviews and recalls."},
      { id: "d8wTRngrzm0", title: "Billing strategies for the new MBS changes (2025)", channel: "HealthCert (Dr Simone Gonzo)", note: "How to use the new chronic condition and women's health item numbers in real consults." }
    ],
    "cvd-risk": [
      {"id":"thCQgraITwY","title":"Webinar | Lipid lowering landscape: New and emerging treatment approaches | Heart Foundation","channel":"Heart Foundation"},
      {"id":"1QW83BTdvfM","title":"Webinar I CVD risk redefined: Unveiling Australia’s new CVD risk guideline and calculator","channel":"Heart Foundation"},
      { id: "u3TSACaEXZc", title: "Mastering CVD risk assessment: essentials for general practice", channel: "North Western Melbourne PHN", note: "GP-focused walk-through of the 2023 guideline and how to run it with your practice team." },
      { id: "yocmmvCp-rc", title: "Prediction in practice: applying the new Aus CVD Risk Calculator", channel: "Heart Foundation", note: "Guideline authors on using the calculator and reclassifying factors." },
      { id: "xF4V0RoYGuk", title: "Australian CVD guidelines update", channel: "GP Academy", note: "Short exam-focused summary of the 2023 changes." }
    ],
    "heart-failure-gp": [
      {"id":"0H7fGGjZz2o","title":"Living With Heart Failure | Heart Help Live | Heart Foundation NZ","channel":"Heart Foundation NZ"},
      { id: "VUXCk6cQinM", title: "Diagnosis and management of heart failure for GPs", channel: "Heart Foundation (RACGP GP20)", note: "Diagnosis, the foundation drugs and titration in general practice." }
    ],
    "depression-anxiety": [
      {"id":"OpjDlAl_b6A","title":"Let's Unpack: Why is everyone so anxious, and is the news making it worse?","channel":"Black Dog Institute"},
      {"id":"FulCfRTtnug","title":"The Big 5 - Things You Can Do for Good Mental Health","channel":"WA Primary Health Alliance","note":"Use everyday examples to discuss mental wellbeing."},
      { id: "mJKb3HFbLhk", title: "Identifying and treating anxiety in general practice", channel: "North Western Melbourne PHN", note: "When to use therapy, when to add medication, and practical GP tools." },
      { id: "TtW5lrV4aqk", title: "Making informed decisions about antidepressants", channel: "Health Care Consumers ACT (GP Dr Caroline West)", note: "Patient-level talk on starting and stopping antidepressants; useful for how to explain it." }
    ],
    "contraception": [
      {"id":"QmkFP6zPaLs","title":"Training Rural GPs for better LARC Access","channel":"RACGP","note":"Explore practical barriers to rural long-acting contraception access."},
      { id: "GfiogCDY9a0", title: "Contraception: an update for GP supervisors", channel: "GP Supervision Australia", note: "Practical update on methods, eligibility and resources for teaching registrars." },
      { id: "J2noN2kN1O8", title: "Contraceptive implant insertion and removal (in under a minute)", channel: "GP Lyf Hacks (Dr David Lam)", note: "Quick technique refresher from an Australian GP." }
    ],
    "menopause": [
      {"id":"CBsc4oqwiDc","title":"Women’s Health Webinar Series: Menopause Update: Session One","channel":"Western Victoria PHN LEARN"},
      {"id":"VOgz8atuIeQ","title":"Ep 5 | Menopausal Hormone Therapy | How MHT is changing lives","channel":"Queensland Health"},
      {"id":"TB368Rqur3U","title":"Women’s Health 2025 Update Managing Menopause and Stress Urinary Incontinence","channel":"RACGP","note":"Review overlapping menopause and continence presentations."},
      { id: "g275utssMGo", title: "Starting, stopping and duration of menopause hormone therapy", channel: "North Western Melbourne PHN", note: "GP webinar on MHT decisions and common misunderstandings." },
      { id: "bUu-NipBLB8", title: "Menopause and musculoskeletal health", channel: "Musculoskeletal Health Australia (with Jean Hailes)", note: "Joint pain, bone health and exercise in menopause." }
    ],
    "antenatal-care": [
      {"id":"upt5lJjZ3Hw","title":"Obstetric Emergencies  in Prehospital and Retrieval Medicine - Chris Ironside","channel":"Sydney HEMS Education","note":"Rehearse a maternity emergency with a long transfer time."},
      {"id":"u6UPTaQ3oR4","title":"Updates in obstetrics and gynaecology","channel":"RACGP","note":"Broaden your approach to common obstetric and gynaecological presentations."},
      { id: "m2EtvOKItuo", title: "Routine antenatal care – GP shared care", channel: "Hunter New England & Central Coast PHN", note: "The GP's role from the first visit through shared care." },
      { id: "wpoS2zxVNC0", title: "Shared maternity care: endocrine and haematological conditions in pregnancy", channel: "North Western Melbourne PHN", note: "GDM, thyroid, anaemia and more in GP shared care." },
      { id: "JL-l-7tIthU", title: "Thyroid disease in pregnancy", channel: "Mater (sMater, Dr Jo Laurie)", note: "Practical advice for GPs in shared maternity care." }
    ],
    "child-health": [
      {"id":"9x1rYur1yBI","title":"Nurturing Futures: Ensuring Child Wellbeing and Safety","channel":"RACGP","note":"Recognise child wellbeing concerns during routine appointments."},
      { id: "oA0kStDM8xY", title: "WA immunisation schedule and updates", channel: "WA Primary Health Alliance", note: "The WA-specific schedule and recent changes: directly relevant to your practice." }
    ],
    "ckd": [
      {"id":"jfXUfTc5O5A","title":"World Kidney Day 2024 Handbook Launch Full Speeches","channel":"Kidney Health Australia"},
      {"id":"z-FrRG2pmwM","title":"Detecting, Diagnosing, and early management of Chronic Kidney Disease","channel":"WA Primary Health Alliance","note":"Review early kidney disease detection in WA general practice."},
      { id: "lKhBUJqgs_8", title: "Early detection and management of CKD – Part 1", channel: "Improvement Foundation (Dr Chris Bollen, Kidney Health Australia)", note: "Australian GP-led overview of finding and managing CKD early (31 min)." }
    ],
    "osteoporosis": [
      {"id":"BCkMQXDNCGs","title":"Fracture prevention and quality of life panel discussion","channel":"ANZHFR Training and Education"},
      {"id":"oZGBQ_TAUeg","title":"Osteoporosis Guidelines | GP Academy","channel":"GP Academy","note":"Revise fracture risk assessment for older adults."},
      { id: "-yry_sCO5uY", title: "Australian osteoporosis guidelines update (2024)", channel: "GP Academy (Dr Sol Adibson)", note: "What changed in the 2024 RACGP/Healthy Bones Australia guideline." }
    ],
    "sti": [
      {"id":"a0xFRU9D8Kk","title":"Getting to know congenital syphilis in general practice – VHHITAL","channel":"North Western Melbourne Primary Health Network"},
      {"id":"FjAbanai-p4","title":"Ep149: Could it be syphilis?","channel":"RACP"},
      {"id":"4_TfHma9uss","title":"Better Conversations, Better Care: Supporting Aboriginal and Torres Strait Islander Sexual Health","channel":"RACGP","note":"Practise opening a sexual health conversation."},
      {"id":"LjJ4usH44Fs","title":"Teaching your registrar about STI Management - What's new?","channel":"GP Supervision Australia","note":"Work through STI management with a supervisor."},
      { id: "dmarup1_lds", title: "Syphilis overview: risk, testing, treatment and support", channel: "RACGP", note: "Rising syphilis rates, who to test and how to treat (NSW data, national guidance)." }
    ],
    "dementia": [
      {"id":"uU9Za00egwg","title":"Getting a dementia diagnosis: what’s involved and what happens next","channel":"Dementia Australia"},
      {"id":"fjk3ZCCaiA8","title":"Driving assessments in dementia","channel":"Eastern Melbourne PHN","note":"Practise discussing driving and independence with a patient and carer."},
      { id: "b6rj42Ou45U", title: "Dementia demystified: a model for the practice team", channel: "GP Supervision Australia", note: "An easy framework to understand and diagnose dementia in general practice." }
    ],
    "thyroid": [
      {"id":"yYaJMRM6cRE","title":"Thyroid Nodules, Thyroid Cancer and Primary Hyperparathyroidism What GPs Need to Know","channel":"RACGP","note":"Review thyroid nodules and referral questions."},
      { id: "JL-l-7tIthU", title: "Thyroid disease in pregnancy", channel: "Mater (sMater, Dr Jo Laurie)", note: "Levothyroxine adjustment, targets and referral in pregnancy." }
    ],
    "iron-fatigue": [
      {"id":"zyI_no2HG4c","title":"Diagnosis, investigation and treatment of iron deficiency in primary care. John Olynyk","channel":"National Blood Authority, Australia","note":"Work through the cause of iron deficiency in a patient presenting with fatigue."},
      { id: "YZKeUqQfTUQ", title: "E121 – Iron deficiency without anaemia", channel: "Australian Prescriber", note: "Australian podcast-lecture on treating a low ferritin when the Hb is still normal, and choosing oral vs IV iron. Directly relevant to the tired patient in clinic." },
      { id: "Nh8lvOW3ooA", title: "Anemia Lesson 2 – Interpreting the Iron Panel", channel: "Strong Medicine (Stanford)", note: "How to read ferritin, transferrin/TSAT and iron studies, including the acute-phase ferritin trap." },
      { id: "NSJeVk9Sgo4", title: "Low iron explained: iron deficiency anaemia", channel: "Doctor O'Donovan", note: "Short, clear overview of causes, symptoms and treatment; also a good patient-level explainer." }
    ],
    "rural-gp": [
      {"id":"uUqlIs2aKYY","title":"WACHS Command Centre","channel":"WA Country Health Service"},
      {"id":"3a4K4TnCcpc","title":"Aeromedical Retrieval in Remote Australia - Christophe Duchatelet - 31 Jan 2024 Education Day","channel":"Sydney HEMS Education"},
      {"id":"37l4I3VpPCc","title":"Prehospital Airway Management: A Rural Generalist Perspective - Tim Leeuwenburg (RSP)","channel":"Safe Airway Society"},
      {"id":"HF7Is9K2cYM","title":"How to: Rapid Ultrasound for Shock and Hypotension - Zedu POCUS Coaching Corner - 4 February 2021","channel":"Zedu Ultrasound Training Solutions"},
      {"id":"hZKY2mO-H9w","title":"Prehospital Management of Drowning  - Ben Abo","channel":"Sydney HEMS Education"},
      {"id":"CgZr0Tyn4wM","title":"ETM Webinar Prehospital Trauma","channel":"ETM Emergency Trauma Management"},
      {"id":"4Cb1HaFh8Q8","title":"Clinician Assist","channel":"WA Primary Health Alliance","note":"Get familiar with finding WA clinical pathways during consultations."},
      {"id":"-eaIBEFMXqc","title":"Navigating the Chaos - Insights from a retrieval registrar","channel":"Sydney HEMS Education","note":"Consider what the retrieval team needs from the referring clinician."},
      {"id":"348SQZF5xK4","title":"Command Centre: Emergency Telehealth Service - Scenario 1","channel":"WA Country Health Service","note":"Rehearse a remote emergency consultation with the WACHS Command Centre."},
      {"id":"dx9ozptuwkg","title":"General Practice Triage","channel":"Rural Health West","note":"Run a triage discussion with the Kalbarri reception and nursing team."},
      {"id":"gfeD7d0EVpU","title":"Principles of critical care transfers","channel":"NWL CCN","note":"Rehearse transfer preparation and handover."},
      { id: "rpCltFfbYFE", title: "A day in the life of a rural GP (Mallacoota, RVTS)", channel: "Dr Mubashar Sherazi", note: "A remote GP training through RVTS shows what a rural day looks like." },
      { id: "Dd3dLGMrmQU", title: "ACRRM member story – Dr Rebecca Devitt (Mudgee)", channel: "ACRRM", note: "A rural generalist on building a broad rural practice." },
      { id: "kUTZMf0T_U4", title: "Rural generalist training in South Australia", channel: "ACRRM", note: "Registrars and supervisors in small SA towns on ACRRM training." },
      { id: "NXrtN1uH-us", title: "Why be a rural GP? (RACGP rural pathway, Mildura)", channel: "MCCC GP Training (Dr Laura Nield)", note: "A registrar's view of rural training." }
    ],
    "burns": [
      {"id":"pbS6CerRuwU","title":"Webinar: Being Burn Aware - From prevention to first aid","channel":"KidsafeWA"},
      { src: "burns-edge.mp4", poster: "burns-edge.jpg", title: "Burn Injury", channel: "EDGE Emergency Medicine", duration: "35:56",
        note: "About 18 min at 2× or 12 min at 3×. Two cases, plus the primary survey, assessment, IV fluids, depth, dressings (Acticoat) and burns at risk. Note: the slides use 4 mL/kg Parkland and a >15% adult threshold; current ANZBA/EMSB teaching is 3 mL/kg and >20%." }
    ],
    "chest-pain": [
      {"id":"Nkk3Zho8DVU","title":"Acute coronary syndrome – diagnosis","channel":"RACP","note":"Audio discussion for reviewing diagnostic reasoning before a rural ED shift."},
      { id: "-i67erljNYI", title: "An Approach to Chest Pain", channel: "Strong Medicine (Stanford)", note: "Structured diagnostic approach centred on not missing ACS and the other life-threatening causes." }
    ],
    "syncope": [
      {"id":"XNsDwVbm19E","title":"ESC TV at EHRA 2018 - ESC Guidelines - Management of syncope in the ED based on risk stratification","channel":"European Society of Cardiology"},
      { id: "iJ6g5rsQKaM", title: "An Approach to Syncope", channel: "Strong Medicine (Stanford)", note: "Reflex vs cardiogenic vs orthostatic syncope, and how to work each up." },
      { id: "JPoRshOqS8E", title: "Ep 172 Syncope Simplified with David Carr", channel: "EM Cases", note: "A simplified approach using history, examination and ECG alone to decide who needs more." }
    ],
    "abdo-pain": [
      {"id":"z3U3wsP6GP8","title":"The Acute Abdomen","channel":"Aussie Med Ed"},
      {"id":"F6pmv5E2wmM","title":"How to: Common Bile Duct Ultrasound - Zedu Coaching Corner - Zedu POCUS Coaching Corner June 4","channel":"Zedu Ultrasound Training Solutions"},
      { id: "_PDOXlVGeuY", title: "An Approach to Acute Abdominal Pain", channel: "Strong Medicine (Stanford)", note: "Causes by location and the surgical abdomen: useful when imaging is hours away." }
    ],
    "headache": [
      {"id":"RP4tPuqzd4M","title":"Migraine Expert Q&A - Dr Catherine Stark | Brain Awareness Week 2025","channel":"Brain Foundation"},
      {"id":"5_W4yaSh0CA","title":"Migraine Q&A Session - Dr Michael Eller | Brain Awareness Week 2026","channel":"Brain Foundation"},
      { id: "lcdtw93A3Zs", title: "An Approach to Headache", channel: "Strong Medicine (Stanford)", note: "Tension vs migraine, and the red flags that should trigger neuroimaging." }
    ],
    "vertigo": [
      {"id":"JjgAv5iYHHQ","title":"Introduction to vestibular disorders (webinar held on 28 October 2020)","channel":"North Western Melbourne Primary Health Network"},
      { id: "28CZLdjIAlc", title: "An Approach to Vertigo", channel: "Strong Medicine (Stanford)", note: "Includes a demonstration of the HINTS exam." },
      { id: "aZG9KSVUj_M", title: "Guest Lecture – Vertigo (Dr Peter Johns)", channel: "Kings of County EM", note: "Dr Johns teaching vertigo with real-time feedback on performing HINTS." }
    ],
    "diabetes-emergency": [
      {"id":"3Vmp_cZXwS4","title":"Diabetic Ketoacidosis - Paediatric Emergencies 2024","channel":"Paediatric Emergencies"},
      {"id":"-movg3ubceA","title":"Hyperglycemic Crises: DKA and HHS - Part 1 of 2","channel":"Strong Medicine"},
      {"id":"4nr9wO--eHA","title":"Hyperglycemic Crises: DKA and HHS - Part 2 of 2","channel":"Strong Medicine"},
      { id: "5vV2rqSLtLU", title: "Diabetic Ketoacidosis (DKA)", channel: "Strong Medicine (Stanford)", note: "Presentation, causes and management of DKA, with a comparison to HHS." },
      { id: "SPUQUTUeukU", title: "The Sick DKA Patient", channel: "CriticalCareNow", note: "Case-based ED walkthrough of the genuinely sick DKA patient: fluids, potassium, insulin timing and the common pitfalls." }
    ],
    "asthma": [
      {"id":"Ex27WlMc1lM","title":"Acute Asthma - Paediatric Emergencies 2023","channel":"Paediatric Emergencies"},
      {"id":"dplZzWOKxLo","title":"Asthma in Spring: Allergies and Thunderstorms - 19 November 2020","channel":"CESPHN","note":"Explore seasonal triggers during asthma reviews."},
      { id: "4fMM6qTa7bY", title: "Asthma and COPD: Acute Exacerbations", channel: "Strong Medicine (Stanford)", note: "Recognising and treating exacerbations, including peak flow and when antibiotics help." }
    ],
    "copd": [
      {"id":"jjyB4PXiRnE","title":"Live Well, Breathe Better: Understanding spirometry and its role in managing your lung health.","channel":"Lung Foundation Australia"},
      {"id":"-YWIaOSRp2I","title":"Understanding and Managing Your COPD - Australian COPD Symposium Webinar Series Part 1","channel":"Lung Foundation Australia","note":"Practise explaining COPD self-management at follow-up."},
      { id: "kUNxXRqDBWs", title: "COPD Exacerbations", channel: "Strong Medicine (Stanford)", note: "Quick overview of diagnosis and treatment of COPD exacerbations." },
      { id: "4fMM6qTa7bY", title: "Asthma and COPD: Acute Exacerbations", channel: "Strong Medicine (Stanford)", note: "Side-by-side approach to both exacerbations." }
    ],
    "af": [
      {"id":"EeQeyeLSQ50","title":"Diagnosis and management of atrial fibrillation for general practitioners","channel":"Heart Foundation","note":"Review a new AF diagnosis in general practice."},
      { id: "_IXv8-5C9NA", title: "Rate vs. Rhythm Control in AF", channel: "Harvard Medical School Continuing Education", note: "How to choose rate or rhythm control for an individual patient." },
      { id: "WSyJl9GGkXE", title: "Episode 20: Atrial Fibrillation", channel: "EM Cases", note: "Long but authoritative ED deep-dive: rate vs rhythm, when to cardiovert, and stroke-risk/anticoagulation decisions." }
    ],
    "stroke": [
      {"id":"BLpsYqTOOuY","title":"Stroke - Signs, symptoms, immediate diagnosis and treatment (Part 1)","channel":"The Royal Melbourne Hospital"},
      {"id":"mvXPK4SIkDk","title":"Webinar: Access to Acute Stroke Treatment in Australia","channel":"Australian Healthcare and Hospitals Association"},
      {"id":"-AQNzVk5GLU","title":"The landscape of stroke recovery in Australia (Webinar)","channel":"Stroke Foundation","note":"Plan continuity of care after discharge from a stroke unit."},
      { id: "-idw58Yo4Do", title: "Stroke Diagnosis and Treatment", channel: "Rhesus Medicine", note: "Exam findings, the role of imaging, and acute and long-term treatment of ischaemic and haemorrhagic stroke." },
      { id: "NKzOpx8y3Kg", title: "Stroke: Complete Clinical Masterclass", channel: "Clinical Horizon", note: "Fuller walkthrough of thrombolysis, thrombectomy and ICH/SAH — the decisions you make around ETS/stroke-service contact." }
    ],
    "anaphylaxis": [
      {"id":"ped91eh1VtA","title":"Launch of the Acute Anaphylaxis Clinical Care Standard","channel":"ACSQHC","note":"Use the Australian care standard to debrief an anaphylaxis simulation."},
      { id: "QuL4ENOvl58", title: "Recognising and treating anaphylaxis – why adrenaline, not antihistamines", channel: "Food Allergy Canada (Dr Wade Watson)", note: "Recognition and why adrenaline comes first. Pitched broadly, so it's also useful for patient education." }
    ],
    "sepsis": [
      {"id":"UtLqhPA0RI8","title":"Managing sepsis in children at Perth Children's Hospital","channel":"Perth Children's Hospital"},
      {"id":"rpFa3eFgHGk","title":"Septic Shock - Paediatric Emergencies 2025","channel":"Paediatric Emergencies"},
      {"id":"gt_JnxR2TXk","title":"Launch of the Sepsis Clinical Care Standard","channel":"ACSQHC","note":"Compare the Australian standard with your local escalation and handover process."},
      { id: "3EVpyBORw5Y", title: "Sepsis and Septic Shock", channel: "Strong Medicine (Stanford)", note: "Recognition, the lactate and fluid logic, antibiotics and when to start vasopressors: the core of the first hour before ETS advice and retrieval." },
      { id: "vgvtqLTvxlU", title: "Sepsis | The High-Risk EM Course", channel: "The Center for Medical Education", note: "ED-focused talk on the sick septic patient and the traps in early recognition." },
      { id: "Rxr1x25kAbs", title: "Understanding Sepsis (explained clearly)", channel: "Rhesus Medicine", note: "Short pathophysiology and definitions refresher (SIRS, qSOFA, septic shock)." }
    ],
    "seizure": [
      {"id":"1S5VlkitZ_Q","title":"Status Epilepticus - Paediatric Emergencies 2024","channel":"Paediatric Emergencies"},
      {"id":"o4ePswxV600","title":"Master First Seizures in GP – RACGP AKT, KFP & CCE Prep","channel":"NextGenGP","note":"Practise a first-seizure consultation using GP exam cases."},
      { id: "J32H0T1Bp1I", title: "Managing status epilepticus – Neurology Masterclass", channel: "Medmastery", note: "Tight, practical walkthrough of the benzodiazepine-then-second-line timeline." },
      { id: "4Gt8PD1JGsA", title: "Seizure and Status Epilepticus: ED patient guidelines", channel: "FERNE", note: "Fuller lecture from the neurological-emergencies education foundation: doses, timing and refractory status." },
      { id: "8wVeLn5uKgw", title: "Status Epilepticus: emergency treatment step by step", channel: "MedNerd (Dr Waqas Fazal)", note: "Quick stepwise management refresher." }
    ],
    "breathless": [
      {"id":"g-ImEs1cANU","title":"The BLUE Protocol Bedside Lung Ultrasound in Emergency","channel":"POCUS Certification Academy"},
      {"id":"xa6U5rZIaGM","title":"Introduction to Lung Ultrasound POCUS","channel":"POCUS 101"},
      {"id":"o92ECQXMqPY","title":"How to: Lung, 4CH Heart, RV Assessment, Aorta Ultrasound - Zedu POCUS Coaching Corner - 14 May 2020","channel":"Zedu Ultrasound Training Solutions"},
      { id: "xNJ8ALMjZ7A", title: "An Approach to Acute Dyspnea", channel: "Strong Medicine (Stanford)", note: "A structured way to sort the breathless patient (cardiac vs respiratory vs other) with limited tests to hand." },
      { id: "54W0g6Um_4k", title: "Acute Respiratory Distress (Rapid Response Calls)", channel: "Strong Medicine (Stanford)", note: "The crashing breathless patient: immediate stabilisation priorities before transfer." }
    ],
    "delirium": [
      {"id":"pl2mmkmOVC8","title":"Delirium Clinical Care Standard -  Declared 2021 Conference","channel":"ACSQHC","note":"Discuss acute confusion and baseline function with carers."},
      { id: "nphDKgi3HXo", title: "An Approach to Altered Mental Status (e.g. delirium)", channel: "Strong Medicine (Stanford)", note: "A broad, structured approach to the confused patient and finding the precipitant." },
      { id: "DpQOvOEnFN4", title: "Delirium: Prevention, Assessment and Management (2023)", channel: "Canadian Coalition for Seniors Mental Health", note: "Guideline-based talk on screening, precipitants and non-drug-first management." },
      { id: "nG2pjJdP8tY", title: "Confusion Assessment Method (CAM)", channel: "Inova", note: "Short demo of the CAM screening tool for bedside delirium detection." }
    ],
    "febrile-child": [
      {"id":"cjzXwiErzpY","title":"Febrile Infants","channel":"Paediatric Emergencies"},
      {"id":"3HFqaqnp2i4","title":"Dr. Gary Joubert: The Febrile Infant","channel":"Emergency Medicine London"},
      { id: "CICjxkz453s", title: "Approach to Fever", channel: "OPENPediatrics (Boston Children's)", note: "Fever physiology and a structured approach to evaluating and managing the febrile child." }
    ],
    "snakebite": [
      {"id":"p2rFs7BHwm4","title":"Episode 10: Toxicology - Snake Bites and Spider Bites","channel":"NT Government"},
      {"id":"QSdTmV8mRRs","title":"Prof Geoff Isbister - SnakeBite updates for Retrieval Medicine - Jan 2024 Education Day","channel":"Sydney HEMS Education","note":"Review Australian snakebite cases from a retrieval perspective."},
      { id: "lLkw4BXa7pQ", title: "How to treat a snake bite (first aid)", channel: "St John WA", note: "WA first-aid standard for pressure immobilisation. Useful to compare with what arrives at the clinic." },
      { id: "urRfCpj6zXM", title: "Snake Bite Envenomation in Australia with Dr Tim Jackson", channel: "Podcast (video)", note: "Australian venomous snakes and envenomation, discussed with a venom researcher." }
    ],
    "hot-joint": [
      {"id":"nPxYcRnETq4","title":"Let's Talk About Gout: Meet our experts","channel":"Arthritis Australia"},
      { id: "ToLPT_FSRwU", title: "Understanding Septic Arthritis", channel: "Zero To Finals", note: "Concise visual summary of septic arthritis." },
      { id: "ikXvLLlpoas", title: "Knee Aspiration / Injection – Lateral Approach", channel: "RheumTutor (Dr Raj Carmona, McMaster)", note: "Real aspiration with tips: the diagnostic step for a hot knee." }
    ],
    "early-pregnancy": [
      {"id":"Y8CEQ5H8vUk","title":"How to: Evaluate pain & bleeding in the 1st trimester","channel":"Zedu Ultrasound Training Solutions"},
      {"id":"Zr6AU-Xk8BA","title":"#SonoAus18 | Mistakes in diagnosing ectopic pregnancy - Chris Fox","channel":"Zedu Ultrasound Training Solutions"},
      { id: "75vqbUYqcLs", title: "ED Management of Vaginal Bleeding in Pregnancy", channel: "EM Ottawa (Grand Rounds)", note: "Grand rounds on assessment and management of bleeding in pregnancy, including ectopic." }
    ],
    "mh-crisis": [
      {"id":"lJrqM296YIE","title":"LifeSpan: Integrated Suicide Prevention","channel":"Black Dog Institute"},
      { id: "5NLBZUtn2AM", title: "Managing suicidal ideation and high-risk patients", channel: "North Western Melbourne PHN", note: "Australian GP-focused webinar on managing suicidal ideation in general practice." }
    ],
    "shoulder": [
      {"id":"xS-mXqvtNUk","title":"Common Shoulder Problems","channel":"Musculoskeletal Health Australia"},
      {"id":"PIJ4vdl9Mr4","title":"Decoding Shoulder Pain: Dr Gavin Nimon's insights on Diagnosis and Treatment","channel":"Aussie Med Ed"},
      { id: "jIVjVRXo79w", title: "Cunningham Technique for relocating a dislocated shoulder", channel: "Dr Cunningham (dislocation.com.au)", note: "Australian no-sedation reduction, demonstrated on a patient." },
      { id: "Xvx-n0vf8pY", title: "The Cunningham Technique (multi-angle)", channel: "Continulus", note: "Multi-angle view showing the positioning that makes it work." }
    ],
    "knee-oa": [
      {"id":"wHTZl6iIuLc","title":"Managing knee osteoarthritis","channel":"Musculoskeletal Health Australia","note":"Discuss activity goals with patients managing chronic knee pain."},
      { id: "ikXvLLlpoas", title: "Knee Aspiration / Injection – Lateral Approach", channel: "RheumTutor (Dr Raj Carmona, McMaster)", note: "Step-by-step real procedure with clinical pearls." }
    ],
    "wounds": [
      {"id":"vaTFd5EDKEY","title":"Wound Care: Skin Tears","channel":"AlturaLearning"},
      {"id":"ct9VImgBBwI","title":"Wound Awareness Week Webinar: Dr Bill McGuiness","channel":"Wounds Australia"},
      {"id":"Ibn701Fp9kM","title":"Wound Care - Jan Rice","channel":"apnanurses","note":"Revisit wound assessment for dressing clinics."},
      { id: "z8oWv-nVO6g", title: "Simple interrupted suture", channel: "Geeky Medics", note: "Clear demonstration of the core wound-closure technique." }
    ],
    "skin-check": [
      {"id":"Z2pFZmsYCLU","title":"5 pearls of wisdom in dermoscopy with Prof Giuseppe Argenziano","channel":"HealthCert Education"},
      {"id":"zsKnv-i9QDM","title":"Dr Amanda Oakley Presents: The Dermoscopy Workshop","channel":"DermNet"},
      {"id":"uEy6P65BgwQ","title":"MPA/MIA webinar three 2026: Understanding sentinel node biopsies:  helping you decide.","channel":"Melanoma Patients Australia"},
      { group: "Overview & management", id: "Xd1DbcYuvv4", title: "An Approach to Skin Cancer: Work-up and Management", channel: "UBC Plastic Surgery", note: "BCC, SCC and melanoma: features, risk factors, work-up and surgical margins in one lecture. Start here." },
      { group: "Overview & management", id: "7pbRHaSr50s", title: "Melanoma and sarcoma (GP webinar)", channel: "CESPHN (Sydney PHN)", note: "Australian GP webinar: clinical assessment, biopsy, treatment, prognosis and shared care." },
      { group: "Overview & management", id: "1hJ4l3mccm8", title: "Melanoma, SCC & BCC explained", channel: "National Skin Cancer Centres (Dr Terry Harvey)", note: "Short Australian overview of how the three main skin cancers look and behave." },
      { group: "Overview & management", id: "q4OAC_-RpzE", title: "What do suspicious lesions look like?", channel: "National Skin Cancer Centres (Dr Hamilton Ayres)", note: "Quick visual refresher on which spots need a closer look." },
      { group: "Melanoma", id: "jvz6hrYqSJY", title: "Dermoscopy Made Simple – Clues to Melanoma", channel: "Dr Ian McColl", note: "Australian GP dermoscopy series: the clues that should push you to excise." },
      { group: "Melanoma", id: "arKn21yxMQ0", title: "Melanoma in situ – the birth of melanoma", channel: "HEINE · Fit for Dermoscopy (Prof Blum)", note: "Subtle early melanoma, alarm signs and when to excise." },
      { group: "BCC", id: "ibybqKzOz54", title: "Dermoscopy of basal cell carcinoma", channel: "HealthCert (Prof Giuseppe Argenziano)", note: "Diagnosing BCC subtypes with dermoscopy, and how that guides management." },
      { group: "BCC", id: "PDQUXmR7nd8", title: "Dermoscopy Made Simple – BCC", channel: "Dr Ian McColl", note: "Non-pigmented and lightly pigmented BCCs: vessels, leaf-like and spoke-wheel structures." },
      { group: "BCC", id: "ssibkSvi3so", title: "What is superficial BCC?", channel: "Dr Finbar (skin cancer GP)", note: "The pink scaly patch that looks like eczema: recognition, mimics and treatment options." },
      { group: "SCC, keratoacanthoma & benign mimics", id: "7i9PMVnBpI4", title: "Keratoacanthoma and squamous cell carcinoma", channel: "HEINE · Fit for Dermoscopy (Prof Blum)", note: "Keratin, hairpin vessels and white circles: telling KA and SCC apart from benign lesions." },
      { group: "SCC, keratoacanthoma & benign mimics", id: "TRepqqrg65U", title: "Benign non-melanocytic lesions (SK, LPLK, dermatofibroma…)", channel: "HEINE · Fit for Dermoscopy (Prof Blum)", note: "The common benign lesions that look worrying, so you can avoid unnecessary excisions." },
      { group: "SCC, keratoacanthoma & benign mimics", id: "47ervyPDOOk", title: "Dermoscopy Made Simple – Dermatofibroma", channel: "Dr Ian McColl", note: "Central white patch and peripheral network; the dimple sign." },
      { group: "Dermoscopy masterclass", id: "Ly-e3IIwnes", title: "Dermoscopy Master Class", channel: "VisualDx (Dr Trilokraj Tejasvi)", note: "Longer webinar: melanoma features, benign vs malignant solitary lesions." },
      { group: "Biopsy", id: "fh7JqyxmYDw", title: "Punch Biopsy (4 mm)", channel: "Dr David Buckley", note: "GP-level punch biopsy under local anaesthetic, with closure." },
      { group: "Biopsy", id: "R0yvX-ty9VM", title: "Scoop shave skin biopsy", channel: "American Family Physician", note: "Saucerisation technique for raised or flat lesions." },
      { group: "Biopsy", id: "vu5CZWd5dsw", title: "Elliptical excision of a skin lesion", channel: "TeachMeSurgery", note: "Marking margins, the 3:1 ellipse, excision and closure." }
    ],
    "cellulitis": [
      {"id":"wXHWaaz_qvE","title":"Episode 69 – Cellulitis and Other Skin and Soft Tissue Infections","channel":"EBMedicine"},
      {"id":"ZkntcZt0aho","title":"Cellulitis & Soft Tissue Infections","channel":"VisualDx"},
      {"id":"w2MvqnpBvt0","title":"Cellulitis and Its Mimickers: an Approach to Diagnosis and Management Webinar - Dermatology","channel":"College of Physicians Malaysia"},
      {"id":"UWym29m4fvQ","title":"Scan First, Cut Less: Soft-Tissue POCUS for Everyday Lumps","channel":"Southern Medical Association"},
      {"id":"WRvkB6Guxmk","title":"Cellulitis vs Abscess: Would You Cut This?","channel":"MedStar Emergency Physicians"},
      { id: "7tt-KZTUH4A", title: "Incision and Drainage of Cutaneous Abscesses", channel: "Core EM", note: "When cellulitis has a drainable collection." }
    ],
    "eye": [
      {"id":"PT1ltgKn2hw","title":"Red eye and corneal emergencies (webinar held 6 April 2022)","channel":"North Western Melbourne Primary Health Network"},
      {"id":"eyOzawlOzvw","title":"WA Aboriginal Eye Health Forum 2024 - Cultural Safety & Workforce Development","channel":"Rural Health West","note":"Reflect on cultural safety in regional eye care."},
      {"id":"G6dLpK0hSwA","title":"WA Aboriginal Eye Health Forum 2024 - Update on AI in Eye Images for Systemic Health","channel":"Rural Health West","note":"Explore emerging uses of retinal imaging in WA."},
      {"id":"__uUaa2-5YM","title":"WA Aboriginal Eye Health Forum 2024 - Environmental Health - trachoma presentation","channel":"Rural Health West","note":"Explore the environmental factors behind trachoma prevention."},
      { id: "3X2g3Nm5g3U", title: "How to remove a corneal foreign body", channel: "Arclight Project / WHO Primary Eye Care", note: "Safe technique designed for low-resource and primary care settings." }
    ],
    "epistaxis": [
      {"id":"yYU7V6o9j-w","title":"ERS Webinar Series 2020: Epistaxis","channel":"ERS, European Rhinologic Society"},
      {"id":"mu8hx0qFP-0","title":"Emergency Epistaxis Management","channel":"ENTSHO Learning"},
      { id: "ekGsM9CZSpY", title: "How To Place An Epistaxis TXA Pack", channel: "EM:RAP", note: "Tranexamic acid in an anterior pack when compression and vasoconstrictors fail." }
    ],
    "ingrown-nail": [
      {"id":"lPZ523X_Dlc","title":"Expert Podiatrist Provides Ingrown Toenail Removal for Kids | Ankle & Foot Centers of America","channel":"Ankle & Foot Centers of America"},
      { id: "8F_3DxGdIxA", title: "Ingrown Nail Permanent Surgical Edge Resection", channel: "SFG Podiatry (Brisbane)", note: "Australian nail-edge resection with phenol to the matrix." }
    ]
  },
  procedures: {
    "subacromial-injection": [
      {"id":"6BWuzTFeVSk","title":"Ultrasound-guided subacromial injection","channel":"Sports Medicine Ultrasound","note":"Review probe position and needle visualisation before supervised practice. Equipment-specific demonstration."}
    ],
    "hot-water": [
      {"id":"EOgjBuQTxbc","title":"Stonefish first aid and safety","channel":"Australia Wide First Aid","note":"Short first-aid overview for fish spine injuries."}
    ],
    "cold-water-immersion": [
      {"id":"rCB0k8eUH10","title":"Cold water immersion for heat stroke","channel":"USC Athletic Training Programs","note":"Review the setup and team roles for a supervised cooling drill."}
    ],
    "knee-injection": [
      {"id":"ImE4euRG48k","title":"Knee Joint Ultrasound | Scan & Inject","channel":"Sports Medicine Ultrasound"},
      { id: "ikXvLLlpoas", title: "Knee Aspiration / Injection – Lateral Approach", channel: "RheumTutor (Dr Raj Carmona, McMaster)", note: "Real procedure with lots of tips." }
    ],
    "shoulder-reduction": [
      {"id":"yiA3x02CMQA","title":"Reducing a shoulder with the Cunningham technique","channel":"Medmastery"},
      { id: "jIVjVRXo79w", title: "Cunningham Technique for relocating a dislocated shoulder", channel: "Dr Cunningham (dislocation.com.au)", note: "The originator's own demonstration on a patient." },
      { id: "Xvx-n0vf8pY", title: "The Cunningham Technique (multi-angle)", channel: "Continulus", note: "Watch the patient positioning closely." }
    ],
    "digital-block": [
      {"id":"jfj-iIXPCYw","title":"Digital Nerve Block Techniques","channel":"EM:RAP Medical Education"},
      { id: "i51y6t1YRNQ", title: "Digital Nerve Block", channel: "Core EM", note: "Brief, practical regional anaesthesia for the finger." }
    ],
    "laceration": [
      {"id":"jhfNK767EVs","title":"Simple Laceration Repair with Skin Glue","channel":"EM:RAP Medical Education"},
      { id: "z8oWv-nVO6g", title: "Simple interrupted suture", channel: "Geeky Medics", note: "Technique and instrument tie." }
    ],
    "punch-biopsy": [
      {"id":"DCk1jHJk2lI","title":"Punch Biopsy - Professor David Wilkinson - Professional Certificate of Skin Cancer Medicine","channel":"HealthCert Education"},
      { id: "fh7JqyxmYDw", title: "Punch Biopsy (4 mm)", channel: "Dr David Buckley", note: "Local anaesthetic, biopsy and closure." },
      { id: "EogpSfUUlyA", title: "Punch Biopsy", channel: "St John's Derm Academy", note: "Evidence-based step-by-step technique from a dermatology teaching unit." }
    ],
    "shave-biopsy": [
      {"id":"mCNoxGGmyJw","title":"Shave Biopsy","channel":"JAMA Network"},
      { id: "11ydp_yWZ0M", title: "Shave Biopsy", channel: "St John's Derm Academy", note: "Step-by-step shave technique and haemostasis." },
      { id: "R0yvX-ty9VM", title: "Scoop shave skin biopsy (long version)", channel: "American Family Physician", note: "Deeper saucerisation, useful for flat or pigmented lesions where full depth matters." }
    ],
    "excision": [
      {"id":"gpbcjLLW5XQ","title":"Advancement Flap - Dr Tony Dicker - Professional Certificate of Skin Cancer Surgery","channel":"HealthCert Education"},
      {"id":"rdiojE5tksQ","title":"The basic skin surgery procedures all GPs should know - A/Prof Tony Dicker","channel":"HealthCert Education","note":"Prepare for a supervised skin surgery list."},
      { id: "vu5CZWd5dsw", title: "Elliptical excision of a skin lesion", channel: "TeachMeSurgery", note: "Marking margins, the 3:1 ellipse, excision and layered closure." },
      { id: "Xd1DbcYuvv4", title: "An Approach to Skin Cancer: Work-up and Management", channel: "UBC Plastic Surgery", note: "Choosing margins for BCC, SCC and melanoma before you cut." }
    ],
    "cryotherapy": [
      {"id":"K7DkK8myhj4","title":"Watch & Learn: Cryosurgery","channel":"The Journal of Family Practice"},
      {"id":"_bFxJofpCVs","title":"Cryotherapy and Cryosurgery in Dermatology","channel":"Skin Hospital"},
      {"id":"P0AwPVhdYrM","title":"Wart Cryotherapy with Liquid Nitrogen | Auburn Medical Group","channel":"Auburn Medical Group"},
      { id: "7E4j6tWb4sc", title: "Liquid nitrogen cryotherapy for actinic keratosis", channel: "Auburn Medical Group", note: "Spray technique, freeze time and halo for an AK." }
    ],
    "abscess": [
      {"id":"9SiW9RLwIh8","title":"Guiding incision and drainage with ultrasound","channel":"Medmastery"},
      { id: "7tt-KZTUH4A", title: "Incision and Drainage of Cutaneous Abscesses", channel: "Core EM", note: "Brief practical I&D." }
    ],
    "fish-hook": [
      {"id":"YyymouV8ulU","title":"Fishhook Emergency Release Techniques","channel":"Larry B. Mellick, MD"},
      {"id":"PyUGhsmQNN4","title":"Fish Hook Removal","channel":"EM:RAP Medical Education"},
      { id: "NmKhQ3BK7LQ", title: "Finger Fishhook and Needle Barb Release Technique", channel: "Larry B. Mellick, MD", note: "Needle barb-release technique shown on a real patient." }
    ],
    "corneal-fb": [
      {"id":"g0qqwJIKQlY","title":"Part 3: Using a Slit Lamp","channel":"ALiEM Educational Videos"},
      { id: "3X2g3Nm5g3U", title: "How to remove a corneal foreign body", channel: "Arclight Project / WHO Primary Eye Care", note: "Includes when to ask for specialist help." }
    ],
    "ingrown-toenail": [
      {"id":"PBc3HVmaZO8","title":"Clean and Simple INGROWN TOENAIL PROCEDURE (Partial Nail Avulsion with Phenolisation)","channel":"The London Podiatrist"},
      { id: "8F_3DxGdIxA", title: "Ingrown Nail Permanent Surgical Edge Resection", channel: "SFG Podiatry (Brisbane)", note: "Edge resection with phenol matrixectomy." }
    ],
    "epley": [
      {"id":"BtT2PDJVXlk","title":"Treating BPPV: The Epley Maneuver - Boys Town National Research Hospital","channel":"BoysTownHospital"},
      { id: "9SLm76jQg3g", title: "Epley Maneuver to Treat BPPV", channel: "Fauquier ENT", note: "Right posterior-canal Epley with an inner-ear animation. Do Dix–Hallpike first." }
    ],
    "nasal-packing": [
      {"id":"Vo7VHObXfkg","title":"Epistaxis - Definitive Management","channel":"ETM Emergency Trauma Management"},
      { id: "ekGsM9CZSpY", title: "How To Place An Epistaxis TXA Pack", channel: "EM:RAP", note: "TXA-soaked anterior pack technique." }
    ],
    "io-access": [
      {"id":"Rer4pH3HgOc","title":"IO access in a Child","channel":"EM CapeTown"},
      { id: "858UTI_5A7c", title: "Intraosseous needle insertion – EZ-IO drill system", channel: "Andrew Quested", note: "Indications, sites, equipment, technique and tips." }
    ],
    "pib": [
      {"id":"TjlMsh2Znws","title":"First Aid Basics: Snake Bite - Pressure Immobilisation Technique (Emergency Australia)","channel":"Emergency Australia"},
      { id: "lLkw4BXa7pQ", title: "How to treat a snake bite (pressure immobilisation)", channel: "St John WA", note: "WA standard first-aid bandaging technique." }
    ]
  }
};
