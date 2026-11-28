/*
 * Vivid Medi – "Approaching common presentations" library (Education > Resources).
 * Educational summaries only, written for a GP/rural generalist in training working in Kalbarri, WA (MM6).
 * They are NOT a substitute for the linked guidelines, Therapeutic Guidelines (eTG), local WACHS policy,
 * or senior/specialist advice. Check doses and thresholds against the current source before acting.
 * Sources were checked on the date in `reviewed`.
 */
window.VIVID_PRESENTATIONS = {
  reviewed: "2026-11-29",

  kalbarri: {
    title: "Kalbarri quick reference",
    points: [
      "Kalbarri Health Centre (WACHS), 5 Kaiber St: 24-hour emergency department service, generally nurse-led with local GP on-call cover (confirm the roster and your role). Confirm what point-of-care testing, imaging, observation beds and drugs/antivenom are held locally.",
      "WACHS Emergency Telehealth Service (ETS): 24/7 video access to emergency specialists for small country hospitals and nursing posts. Phone 1800 422 190 (as listed in the WACHS snakebite guideline).",
      "WA Poisons Information Centre: 13 11 26 (toxicology advice, including snakebite and antivenom).",
      "Nearest regional hospital is Geraldton, almost two hours by road. Assume no CT or formal ultrasound in town: anything needing imaging, surgery or a specialist means retrieval (road ambulance or RFDS). Start transfer planning early.",
      "Mental health crisis after hours: Rurallink 1800 552 002 (4.30pm–8.30am weeknights, 24 hours weekends and public holidays). WACHS also runs a Mental Health Emergency Telehealth Service. 13YARN 13 92 76 for Aboriginal and Torres Strait Islander people.",
      "Environment: town January mean maximum about 33°C; gorges in Kalbarri National Park run hotter (radiant heat, no sea breeze). No drinking water in the park and no mobile reception in the gorges. Expect heat illness, dehydration, falls, snakebite and fishing/marine injuries, especially in school holidays.",
      "WA venomous snakes include brown snakes (dugite, western brown), mulga (king brown), death adders and tiger snakes (mainly wetter southern areas). Brown snakes are the main group to expect around Kalbarri; confirm local patterns with WA Poisons."
    ],
    sources: [
      { title: "Healthdirect – Kalbarri Health Centre emergency department service", url: "https://www.healthdirect.gov.au/australian-health-services/healthcare-service/kalbarri-6536-wa/kalbarri-health-centre/emergency-department-service/f598fe5f-04d0-1411-e6ed-131d7eecc555" },
      { title: "WACHS – Emergency Telehealth Service", url: "https://www.wacountry.health.wa.gov.au/Our-patients/Telehealth/Emergency-Telehealth-Service" },
      { title: "WACHS Snakebite Management Guideline (v7.03, 2024)", url: "https://www.wacountry.health.wa.gov.au/~/media/WACHS/Documents/About-us/Policies/Snakebite-Management-Guideline.pdf" },
      { title: "Mental Health Commission WA – Rurallink", url: "https://www.mhc.wa.gov.au/getting-help/helplines/rurallink/" },
      { title: "WA Government – Take care in WA's national parks (Kalbarri heat and water)", url: "https://www.wa.gov.au/government/media-statements/McGowan%20Labor%20Government/Take-care-in-WA%27s-national-parks-20181031" },
      { title: "PCH ED guideline – Snake bite (WA snake species)", url: "https://pch.health.wa.gov.au/For-health-professionals/Emergency-Department-Guidelines/Snake-bite" }
    ]
  },

  categories: [
    "Cardiorespiratory",
    "Acute & emergency",
    "Paediatrics",
    "Environmental, bites & injury",
    "Women's health",
    "Mental health",
    "Infection",
    "Skin",
    "Eye & ENT",
    "Musculoskeletal",
    "Chronic disease"
  ],

  items: [
    {
      id: "chest-pain",
      title: "Chest pain (suspected acute coronary syndrome)",
      category: "Cardiorespiratory",
      tags: ["ACS", "STEMI", "troponin", "ECG", "thrombolysis"],
      overview: "Time-critical. The 2025 Australian ACS guideline replaced the 2016 version, introduced 'acute coronary occlusion MI' (ACOMI) for occlusion patterns without classic ST elevation (e.g. posterior MI, De Winter T waves) and emphasises high-sensitivity troponin pathways.",
      approach: [
        "ECG within 10 minutes of arrival; repeat with any change in symptoms and serially if the first is non-diagnostic.",
        "History: character, onset, radiation, exertional component, associated dyspnoea, sweating, syncope; cardiovascular risk factors; cocaine/amphetamine use.",
        "Keep the life-threatening differentials in mind from the start: aortic dissection, PE, tension pneumothorax, tamponade, oesophageal rupture.",
        "Women, older people, people with diabetes and Aboriginal and Torres Strait Islander people more often present atypically."
      ],
      exam: [
        "Haemodynamics, perfusion, signs of heart failure or cardiogenic shock.",
        "Bilateral arm BPs and pulse deficits (dissection), new murmurs, pericardial rub, chest wall tenderness (doesn't exclude ACS).",
        "Leg swelling or calf tenderness (PE)."
      ],
      investigations: [
        "12-lead ECG, plus right-sided and posterior leads if occlusion suspected.",
        "Troponin: laboratory high-sensitivity troponin within an accelerated pathway where available. Point-of-care troponin is less sensitive; don't rule out ACS on a single negative POC result.",
        "FBC, UEC, glucose, lipids; chest X-ray if available.",
        "Bedside echo only if you are trained (effusion, regional wall motion, RV strain)."
      ],
      management: [
        "Aspirin 300 mg (chewed/dispersed) unless contraindicated; analgesia; oxygen only if SpO2 below target.",
        "STEMI/ACOMI: reperfusion is the priority. If primary PCI cannot be achieved within guideline time targets (as from Kalbarri), fibrinolysis is indicated unless contraindicated, followed by transfer for angiography. Do this with ETS/cardiology advice.",
        "Suspected NSTEACS: risk-stratify with the hs-troponin pathway, antithrombotic therapy per cardiology advice, and transfer.",
        "Before discharge or transfer: secondary prevention plan and cardiac rehabilitation referral."
      ],
      redFlags: [
        "ST elevation or occlusion equivalents, ongoing pain, haemodynamic instability, arrhythmia, acute heart failure.",
        "Tearing pain radiating to the back, pulse or BP differential, neurological signs: think dissection and do NOT thrombolyse.",
        "Syncope with chest pain; new murmur."
      ],
      kalbarri: [
        "Primary PCI is not reachable in time from Kalbarri. Know the local fibrinolysis checklist and where the thrombolytic is kept before you need it.",
        "Use ETS early to share ECGs and decide on fibrinolysis and retrieval together.",
        "Anyone with ongoing ischaemia should be retrieved; arrange RFDS while treating."
      ],
      sources: [
        { title: "Heart Foundation/CSANZ – Australian clinical guideline for diagnosing and managing ACS 2025", url: "https://www.heartfoundation.org.au/for-professionals/acs-guideline" },
        { title: "MJA summary of the 2025 ACS guideline (Feb 2026)", url: "https://www.mja.com.au/journal/2026/224/2/national-heart-foundation-australia-and-cardiac-society-australia-and-new" }
      ]
    },

    {
      id: "breathless",
      title: "Acute shortness of breath (adult)",
      category: "Cardiorespiratory",
      tags: ["dyspnoea", "PE", "heart failure", "pneumonia", "pneumothorax"],
      overview: "A broad presentation. Stabilise first, then work through cardiac, respiratory, vascular and metabolic causes. In older patients several causes often coexist.",
      approach: [
        "Onset (sudden: PE, pneumothorax, anaphylaxis, flash pulmonary oedema; gradual: HF, pneumonia, COPD/asthma, anaemia).",
        "Associated chest pain, fever, cough/sputum, haemoptysis, orthopnoea, leg swelling, recent travel or immobility.",
        "Known asthma/COPD/heart failure; medication changes; allergen exposure."
      ],
      exam: [
        "RR, SpO2, work of breathing, ability to speak in sentences, mental state.",
        "Chest: wheeze, crackles, reduced air entry, tracheal deviation; JVP, oedema, murmurs; calves.",
        "Signs of sepsis or anaphylaxis (urticaria, stridor, hypotension)."
      ],
      investigations: [
        "ECG, chest X-ray (if available), FBC, UEC, CRP; troponin and BNP where relevant.",
        "Venous or arterial gas (point-of-care) if unwell or hypercapnia suspected.",
        "PE: clinical probability (Wells), PERC in low-risk; D-dimer only to rule out in low/intermediate probability. CTPA needs transfer.",
        "Bedside lung ultrasound only if trained (B-lines, pneumothorax, effusion)."
      ],
      management: [
        "Titrate oxygen to target: 92–96% for most; 88–92% if at risk of hypercapnia (COPD, obesity hypoventilation, neuromuscular disease).",
        "Treat the cause: bronchodilators/steroids (asthma, COPD), diuretics and nitrates for pulmonary oedema with adequate BP, antibiotics for pneumonia, decompression for tension pneumothorax, adrenaline for anaphylaxis.",
        "Suspected PE without contraindications: consider starting anticoagulation while arranging imaging, after discussion via ETS."
      ],
      redFlags: [
        "Silent chest, exhaustion, falling conscious state, cyanosis, SpO2 below target despite oxygen.",
        "Hypotension, new arrhythmia, chest pain.",
        "Stridor or facial/tongue swelling."
      ],
      kalbarri: [
        "CTPA, formal echo and NIV capacity are usually not available locally. Escalate early and plan transfer.",
        "Use ETS for a second set of eyes on the X-ray and gas."
      ],
      sources: [
        { title: "Australian Asthma Handbook – acute asthma (oxygen targets; links TSANZ oxygen position statement)", url: "https://www.asthmahandbook.org.au/acute-asthma/adults-and-adolescents/managing-acute-asthma-in-adults-and-adolescents-in-primary-care" },
        { title: "COPD-X Plan (Lung Foundation Australia / TSANZ)", url: "https://copdx.org.au/" },
        { title: "Therapeutic Guidelines (eTG complete) – respiratory and cardiovascular", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "asthma",
      title: "Acute asthma",
      category: "Cardiorespiratory",
      tags: ["wheeze", "salbutamol", "ICS-formoterol", "AIR"],
      overview: "The Australian Asthma Handbook v3.0 (September 2025) was a major revision of national guidance, including changes to how relievers and preventers are used in adults and adolescents. Use the current handbook for acute and follow-up management.",
      approach: [
        "Rapidly assess severity (mild/moderate, severe, life-threatening) using speech, work of breathing, SpO2 and mental state.",
        "Triggers (viral, allergen, smoke, NSAIDs), recent reliever use, previous ICU/intubation, adherence and inhaler technique."
      ],
      exam: [
        "RR, HR, SpO2, accessory muscles, ability to talk, wheeze vs silent chest, conscious state.",
        "Look for pneumothorax and anaphylaxis."
      ],
      investigations: [
        "Mostly a clinical diagnosis acutely. Blood gas if severe or not improving; chest X-ray if suspected pneumothorax, pneumonia or failure to respond."
      ],
      management: [
        "Inhaled short-acting bronchodilator via spacer (or nebuliser if life-threatening), repeated as needed; add ipratropium in severe exacerbations.",
        "Systemic corticosteroids for moderate to severe attacks.",
        "Oxygen to target. In adults avoid over-oxygenation (SpO2 above 95%).",
        "Severe or life-threatening: IV magnesium and escalation per handbook ED pathway; early ETS involvement.",
        "Before discharge: written action plan, check technique, review preventer/reliever regimen per v3.0, follow-up within days."
      ],
      redFlags: [
        "Can't speak, drowsy, cyanosed, silent chest, exhaustion, SpO2 below 90%, rising CO2.",
        "Previous life-threatening asthma, recent ED/hospital visits, poor access to care."
      ],
      kalbarri: [
        "Have a low threshold for retrieval in severe asthma: ventilation in a small centre is high-risk.",
        "Kids with asthma on holiday often arrive without action plans or spacers. Keep spacers in the clinic."
      ],
      sources: [
        { title: "Australian Asthma Handbook v3.0 (National Asthma Council, Sept 2025)", url: "https://www.asthmahandbook.org.au/" },
        { title: "Managing acute asthma in adults and adolescents in primary care", url: "https://www.asthmahandbook.org.au/acute-asthma/adults-and-adolescents/managing-acute-asthma-in-adults-and-adolescents-in-primary-care" }
      ]
    },

    {
      id: "copd",
      title: "COPD exacerbation",
      category: "Cardiorespiratory",
      tags: ["COPD-X", "hypercapnia", "prednisolone"],
      overview: "Increased breathlessness, cough or sputum beyond day-to-day variation. COPD-X is the Australian/NZ guideline (updated regularly) with a summary COPD-X Handbook.",
      approach: [
        "Severity, sputum colour/volume, fever, baseline function and home oxygen, previous admissions/NIV.",
        "Consider alternative or coexisting causes: pneumonia, heart failure, PE, pneumothorax, arrhythmia."
      ],
      exam: [
        "RR, SpO2, accessory muscles, confusion or drowsiness (CO2 retention), signs of cor pulmonale or HF."
      ],
      investigations: [
        "Blood gas if SpO2 low, drowsy or on oxygen; chest X-ray if available; FBC, UEC, CRP; ECG; sputum culture if purulent or severe."
      ],
      management: [
        "Controlled oxygen to SpO2 88–92%.",
        "Inhaled bronchodilators; oral prednisolone for about 5 days per COPD-X; antibiotics when sputum is purulent or there are signs of infection (per eTG).",
        "NIV for hypercapnic respiratory acidosis means transfer.",
        "On recovery: inhaler technique, action plan, vaccination, pulmonary rehab, smoking cessation; review within days."
      ],
      redFlags: [
        "Drowsiness/confusion, rising CO2 or acidosis, SpO2 below target despite oxygen, new arrhythmia, inability to cope at home."
      ],
      kalbarri: [
        "No NIV locally is the usual situation. Act on a deteriorating gas early, and use ETS.",
        "Encourage written COPD action plans with a 'rescue pack' discussion for patients who live far from care."
      ],
      sources: [
        { title: "COPD-X Plan – Australian and NZ guidelines", url: "https://copdx.org.au/" },
        { title: "COPD-X Handbook (Lung Foundation Australia, 2024)", url: "https://lungfoundation.com.au/wp-content/uploads/2024/08/COPD-X_Handbook_Version1.pdf" }
      ]
    },

    {
      id: "af",
      title: "Palpitations and atrial fibrillation",
      category: "Cardiorespiratory",
      tags: ["AF", "CHA2DS2-VA", "anticoagulation", "rate control"],
      overview: "The NHFA/CSANZ AF guideline (2018) recommends the sex-neutral CHA2DS2-VA score: anticoagulation is not recommended for a score of 0 and is recommended for 2 or more, with NOACs preferred over warfarin when indicated. Check for any newer national update.",
      approach: [
        "Onset and duration (under or over 48 hours matters for cardioversion), symptoms, haemodynamic impact.",
        "Triggers: infection, alcohol, thyrotoxicosis, PE, ischaemia, electrolytes, stimulants, sleep apnoea.",
        "Structural heart disease, previous stroke/TIA, bleeding risk, kidney function, current medicines."
      ],
      exam: [
        "BP, perfusion, HF signs, murmurs, thyroid, signs of the precipitant."
      ],
      investigations: [
        "12-lead ECG (rhythm strip alone is not enough), UEC including K and Mg, TSH, FBC; troponin if ischaemia suspected.",
        "Echo electively."
      ],
      management: [
        "Unstable (shock, ischaemia, acute HF): urgent electrical cardioversion with ETS support.",
        "Stable: treat the precipitant; rate control (beta-blocker or non-dihydropyridine calcium-channel blocker if no HF with reduced EF).",
        "Rhythm control or cardioversion only within the safe window or after adequate anticoagulation/imaging.",
        "Stroke prevention by CHA2DS2-VA and shared decision-making; risk-factor management (weight, alcohol, BP, sleep apnoea)."
      ],
      redFlags: [
        "Hypotension, chest pain, syncope, very fast rates or pre-excitation (wide irregular complexes: avoid AV nodal blockers).",
        "Neurological symptoms (embolic stroke)."
      ],
      kalbarri: [
        "Arrange Holter or event monitoring and echo through Geraldton or telehealth cardiology.",
        "Make sure ongoing INR or NOAC monitoring is realistic for the patient's location."
      ],
      sources: [
        { title: "NHFA/CSANZ – Australian clinical guidelines for the diagnosis and management of AF (2018)", url: "https://heartfoundation.org.au/for-professionals/atrial-fibrillation-for-professionals" },
        { title: "MJA guideline summary (2018)", url: "https://www.mja.com.au/journal/2018/209/8/national-heart-foundation-australia-and-cardiac-society-australia-and-new" }
      ]
    },

    {
      id: "syncope",
      title: "Syncope / collapse",
      category: "Cardiorespiratory",
      tags: ["faint", "arrhythmia", "ECG", "driving"],
      overview: "Most syncope is reflex (vasovagal) or orthostatic, but the job is to find the cardiac causes, which carry real mortality risk.",
      approach: [
        "Prodrome, posture, exertion, chest pain or palpitations before the event, injury, witness account (jerking, colour, duration), recovery.",
        "Medicines (antihypertensives, QT-prolonging drugs), dehydration and heat (very relevant in summer), bleeding, pregnancy.",
        "Family history of sudden death under 40."
      ],
      exam: [
        "Lying and standing BP, murmurs (aortic stenosis, HOCM), signs of bleeding or injury, neurological exam."
      ],
      investigations: [
        "12-lead ECG in everyone: look for arrhythmia, conduction disease, long QT, Brugada pattern, pre-excitation, ischaemia, HCM.",
        "Glucose, FBC, UEC; beta-hCG in women of reproductive age; troponin if indicated."
      ],
      management: [
        "Low risk (typical reflex, normal ECG and exam): education, hydration, counter-pressure manoeuvres.",
        "High risk: monitor and arrange transfer and cardiology input.",
        "Give driving advice per Austroads 'Assessing Fitness to Drive'."
      ],
      redFlags: [
        "Exertional syncope, syncope while lying down, preceding palpitations or chest pain, abnormal ECG, structural heart disease, family history of sudden death, significant injury.",
        "Older patient on anticoagulants who hit their head."
      ],
      kalbarri: [
        "Heat-related and dehydration syncope is common in summer tourists. Still get an ECG every time."
      ],
      sources: [
        { title: "Austroads – Assessing Fitness to Drive", url: "https://austroads.gov.au/drivers-and-vehicles/assessing-fitness-to-drive" },
        { title: "Therapeutic Guidelines (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "sepsis",
      title: "Suspected sepsis (adult)",
      category: "Acute & emergency",
      tags: ["sepsis", "lactate", "antibiotics", "fluids"],
      overview: "The national Sepsis Clinical Care Standard (2022) asks: could it be sepsis? Consider it in any acute illness or deterioration that may be due to infection. Use a tool that includes vital signs and lactate; point-of-care lactate is especially useful in rural and remote settings.",
      approach: [
        "Source: chest, urine, skin and soft tissue, abdomen, CNS, line/devices; recent travel, water exposure, animal bites.",
        "Risk: age, immunosuppression, diabetes, chronic kidney or liver disease, alcohol, pregnancy or recent pregnancy."
      ],
      exam: [
        "Full vital signs and mental state; perfusion (capillary refill, mottling, urine output); systematic source search including skin and joints."
      ],
      investigations: [
        "Blood cultures (two sets) before antibiotics if it doesn't delay them; lactate (point-of-care), FBC, UEC, LFT, glucose, coagulation if available; urine; chest X-ray."
      ],
      management: [
        "Treat as time-critical: give empirical antimicrobials promptly (within an hour of recognition when sepsis is likely or there is shock), chosen per eTG or local guidance for the likely source.",
        "IV fluid resuscitation guided by perfusion, with reassessment after each bolus; early vasopressor discussion via ETS if hypotension persists.",
        "Source control; review antimicrobials within 48 hours (Antimicrobial Stewardship Clinical Care Standard).",
        "Clear handover documenting the provisional sepsis diagnosis and plan at transfer."
      ],
      redFlags: [
        "Hypotension, lactate raised, altered mental state, RR raised, SpO2 low, mottling, oliguria.",
        "Rapidly spreading skin changes or pain out of proportion (necrotising infection)."
      ],
      kalbarri: [
        "Point-of-care lactate and early ETS consultation are your force multipliers. Start antibiotics before the retrieval team arrives.",
        "Coastal water and fishing injuries can introduce unusual organisms (e.g. Vibrio in saltwater), so check eTG for water-related wound cover."
      ],
      sources: [
        { title: "ACSQHC – Sepsis Clinical Care Standard (2022)", url: "https://www.safetyandquality.gov.au/standards/clinical-care-standards/sepsis-clinical-care-standard" },
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "abdo-pain",
      title: "Acute abdominal pain (adult)",
      category: "Acute & emergency",
      tags: ["appendicitis", "AAA", "ectopic", "biliary", "obstruction"],
      overview: "Without local CT or ultrasound, your clinical assessment, serial examination and threshold to transfer carry more weight than in a city ED.",
      approach: [
        "Site, onset (sudden: vascular, perforation, torsion, ectopic), migration, vomiting (bilious?), bowels, urinary and gynae symptoms, last menstrual period.",
        "Age over 50 with abdominal or back pain: think AAA and mesenteric ischaemia. Diabetes: DKA. Elderly: atypical, high mortality."
      ],
      exam: [
        "Vital signs, peritonism, hernial orifices, pulsatile mass, femoral pulses, testes in males, pelvic exam when indicated, rectal exam when it will change management."
      ],
      investigations: [
        "Urine dipstick and beta-hCG (all women of reproductive age), glucose/ketones, FBC, UEC, LFT, lipase, lactate, ECG (inferior MI).",
        "Bedside ultrasound only within your training (AAA, free fluid, hydronephrosis, gallbladder)."
      ],
      management: [
        "Analgesia early (doesn't mask surgical signs), antiemetic, IV access and fluids, nil by mouth if surgical.",
        "Serial examination; discuss with the Geraldton surgical team via ETS for anything that may need imaging or surgery."
      ],
      redFlags: [
        "Haemodynamic instability, peritonitis, pain out of proportion to signs (ischaemia), pulsatile mass, positive pregnancy test with pain or bleeding, bilious vomiting, testicular pain."
      ],
      kalbarri: [
        "Time to definitive imaging is hours. Transfer on clinical suspicion rather than waiting for certainty."
      ],
      sources: [
        { title: "Therapeutic Guidelines (eTG complete) – gastrointestinal", url: "https://www.tg.org.au" },
        { title: "NSW ACI Emergency Care Institute – clinical tools", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    },

    {
      id: "headache",
      title: "Acute headache",
      category: "Acute & emergency",
      tags: ["SAH", "meningitis", "migraine", "GCA", "carbon monoxide"],
      overview: "Most headaches are primary (migraine, tension-type). The skill is spotting the secondary headache that needs imaging, lumbar puncture or urgent treatment.",
      approach: [
        "Thunderclap (peak within a minute), worst ever, exertional onset, new headache over 50, change in pattern, fever/rash, neck stiffness, neurological symptoms, visual change, jaw claudication, pregnancy/postpartum, immunosuppression, anticoagulation, head injury.",
        "Carbon monoxide: several people in one place with headache (generators, camping heaters)."
      ],
      exam: [
        "Vital signs, temperature, meningism, rash, full neurological exam, fundoscopy, visual fields and acuity, temporal artery tenderness, BP."
      ],
      investigations: [
        "Most primary headache: none.",
        "Red flags: CT (needs transfer) ± LP; ESR/CRP for suspected GCA; glucose; beta-hCG."
      ],
      management: [
        "Migraine: simple analgesia/NSAID plus antiemetic early, triptan if no contraindication; avoid opioids.",
        "Suspected meningitis: don't delay antibiotics for imaging or LP (per eTG).",
        "Suspected GCA: start steroids the same day and arrange urgent review to protect vision."
      ],
      redFlags: [
        "Thunderclap onset, focal neurology, papilloedema, fever with neck stiffness or rash, reduced conscious state, new headache in older patients with visual symptoms."
      ],
      kalbarri: [
        "Thunderclap headache needs CT within hours, which means transfer. Discuss with ETS."
      ],
      sources: [
        { title: "Therapeutic Guidelines – Neurology / Antibiotic (eTG complete)", url: "https://www.tg.org.au" },
        { title: "NSW ACI Emergency Care Institute – clinical tools", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    },

    {
      id: "stroke",
      title: "Stroke / TIA",
      category: "Acute & emergency",
      tags: ["FAST", "thrombolysis", "telestroke", "TIA"],
      overview: "The ACSQHC Stroke Clinical Care Standard was updated on 11 June 2026, replacing the 2019 Acute Stroke standard. The Stroke Foundation's Australian and NZ guidelines are now 'living' guidelines on InformMe.",
      approach: [
        "Exact time last known well. FAST plus posterior circulation symptoms (vertigo, ataxia, diplopia, dysarthria).",
        "Mimics: hypoglycaemia, seizure/post-ictal, migraine, sepsis in the elderly, intoxication.",
        "Anticoagulants and bleeding risk; pre-morbid function."
      ],
      exam: [
        "Structured neuro exam (NIHSS if trained), glucose immediately, BP, rhythm (AF), cardiac murmurs, carotid bruits."
      ],
      investigations: [
        "Glucose, ECG, FBC, UEC, coagulation.",
        "Brain imaging (CT/CTA) is required before reperfusion therapy, so this means transfer."
      ],
      management: [
        "Treat as a time-critical emergency: activate ETS/stroke advice immediately for possible reperfusion (thrombolysis or thrombectomy) and retrieval.",
        "Nil by mouth until a swallow screen; manage glucose, temperature and oxygen per guideline; avoid aggressive BP lowering unless advised.",
        "TIA: same-day assessment and secondary prevention per the living guideline; urgent imaging pathway."
      ],
      redFlags: [
        "Any acute focal deficit, reduced consciousness, severe headache with deficit (haemorrhage), crescendo TIAs."
      ],
      kalbarri: [
        "Distance is the enemy: a phone call to ETS should happen before or alongside your own assessment.",
        "Posterior circulation stroke can present as 'just vertigo' in a tourist. Don't anchor."
      ],
      sources: [
        { title: "ACSQHC – Stroke Clinical Care Standard (updated June 2026)", url: "https://www.safetyandquality.gov.au/clinical-care-standards/stroke" },
        { title: "Stroke Foundation – Living Clinical Guidelines for Stroke Management (InformMe)", url: "https://informme.org.au" }
      ]
    },

    {
      id: "seizure",
      title: "Seizure (adult and child)",
      category: "Acute & emergency",
      tags: ["status epilepticus", "midazolam", "febrile seizure", "driving"],
      overview: "Stop ongoing seizures, then look for a provoked cause and arrange follow-up. Children with fever have their own pathway (febrile seizures).",
      approach: [
        "Witness account, duration, focal onset, tongue biting, incontinence, post-ictal period; first or known epilepsy; adherence, alcohol/withdrawal, sleep deprivation, drugs, head injury, pregnancy (eclampsia after 20 weeks)."
      ],
      exam: [
        "ABC, glucose, temperature, injuries, focal neurology, meningism, signs of intoxication or withdrawal."
      ],
      investigations: [
        "Glucose immediately; UEC, calcium, magnesium; FBC; ECG (syncope mimics); beta-hCG; drug levels if relevant.",
        "First seizure: neuroimaging and EEG pathway (usually outpatient if fully recovered with no red flags)."
      ],
      management: [
        "Seizure lasting 5 minutes or more: benzodiazepine (e.g. midazolam IM, intranasal or buccal per weight-based protocol); repeat once, then second-line agent with ETS support.",
        "Treat hypoglycaemia; in pregnancy over 20 weeks consider eclampsia (magnesium).",
        "Driving and safety advice (Austroads); water safety (no swimming alone), which matters in a beach town."
      ],
      redFlags: [
        "Status epilepticus, failure to return to baseline, new focal deficit, fever with altered mental state, head injury, anticoagulation, pregnancy."
      ],
      kalbarri: [
        "Status needs retrieval: begin early ETS involvement and airway planning."
      ],
      sources: [
        { title: "RCH Clinical Practice Guidelines (paediatric seizures, febrile seizures)", url: "https://www.rch.org.au/clinicalguide/" },
        { title: "Austroads – Assessing Fitness to Drive", url: "https://austroads.gov.au/drivers-and-vehicles/assessing-fitness-to-drive" },
        { title: "Therapeutic Guidelines – Neurology (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "delirium",
      title: "Acute confusion / delirium",
      category: "Acute & emergency",
      tags: ["delirium", "4AT", "older person", "dementia"],
      overview: "Delirium is an acute change in mental status, often triggered by acute illness, surgery, injury or medicines. The ACSQHC Delirium Clinical Care Standard (2021) covers screening, causes and avoiding routine antipsychotics.",
      approach: [
        "Collateral history: baseline cognition and function, time course, fluctuations.",
        "Risk factors include age 65 or over (45 or over for Aboriginal and Torres Strait Islander people), known cognitive impairment or dementia, and previous delirium.",
        "Search for causes: infection, medicines (anticholinergics, opioids, sedatives), urinary retention, constipation, pain, hypoxia, dehydration, electrolytes, alcohol withdrawal, head injury."
      ],
      exam: [
        "Full set of observations, hydration, bladder, bowel, chest, skin, neurological exam; use a validated tool (e.g. 4AT)."
      ],
      investigations: [
        "Glucose, FBC, UEC, calcium, LFT, CRP, urine (interpret dipstick cautiously in older adults), ECG, chest X-ray as indicated."
      ],
      management: [
        "Treat causes; non-pharmacological care (orientation, glasses and hearing aids, sleep, mobilisation, family presence).",
        "Avoid antipsychotics unless the patient is severely distressed or at risk, and then at the lowest dose for the shortest time."
      ],
      redFlags: [
        "Reduced conscious level, focal neurology, sepsis, hypoxia, suspected head injury or anticoagulant bleed."
      ],
      kalbarri: [
        "Many residents are older retirees, often with family far away. Get collateral history by phone early."
      ],
      sources: [
        { title: "ACSQHC – Delirium Clinical Care Standard (2021)", url: "https://safetyandquality.gov.au/delirium-ccs" }
      ]
    },

    {
      id: "anaphylaxis",
      title: "Anaphylaxis",
      category: "Acute & emergency",
      tags: ["adrenaline", "ASCIA", "allergy", "bee sting"],
      overview: "ASCIA guidelines (updated, 'living') keep adrenaline as first-line treatment. Antihistamines and corticosteroids are not emergency treatments for anaphylaxis.",
      approach: [
        "Recognise it: acute onset with respiratory (wheeze, stridor, hoarse voice), cardiovascular (hypotension, collapse) or severe GI symptoms after a likely allergen; skin features may be absent.",
        "Trigger: food, insect sting, medicine, latex; time course; previous reactions; asthma (risk factor)."
      ],
      exam: [
        "Airway (swelling, stridor), breathing (wheeze, SpO2), circulation (BP, perfusion), skin, conscious state."
      ],
      investigations: [
        "None should delay treatment. Mast cell tryptase can be considered later to support diagnosis (not acute management)."
      ],
      management: [
        "Adrenaline IM into the outer mid-thigh, 0.01 mg/kg up to 0.5 mg (adult) per ASCIA; repeat every 5 minutes if no response.",
        "Lay the patient flat (or sitting if breathless; left lateral if pregnant). Don't let them stand or walk.",
        "Oxygen, IV fluids for hypotension; refractory anaphylaxis follows the ASCIA advanced flowchart (adrenaline infusion) with ETS.",
        "Observe after the last adrenaline dose per ASCIA guidance; discharge with an adrenaline device, ASCIA action plan, device training and allergy referral."
      ],
      redFlags: [
        "Stridor, hoarse voice, persistent hypotension, collapse, need for more than one adrenaline dose, severe asthma."
      ],
      kalbarri: [
        "Bee and wasp stings in the national park and food reactions in tourists are realistic triggers.",
        "Check where the adrenaline is kept in the practice and the health centre, and that it's in date."
      ],
      sources: [
        { title: "ASCIA – Acute Management of Anaphylaxis guidelines", url: "https://allergy.org.au/hp/papers/acute-management-of-anaphylaxis-guidelines" },
        { title: "ASCIA – Adrenaline device prescription (2025)", url: "https://allergy.org.au/hp/anaphylaxis/adrenaline-injector-prescription" },
        { title: "ACSQHC – Acute Anaphylaxis Clinical Care Standard", url: "https://www.safetyandquality.gov.au/standards/clinical-care-standards/acute-anaphylaxis-clinical-care-standard" }
      ]
    },

    {
      id: "diabetes-emergency",
      title: "Hyperglycaemia, DKA and hypoglycaemia",
      category: "Acute & emergency",
      tags: ["DKA", "HHS", "SGLT2", "euglycaemic DKA", "hypo"],
      overview: "Check glucose in every unwell, confused or collapsed patient. Remember that DKA can occur with near-normal glucose in people taking SGLT2 inhibitors.",
      approach: [
        "Known diabetes type and treatment (insulin, sulfonylureas, SGLT2i), intercurrent illness, missed doses, vomiting, alcohol, steroid use.",
        "Symptoms: polyuria, thirst, abdominal pain, vomiting, breathlessness (Kussmaul), confusion."
      ],
      exam: [
        "Hydration, perfusion, conscious state, ketotic breath, source of infection."
      ],
      investigations: [
        "Capillary glucose and ketones; venous gas with potassium; UEC, FBC; infection screen; ECG (potassium)."
      ],
      management: [
        "DKA/HHS: fluids, insulin infusion, potassium replacement and close monitoring per protocol, with ETS advice. These patients need transfer for ongoing management.",
        "Hypoglycaemia: oral glucose if alert; IV glucose or IM glucagon if not; find the cause; observe longer after sulfonylurea-related hypos (prolonged effect).",
        "Sick day rules education: SGLT2 inhibitors are withheld during acute illness or fasting."
      ],
      redFlags: [
        "Ketones raised with acidosis, reduced conscious level, potassium abnormalities, severe dehydration, child with DKA (cerebral oedema risk)."
      ],
      kalbarri: [
        "DKA in a child or a severely unwell adult is a retrieval case. Start treatment and call early."
      ],
      sources: [
        { title: "RACGP/Diabetes Australia – Management of type 2 diabetes: A handbook for general practice (2024 edition)", url: "https://www.racgp.org.au/clinical-resources/clinical-guidelines/key-racgp-guidelines/view-all-racgp-guidelines/management-of-type-2-diabetes/introduction" },
        { title: "Therapeutic Guidelines – Diabetes (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "febrile-child",
      title: "Febrile child",
      category: "Paediatrics",
      tags: ["fever", "SBI", "UTI", "traffic light", "neonate"],
      overview: "Most fevers are viral, but careful assessment is needed to exclude serious bacterial infection (UTI is the most common). Appearance and behaviour are better indicators of serious illness than the height of the fever or response to antipyretics.",
      approach: [
        "Age (corrected), immunisation status, duration of fever, focus, fluid intake and wet nappies, rash, sick contacts, travel.",
        "Higher-risk groups: young infants, immunosuppressed, central lines, recent surgery or burns, previous serious infection."
      ],
      exam: [
        "Full vital signs, capillary refill, colour, activity, responsiveness, hydration, rash (petechiae/purpura), fontanelle, ears, throat, chest, abdomen, joints.",
        "Use the RCH 'traffic light' features to grade risk."
      ],
      investigations: [
        "Urine in any febrile infant or child without a clear source.",
        "Young infants: follow the current RCH guideline. It currently advises a full septic work-up (FBE, CRP, blood, urine and CSF cultures ± CXR) and empirical IV antibiotics for neonates in the youngest age band regardless of appearance, with a low threshold for investigation up to 3 months."
      ],
      management: [
        "Well child with a viral source: antipyretics for comfort, fluids, clear safety-netting and review.",
        "Unwell-appearing child: manage as possible sepsis (IV/IO access, cultures, antibiotics, fluids) and transfer.",
        "Prolonged fever (5 days or more): think Kawasaki disease and other causes."
      ],
      redFlags: [
        "Mottled or pale colour, reduced responsiveness, weak or high-pitched cry, grunting, tachypnoea, non-blanching rash, bulging fontanelle, reduced urine output, age under 3 months."
      ],
      kalbarri: [
        "Families on holiday may be far from their usual GP. Give written safety-netting and an explicit review time.",
        "Low threshold to discuss young infants with ETS or paediatrics at Geraldton."
      ],
      sources: [
        { title: "RCH/PIC Clinical Practice Guideline – Febrile child", url: "https://www.rch.org.au/clinicalguide/guideline_index/Febrile_child/" },
        { title: "RCH – Sepsis: assessment and management (via CPG index)", url: "https://www.rch.org.au/clinicalguide/" }
      ]
    },

    {
      id: "child-breathing",
      title: "Child with breathing difficulty (croup, bronchiolitis, wheeze)",
      category: "Paediatrics",
      tags: ["croup", "bronchiolitis", "asthma", "stridor"],
      overview: "Separate upper airway (stridor: croup, foreign body, anaphylaxis, epiglottitis) from lower airway (bronchiolitis in infants, asthma/viral wheeze in older children, pneumonia).",
      approach: [
        "Age, onset, barking cough, stridor at rest, feeding (infants), apnoeas, choking episode, atopy, previous episodes."
      ],
      exam: [
        "Work of breathing, RR, SpO2, recession, tracheal tug, colour, conscious state, hydration; keep the child calm (don't distress a stridulous child)."
      ],
      investigations: [
        "Usually clinical. No routine X-ray or bloods in typical croup or bronchiolitis."
      ],
      management: [
        "Croup: oral corticosteroid for all severities; nebulised adrenaline for severe croup, with prolonged observation and escalation per RCH.",
        "Bronchiolitis: supportive care (feeding support, oxygen if below threshold); bronchodilators and steroids are not recommended.",
        "Asthma/wheeze in children: age-appropriate pathway per Australian Asthma Handbook and RCH."
      ],
      redFlags: [
        "Stridor at rest, drooling or toxic appearance (epiglottitis or tracheitis), apnoea, cyanosis, exhaustion, poor feeding with dehydration, very young infant."
      ],
      kalbarri: [
        "Nocturnal croup presenting to the health centre is common. Severe croup needs ETS input and retrieval planning early because of the distance."
      ],
      sources: [
        { title: "RCH Clinical Practice Guidelines (croup, bronchiolitis, asthma)", url: "https://www.rch.org.au/clinicalguide/" },
        { title: "Australian Asthma Handbook – children", url: "https://www.asthmahandbook.org.au/" }
      ]
    },

    {
      id: "paeds-gastro",
      title: "Vomiting and diarrhoea in children (gastroenteritis)",
      category: "Paediatrics",
      tags: ["dehydration", "ORS", "ondansetron"],
      overview: "Most children can be rehydrated orally. The key tasks are assessing dehydration and not missing surgical or systemic mimics.",
      approach: [
        "Duration, frequency, blood in stool, bilious vomiting, abdominal pain, urine output, oral intake, contacts, travel, water source."
      ],
      exam: [
        "Weight (compare with previous), capillary refill, skin turgor, mucous membranes, eyes, mental state, abdomen (distension, guarding)."
      ],
      investigations: [
        "Usually none. Glucose if lethargic; UEC if severely dehydrated or IV fluids needed; stool tests if bloody, prolonged or outbreak."
      ],
      management: [
        "Oral rehydration solution in small frequent amounts; nasogastric rehydration if oral fails (often preferred over IV).",
        "Single-dose ondansetron can help in selected children per RCH guideline.",
        "Safety-net clearly; give a written plan."
      ],
      redFlags: [
        "Bilious or blood-stained vomit, severe abdominal pain or distension, severe dehydration or shock, lethargy, young infant, blood in stool with systemic illness."
      ],
      kalbarri: [
        "Summer heat increases fluid losses; tourist families may be camping. Check they can actually follow the rehydration plan."
      ],
      sources: [
        { title: "RCH Clinical Practice Guidelines (gastroenteritis, dehydration)", url: "https://www.rch.org.au/clinicalguide/" }
      ]
    },

    {
      id: "snakebite",
      title: "Snakebite",
      category: "Environmental, bites & injury",
      tags: ["envenomation", "antivenom", "PIB", "brown snake", "dugite"],
      overview: "Most bites don't result in envenoming (dry bites). Brown snake envenoming can cause early collapse. Manage every suspected bite as potentially serious until serial assessment and bloods exclude envenoming. WACHS guidance: manage envenoming with ETS (1800 422 190) and clinical toxicologists via WA Poisons (13 11 26).",
      approach: [
        "Time and site of bite, circumstances, first aid applied, symptoms (headache, nausea, vomiting, abdominal pain, collapse, bleeding, blurred vision, weakness).",
        "Don't rely on snake identification by colour or appearance. Use geography plus the clinical syndrome."
      ],
      exam: [
        "Keep the pressure immobilisation bandage (PIB) on while assessing.",
        "Vital signs; bite site; bleeding from gums or cannula sites; neurotoxicity (ptosis is often first, diplopia, dysarthria, weakness); muscle pain/tenderness (myotoxicity); dark urine."
      ],
      investigations: [
        "Bloods at presentation and serially after the bite per guideline: INR, APTT, fibrinogen, D-dimer, FBC with film, UEC, CK; urinalysis; ECG.",
        "Snake venom detection kit only on toxicologist advice (per WA guidance)."
      ],
      management: [
        "First aid: pressure immobilisation bandage and immobilise the whole patient. Don't wash, cut or tourniquet the site.",
        "Prepare for antivenom: IV access, resuscitation equipment, adrenaline drawn up. Choose and give antivenom with toxicologist advice; one vial of the relevant antivenom is generally recommended.",
        "Remove the PIB only once the patient is in a facility that can give antivenom, with bloods and observation as advised.",
        "Patients with no evidence of envenoming still need a period of observation with repeat bloods before discharge per guideline."
      ],
      redFlags: [
        "Collapse, seizure, abnormal coagulation, neurotoxic signs, rising CK, renal impairment, haemolysis/thrombocytopenia (TMA)."
      ],
      kalbarri: [
        "Gorge bites can take hours to reach care (rescue from Nature's Window and other sites has needed SES and rangers). Ask exactly when the PIB went on.",
        "Confirm whether antivenom is held at Kalbarri Health Centre and which type. This decides whether you treat locally or retrieve.",
        "Brown snakes (dugite, western brown) are the main concern locally; mulga snakes inland."
      ],
      sources: [
        { title: "WACHS Snakebite Management Guideline (v7.03, Nov 2024)", url: "https://www.wacountry.health.wa.gov.au/~/media/WACHS/Documents/About-us/Policies/Snakebite-Management-Guideline.pdf" },
        { title: "PCH ED guideline – Snake bite (WA species, assessment)", url: "https://pch.health.wa.gov.au/For-health-professionals/Emergency-Department-Guidelines/Snake-bite" },
        { title: "Isbister et al. Snakebite in Australia: a practical approach (MJA)", url: "https://www.mja.com.au/journal/2013/199/11/snakebite-australia-practical-approach-diagnosis-and-treatment" }
      ]
    },

    {
      id: "marine",
      title: "Marine stings and spine injuries",
      category: "Environmental, bites & injury",
      tags: ["bluebottle", "jellyfish", "stingray", "stonefish", "hot water"],
      overview: "Kalbarri is south of the tropics. Bluebottles and penetrating spine injuries (stingray, venomous fish, sea urchin) are the realistic presentations; box jellyfish and Irukandji are tropical.",
      approach: [
        "What, where and when; pain pattern (immediate local vs delayed generalised); systemic symptoms; retained spine or barb; tetanus status."
      ],
      exam: [
        "Wound (retained material, depth, proximity to joints or body cavities), neurovascular status, vital signs."
      ],
      investigations: [
        "X-ray or ultrasound for retained spines if available (may need Geraldton).",
        "Usually no bloods unless systemic features."
      ],
      management: [
        "Bluebottle: wash off tentacles with seawater, then hot water immersion (about 45°C, tolerable) for 20 minutes; repeat if pain persists. Don't use vinegar or pressure bandages.",
        "Stingray, venomous fish and sea urchin: hot water immersion (tolerable, about 45°C) for up to 90 minutes, analgesia (consider regional block), explore and irrigate, remove foreign material, tetanus.",
        "Stonefish: consider antivenom for protracted severe pain or systemic symptoms on Poisons advice.",
        "Consider antibiotics for marine-contaminated wounds per eTG."
      ],
      redFlags: [
        "Penetrating injury to chest or abdomen (stingray), severe or delayed generalised pain with hypertension (Irukandji-like), systemic features, rapidly spreading infection."
      ],
      kalbarri: [
        "Fishing and reef walking at Kalbarri make spine and hook injuries common. Keep a hot water immersion method ready (thermometer, basin)."
      ],
      sources: [
        { title: "NSW ACI ECI – Non-venomous marine stings (bluebottle, sea urchin)", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools/non-venomous-marine-stings" },
        { title: "NSW ACI ECI – Venomous marine stings", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools/venomous-marine-stings" },
        { title: "Berling & Isbister – Marine envenomations (Aust Fam Physician)", url: "https://www.racgp.org.au/afp/2015/january-february/marine-envenomations" }
      ]
    },

    {
      id: "heat",
      title: "Heat illness and heat stroke",
      category: "Environmental, bites & injury",
      tags: ["hyperthermia", "cold water immersion", "dehydration", "exertional"],
      overview: "Heat stroke is life-threatening hyperthermia (core temperature above 40°C) with CNS dysfunction. Rapid cooling is the treatment, and cold water immersion is the gold standard. ANZCOR updated its first aid guideline in 2020 to recommend whole-body cold water immersion where possible.",
      approach: [
        "Exertion in heat (hiking the gorges), fluids carried, medicines (diuretics, anticholinergics, antipsychotics), alcohol and drugs, age extremes.",
        "Mental state change separates heat stroke from heat exhaustion."
      ],
      exam: [
        "Core temperature (rectal), GCS, vital signs, hydration, signs of rhabdomyolysis, seizures."
      ],
      investigations: [
        "Glucose, UEC (sodium: also consider exercise-associated hyponatraemia if large volumes of water drunk), CK, LFT, coagulation, FBC, ECG, urine."
      ],
      management: [
        "Heat stroke: start cooling immediately. Immerse the body from the neck down in cold water if possible; otherwise strip, soak and fan continuously, with ice packs. Stop cooling around 38.5–39°C to avoid overshoot.",
        "Airway protection and seizure management; IV fluids guided by sodium and perfusion; treat hypoglycaemia.",
        "Heat exhaustion: rest in a cool place, oral or IV fluids and electrolytes, observe."
      ],
      redFlags: [
        "Confusion, seizure, collapse, temperature above 40°C, hyponatraemia, rising CK or creatinine, coagulopathy."
      ],
      kalbarri: [
        "The gorges can be around 40°C with no sea breeze and no drinking water. A death and repeated rescues have occurred on the Loop trail. Visitors are advised to carry 3–4 litres of water per person per day.",
        "Have a cold water immersion plan for the health centre (a body bag/tarp method, ice supply) before summer."
      ],
      sources: [
        { title: "National Trauma Research Institute – Exertional heat stroke treatment in austere settings (ANZCOR 2020)", url: "https://nationaltraumacentre.gov.au/news/exertional-heat-stroke-treatment-in-austere-settings/" },
        { title: "ACEM – Heat Health resource", url: "https://acem.org.au/getmedia/2496aaa3-3dcc-4c63-8769-e24736f73710/Heat_Health_Resource_v2-3" },
        { title: "WA Government – Kalbarri National Park heat and water warning", url: "https://www.wa.gov.au/government/media-statements/McGowan%20Labor%20Government/Take-care-in-WA%27s-national-parks-20181031" }
      ]
    },

    {
      id: "head-injury",
      title: "Head injury",
      category: "Environmental, bites & injury",
      tags: ["TBI", "PECARN", "Canadian CT head", "anticoagulation"],
      overview: "Most head injuries are mild, but without local CT, deciding who needs imaging is a transfer decision. Use validated rules: PECARN/PREDICT for children, the Canadian CT Head Rule for adults.",
      approach: [
        "Mechanism (fall height, cliff/gorge falls, MVA), loss of consciousness, amnesia, vomiting, seizure, headache, intoxication, anticoagulants or antiplatelets, age over 65.",
        "Children: consider non-accidental injury, especially infants."
      ],
      exam: [
        "GCS (serial), pupils, focal neurology, scalp haematoma, skull base fracture signs, C-spine (assess concurrently), other injuries (secondary survey)."
      ],
      investigations: [
        "CT per decision rule (needs transfer). Bloods including coagulation if on anticoagulants."
      ],
      management: [
        "Low risk: discharge with written head injury advice and a responsible adult.",
        "Intermediate risk (children): observation for 4–6 hours from injury may replace CT per PECARN-based guidance.",
        "Anticoagulated older adults: low threshold for CT and for reversal advice via ETS.",
        "Moderate/severe: protect airway, avoid hypoxia and hypotension, C-spine precautions, urgent retrieval."
      ],
      redFlags: [
        "GCS below 15 that doesn't improve, deteriorating GCS, focal neurology, seizures, repeated vomiting, signs of skull fracture, anticoagulation, dangerous mechanism."
      ],
      kalbarri: [
        "Falls in the gorges and from coastal cliffs are high-energy mechanisms. Treat as trauma, not just a head injury.",
        "Transfer takes hours, so make the CT decision early."
      ],
      sources: [
        { title: "RCH/PIC Clinical Practice Guideline – Head injury (PREDICT-based)", url: "https://www.rch.org.au/clinicalguide/guideline_index/Head_injury/" },
        { title: "Therapeutic Guidelines / ACI ECI – adult head injury", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    },

    {
      id: "burns",
      title: "Burns",
      category: "Environmental, bites & injury",
      tags: ["first aid", "TBSA", "Fiona Stanley", "referral"],
      overview: "Cool running water for 20 minutes is effective up to 3 hours after the burn, and in WA data reduced the need for grafting and ICU. WA adult burns (16 and over) are managed by the State Adult Burns Service at Fiona Stanley Hospital; children through Perth Children's Hospital.",
      approach: [
        "Mechanism (scald, flame, contact, chemical, electrical), time, first aid given, enclosed space (inhalation), circumferential burns, other trauma, non-accidental injury in children."
      ],
      exam: [
        "Airway (singed hair, soot, hoarse voice, stridor), breathing, circulation; TBSA (Lund-Browder or palm method) excluding simple erythema; depth; circumferential burns and distal perfusion."
      ],
      investigations: [
        "Significant burns: FBC, UEC, carboxyhaemoglobin (gas), glucose, ECG (electrical), X-rays for associated trauma."
      ],
      management: [
        "Cool with running water for 20 minutes if within 3 hours (no ice); keep the patient warm.",
        "Cover with cling film or non-adherent dressing; analgesia; tetanus.",
        "Major burns: fluids per burns unit formula, catheter, early discussion with the burns registrar (FSH 6152 2222) and retrieval.",
        "Minor burns: dressings and review; discuss with burns unit if not healing within about 10 days."
      ],
      redFlags: [
        "Airway involvement, large TBSA, full thickness, face/hands/feet/genitals/joints, circumferential, electrical or chemical, young children or elderly, suspected abuse."
      ],
      kalbarri: [
        "Campfire, BBQ and cooking burns in holiday-makers. Telehealth photos to the burns unit help decide on transfer."
      ],
      sources: [
        { title: "PCH ED guideline – Burns", url: "https://pch.health.wa.gov.au/For-health-professionals/Emergency-Department-Guidelines/Burns" },
        { title: "Fiona Stanley Hospital – State Adult Burns Service referral", url: "https://fionastanley.health.wa.gov.au/For-health-professionals/Refer-a-patient/Service-specific-referrals/State-Adult-Burns-Service-referrals" },
        { title: "HealthyWA – Burns first aid (State Burns Service)", url: "https://www.healthywa.wa.gov.au/Articles/A_E/Burns-first-aid" }
      ]
    },

    {
      id: "wounds",
      title: "Lacerations, wounds and fish hooks",
      category: "Environmental, bites & injury",
      tags: ["suturing", "tetanus", "fish hook", "wound infection"],
      overview: "Bread-and-butter rural work. Check for foreign bodies and tendon/nerve injury, consider contamination (especially water and marine), and get tetanus right.",
      approach: [
        "Mechanism, time since injury, contamination (soil, saltwater, freshwater, bites), hand dominance and occupation, tetanus history, immune status."
      ],
      exam: [
        "Neurovascular status distal to the wound, tendon function against resistance, explore the wound under good light and anaesthesia, check for foreign bodies."
      ],
      investigations: [
        "X-ray for glass or metal foreign bodies, or suspected fracture (may need transfer)."
      ],
      management: [
        "Irrigate well, debride, close primarily if clean and early; delayed closure for heavily contaminated wounds or bites.",
        "Tetanus: assess per the Australian Immunisation Handbook (tetanus-prone wound and vaccination history decide vaccine ± immunoglobulin).",
        "Fish hooks: choose a removal technique (retrograde, string-yank, needle-cover, advance-and-cut) based on hook type and site; refer for hooks in or near the eye.",
        "Antibiotics are not routine; consider for bites and water-contaminated wounds per eTG."
      ],
      redFlags: [
        "Tendon or nerve injury, arterial bleeding, joint penetration, hand infection spreading, wounds near the eye, high-pressure injection injuries."
      ],
      kalbarri: [
        "Fishing tourism makes hook injuries common. Keep wire cutters in the procedure room."
      ],
      sources: [
        { title: "Australian Immunisation Handbook – tetanus", url: "https://immunisationhandbook.health.gov.au" },
        { title: "Therapeutic Guidelines – Antibiotic (bites and water-related wounds)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "early-pregnancy",
      title: "Bleeding or pain in early pregnancy",
      category: "Women's health",
      tags: ["ectopic", "miscarriage", "beta-hCG", "Rh"],
      overview: "About one in four women have bleeding or pain in the first 12 weeks. The priority is excluding ectopic pregnancy, which can be life-threatening, especially without local ultrasound.",
      approach: [
        "LMP and gestation, amount of bleeding and clots, pain (unilateral, shoulder tip), dizziness or syncope, previous ectopic, tubal surgery, IVF, IUD in situ."
      ],
      exam: [
        "Vital signs (tachycardia can be the only early sign), abdomen (peritonism), speculum exam (os, products of conception) when appropriate."
      ],
      investigations: [
        "Urine and quantitative serum beta-hCG, FBC, group and antibody screen (Rh status).",
        "Pelvic ultrasound (transvaginal) is needed to locate the pregnancy. Arrange through Geraldton; serial beta-hCG if pregnancy of unknown location."
      ],
      management: [
        "Unstable or peritonitic: resuscitate and arrange urgent surgical retrieval.",
        "Stable: ultrasound pathway, clear safety-netting, follow-up of beta-hCG.",
        "RhD immunoglobulin per the current National Blood Authority guidance.",
        "Offer emotional support and follow-up; miscarriage is often a significant loss."
      ],
      redFlags: [
        "Haemodynamic instability, severe or unilateral pain, shoulder tip pain, syncope, heavy bleeding with clots."
      ],
      kalbarri: [
        "No local ultrasound means a stable patient with a positive test and pain still needs imaging soon. Plan the trip and give strict return advice."
      ],
      sources: [
        { title: "KEMH – Early Pregnancy Assessment Service (WA referral criteria)", url: "https://kemh.health.wa.gov.au/For-Health-Professionals/Gynaecology/Early-pregnancy" },
        { title: "WNHS patient information – Bleeding and/or pain in early pregnancy", url: "https://www.wnhs.health.wa.gov.au/~/media/HSPs/NMHS/Hospitals/WNHS/Documents/Patients-resources/Bleeding-and-or-pain-in-early-pregnancy.pdf" }
      ]
    },

    {
      id: "mh-crisis",
      title: "Mental health crisis and suicidal thoughts",
      category: "Mental health",
      tags: ["suicide", "self-harm", "risk", "Rurallink", "Mental Health Act"],
      overview: "Engage, assess safety, and use the support available: Rurallink after hours, the WACHS Mental Health Emergency Telehealth Service, and your local mental health team in hours.",
      approach: [
        "Listen first. Ask directly about suicidal thoughts, intent, plans, means and previous attempts; asking does not increase risk.",
        "Current stressors, substance use, protective factors, supports, access to firearms or medicines, psychosis or severe depression, intoxication."
      ],
      exam: [
        "Mental state examination; physical exam for self-harm injuries, overdose or medical causes (delirium, intoxication, withdrawal)."
      ],
      investigations: [
        "If overdose is possible: paracetamol level, ECG, glucose, UEC; contact WA Poisons (13 11 26)."
      ],
      management: [
        "Make the environment safe; don't leave a high-risk person alone.",
        "Collaborative safety plan, means restriction (medicines, firearms), involve supports with consent, clear follow-up.",
        "If the person needs involuntary assessment, follow the Mental Health Act 2014 (WA) processes with mental health service advice.",
        "Non-crisis follow-up: GP mental health treatment plan and psychological services (including telehealth)."
      ],
      redFlags: [
        "Clear plan or intent, recent attempt, access to lethal means, psychosis, severe agitation, intoxication, hopelessness, lack of supports."
      ],
      kalbarri: [
        "Small towns mean little anonymity. Discuss confidentiality and offer telehealth options.",
        "Rurallink: 1800 552 002 (after hours). 13YARN: 13 92 76. In an emergency, 000."
      ],
      sources: [
        { title: "Mental Health Commission WA – Rurallink", url: "https://www.mhc.wa.gov.au/getting-help/helplines/rurallink/" },
        { title: "Mental Health Commission WA – printable helplines (MHERL, Rurallink, 13YARN)", url: "https://www.mhc.wa.gov.au/awcontent/Web/Documents/2025/printable-helplines-poster.pdf" },
        { title: "WACHS – Mental Health Emergency Telehealth Service", url: "https://www.wacountry.health.wa.gov.au/News/2021/07/20/Mental-Health-Emergency-Telehealth-Service-celebrates-two-years-of-successful-operation" }
      ]
    },

    {
      id: "sore-throat",
      title: "Sore throat (and acute rheumatic fever prevention)",
      category: "Infection",
      tags: ["tonsillitis", "Strep A", "ARF", "RHD", "penicillin"],
      overview: "Most sore throats are viral and don't need antibiotics. The exception is people at high risk of acute rheumatic fever, who should be offered antibiotic treatment for sore throats (and skin sores). The ARF/RHD guideline was updated (edition 3.3, 2025).",
      approach: [
        "Determine ARF risk: Aboriginal and/or Torres Strait Islander people living in rural or remote settings, people living in ARF-endemic settings, and others with personal risk factors (e.g. prior ARF, age 5–20, recent residence in or travel to high-risk settings).",
        "Duration, fever, cough (suggests viral), trismus or drooling (quinsy), rash, immunosuppression."
      ],
      exam: [
        "Tonsils, uvula deviation, neck nodes, hydration, airway, skin sores."
      ],
      investigations: [
        "Throat swab where it will change management or for surveillance in high-risk groups."
      ],
      management: [
        "Low risk: symptomatic care, no antibiotics (avoid amoxicillin if EBV is possible: rash).",
        "High ARF risk: antibiotic treatment per the ARF/RHD guideline (benzathine benzylpenicillin G or a full oral penicillin course).",
        "Treat skin sores (impetigo) in high-risk patients too."
      ],
      redFlags: [
        "Stridor, drooling, trismus, unilateral swelling (quinsy), unable to swallow fluids, toxic appearance."
      ],
      kalbarri: [
        "Know your local Aboriginal community's risk context. Children with sore throats or skin sores may meet high-risk criteria even if they look well."
      ],
      sources: [
        { title: "RHDAustralia – Australian ARF/RHD guideline (edition 3.3, 2025)", url: "https://rhdaustralia.org.au/arf-rhd-guidelines/" },
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "uti",
      title: "Urinary tract infection",
      category: "Infection",
      tags: ["cystitis", "pyelonephritis", "UTI", "antibiotics"],
      overview: "Uncomplicated cystitis in non-pregnant women can usually be treated empirically. Men, pregnancy, children, catheters and systemic features need a different approach.",
      approach: [
        "Dysuria, frequency, urgency, haematuria, fever, rigors, loin pain, vaginal discharge (consider STI), pregnancy, recurrent infections, recent antibiotics."
      ],
      exam: [
        "Temperature, vital signs, renal angle tenderness, abdomen; prostate in men when indicated."
      ],
      investigations: [
        "Urine dipstick; MSU culture for men, pregnancy, children, pyelonephritis, recurrent or treatment failure.",
        "Older adults: don't treat asymptomatic bacteriuria; dipsticks are unreliable."
      ],
      management: [
        "Empirical antibiotic per eTG for uncomplicated cystitis (short course), adjusted to culture.",
        "Pyelonephritis: per eTG; IV therapy and admission/transfer if systemically unwell, vomiting or pregnant.",
        "Children with UTI need follow-up per RCH guidance."
      ],
      redFlags: [
        "Sepsis, pregnancy, obstruction or stones, men with systemic features, children under 3 months."
      ],
      kalbarri: [
        "Send cultures before antibiotics where you can. Courier timing affects turnaround, so collect early in the day."
      ],
      sources: [
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" },
        { title: "RCH Clinical Practice Guidelines – UTI (children)", url: "https://www.rch.org.au/clinicalguide/" }
      ]
    },

    {
      id: "cellulitis",
      title: "Cellulitis and skin infection",
      category: "Infection",
      tags: ["cellulitis", "abscess", "necrotising fasciitis", "Vibrio"],
      overview: "Common in summer, after insect bites, minor wounds and water exposure. Distinguish simple cellulitis and abscess from necrotising infection and from mimics (venous stasis dermatitis, gout, DVT).",
      approach: [
        "Portal of entry, water exposure (salt or fresh), diabetes, peripheral vascular disease, lymphoedema, immunosuppression, recurrent episodes, previous MRSA."
      ],
      exam: [
        "Mark the border; check for abscess (fluctuance), lymphangitis, systemic features, crepitus, pain out of proportion, bullae or skin necrosis."
      ],
      investigations: [
        "Usually clinical. Swab pus from abscesses; bloods and cultures if systemically unwell."
      ],
      management: [
        "Abscess: incision and drainage.",
        "Cellulitis: oral antibiotics per eTG for mild cases, IV if moderate–severe or failing; elevate and rest; review in 24–48 hours.",
        "Water-related wounds: eTG recommends additional cover for water-associated organisms. Check the current regimen."
      ],
      redFlags: [
        "Rapid spread, severe pain, systemic toxicity, crepitus, skin necrosis (necrotising fasciitis: urgent surgery), facial or periorbital cellulitis, hand infections."
      ],
      kalbarri: [
        "Marine and estuary exposure (Murchison River mouth, reef walking) is common. Ask every patient with cellulitis about water."
      ],
      sources: [
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "skin-check",
      title: "Skin lesion / skin cancer assessment",
      category: "Skin",
      tags: ["melanoma", "BCC", "SCC", "dermoscopy", "excision"],
      overview: "Australia has the highest melanoma incidence in the world, and keratinocyte cancers are the most common cancers here. Expect a lot of skin work on the sunny WA coast.",
      approach: [
        "New or changing lesion, symptoms (bleeding, itch), personal or family history of melanoma, multiple naevi, immunosuppression, outdoor occupation, sunburn history."
      ],
      exam: [
        "Full skin examination with good light and dermoscopy; 'ugly duckling' sign; regional lymph nodes for suspected melanoma or SCC."
      ],
      investigations: [
        "Suspected melanoma: complete excisional biopsy with a narrow (about 2 mm) margin for diagnosis; avoid shave biopsy of suspicious pigmented lesions.",
        "Punch or shave biopsy is appropriate for many suspected keratinocyte cancers to confirm diagnosis."
      ],
      management: [
        "Definitive margins and pathway according to histology per Cancer Council guidelines.",
        "Field treatment for actinic keratoses (cryotherapy, topical agents).",
        "Sun protection advice; surveillance schedule by risk.",
        "Refer: melanoma beyond in situ, high-risk SCC, lesions on difficult sites you aren't trained for."
      ],
      redFlags: [
        "Rapidly growing nodule (nodular melanoma or SCC), lesion in an immunosuppressed patient, palpable nodes, perineural symptoms."
      ],
      kalbarri: [
        "A good procedure setup (nurse assist, dedicated sessions) makes skin work efficient and is valuable for patients who would otherwise travel."
      ],
      sources: [
        { title: "Cancer Council – Clinical practice guidelines for the diagnosis and management of melanoma", url: "https://cancer.org.au/clinical-guidelines/skin-cancer/melanoma" },
        { title: "Cancer Council – Clinical practice guidelines for keratinocyte cancer", url: "https://cancer.org.au/clinical-guidelines/skin-cancer/keratinocyte-cancer" }
      ]
    },

    {
      id: "eye",
      title: "Red eye and eye injury",
      category: "Eye & ENT",
      tags: ["foreign body", "chemical", "flash burn", "acute glaucoma", "visual acuity"],
      overview: "Visual acuity is the vital sign of the eye: record it every time. The NSW ACI Eye Emergency Manual (3rd edition, December 2023) and app are written for ED staff and rural GPs.",
      approach: [
        "Mechanism (hammering metal = high-velocity foreign body, chemical, UV/welding), pain vs grittiness, photophobia, discharge, contact lens wear, vision change, halos, headache and vomiting."
      ],
      exam: [
        "Visual acuity each eye, pupils (shape and reaction), fluorescein with blue light, eversion of upper lid, anterior chamber (hyphaema, hypopyon), fundus where possible."
      ],
      investigations: [
        "Usually clinical; X-ray/CT orbit if intraocular foreign body suspected (transfer)."
      ],
      management: [
        "Chemical injury: irrigate immediately and copiously before anything else; check pH.",
        "Corneal foreign body: remove superficial ones if trained; treat abrasion; contact lens wearers need cover for Pseudomonas.",
        "Penetrating injury: shield (no pressure), no drops, antiemetic, urgent ophthalmology.",
        "Acute angle closure: urgent treatment and ophthalmology via ETS."
      ],
      redFlags: [
        "Reduced acuity, severe pain, chemical injury, penetrating injury, irregular pupil, hyphaema, contact lens with corneal ulcer, painful red eye with vomiting."
      ],
      kalbarri: [
        "No local ophthalmology: phone photos through a slit lamp or phone adaptor help telehealth review."
      ],
      sources: [
        { title: "NSW ACI – Eye Emergency Manual (3rd edition, Dec 2023)", url: "https://aci.health.nsw.gov.au/__data/assets/pdf_file/0013/155011/eye_manual.pdf" },
        { title: "NSW ACI – Eye emergency app", url: "https://aci.health.nsw.gov.au/networks/ophthalmology/eye-emergency-app" }
      ]
    },

    {
      id: "ear",
      title: "Ear pain (otitis externa and otitis media)",
      category: "Eye & ENT",
      tags: ["swimmer's ear", "otitis media", "mastoiditis"],
      overview: "Swimmer's ear (otitis externa) is common in a beach town; otitis media is common in young children, and Aboriginal children have higher rates of chronic and suppurative disease.",
      approach: [
        "Swimming, ear canal trauma (cotton buds), discharge, hearing loss, fever, diabetes or immunosuppression, recurrent infections."
      ],
      exam: [
        "Tragal tenderness and canal oedema (OE), tympanic membrane (bulging, perforation), mastoid tenderness, facial nerve, hearing."
      ],
      investigations: [
        "Swab if chronic discharge, treatment failure or immunosuppressed."
      ],
      management: [
        "Otitis externa: aural toilet, topical antibiotic-steroid drops per eTG, wick if canal swollen shut, keep dry.",
        "Acute otitis media: analgesia; antibiotics selectively per eTG (e.g. young children, bilateral, discharge, high-risk groups).",
        "Chronic suppurative otitis media: dry mopping and topical therapy per guidelines; ENT referral."
      ],
      redFlags: [
        "Malignant (necrotising) otitis externa in older diabetics (severe pain, granulation tissue, cranial nerve palsy), mastoiditis, facial palsy, intracranial signs."
      ],
      kalbarri: [
        "Summer swimming makes OE common. Educate on ear drying and avoiding cotton buds."
      ],
      sources: [
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "back-pain",
      title: "Acute low back pain",
      category: "Musculoskeletal",
      tags: ["red flags", "cauda equina", "imaging", "opioids"],
      overview: "The ACSQHC Low Back Pain Clinical Care Standard focuses on screening for serious pathology, avoiding routine imaging, and promoting activity and non-drug management, with cautious opioid use.",
      approach: [
        "Screen for serious causes: cauda equina symptoms (saddle anaesthesia, bladder or bowel dysfunction), cancer history, fever or IV drug use (infection), trauma or osteoporosis (fracture), AAA (older, pulsatile mass), progressive neurology."
      ],
      exam: [
        "Neurological exam of lower limbs, straight leg raise, saddle sensation; post-void residual if retention is suspected; abdominal exam (AAA)."
      ],
      investigations: [
        "No imaging for non-specific low back pain without red flags. Urgent MRI (transfer) for suspected cauda equina."
      ],
      management: [
        "Reassurance, stay active, heat, physiotherapy-guided exercise; simple analgesia/NSAID where appropriate.",
        "Avoid routine opioids; if used, short course with review.",
        "Safety-net for red flag symptoms."
      ],
      redFlags: [
        "Saddle anaesthesia, urinary retention or incontinence, progressive weakness, fever, cancer history, significant trauma, older patient with new severe pain."
      ],
      kalbarri: [
        "Suspected cauda equina needs same-day MRI, which means urgent transfer. Don't wait to see if it settles."
      ],
      sources: [
        { title: "ACSQHC – Clinical care standards (Low Back Pain)", url: "https://www.safetyandquality.gov.au/standards/clinical-care-standards" }
      ]
    },

    {
      id: "hot-joint",
      title: "Acute hot swollen joint",
      category: "Musculoskeletal",
      tags: ["septic arthritis", "gout", "aspiration"],
      overview: "Septic arthritis until proven otherwise. It can destroy a joint within days. Gout is common but shouldn't be assumed.",
      approach: [
        "Onset, trauma, previous gout, fever, skin breaks, prosthetic joint, immunosuppression, IV drug use, sexual history (gonococcal)."
      ],
      exam: [
        "Effusion, warmth, range of movement (pseudoparalysis in children), skin over joint, other joints, tophi, temperature."
      ],
      investigations: [
        "Joint aspiration for Gram stain, culture and crystals before antibiotics where possible (may require transfer); FBC, CRP, urate (can be normal in acute gout), blood cultures."
      ],
      management: [
        "Suspected septic arthritis: antibiotics per eTG after aspiration and cultures, and urgent orthopaedic referral/transfer.",
        "Gout: NSAID, colchicine (low dose) or corticosteroid per eTG; don't start urate-lowering therapy acutely without a plan."
      ],
      redFlags: [
        "Fever, systemically unwell, prosthetic joint, child refusing to weight-bear, inability to move the joint."
      ],
      kalbarri: [
        "If aspiration skills or a lab are not available promptly, transfer rather than treat blindly."
      ],
      sources: [
        { title: "Therapeutic Guidelines – Rheumatology / Antibiotic (eTG complete)", url: "https://www.tg.org.au" },
        { title: "RCH Clinical Practice Guidelines – bone and joint infection (children)", url: "https://www.rch.org.au/clinicalguide/" }
      ]
    },

    {
      id: "hypertension",
      title: "Hypertension (diagnosis and management)",
      category: "Chronic disease",
      tags: ["blood pressure", "ABPM", "CVD risk"],
      overview: "The current national adult guideline dates from 2016 (Heart Foundation); an updated guideline is in development with publication expected in 2026. Use out-of-clinic measurement to confirm diagnosis and absolute CVD risk to guide treatment.",
      approach: [
        "Confirm with home or ambulatory BP monitoring if clinic BP is 140/90 or above.",
        "Assess absolute CVD risk with the Australian CVD risk calculator (2023 guideline), and look for end-organ damage and secondary causes (e.g. primary aldosteronism in early-onset, resistant or hypokalaemic hypertension)."
      ],
      exam: [
        "Correct cuff size, both arms, BMI and waist, heart, pulses, fundi if severe."
      ],
      investigations: [
        "UEC/eGFR, urine albumin-creatinine ratio, lipids, glucose/HbA1c, ECG."
      ],
      management: [
        "Lifestyle: salt reduction, weight, activity, alcohol, smoking.",
        "Medication guided by absolute risk and BP level, per guideline; targets individualised (lower targets in selected high-risk patients with monitoring).",
        "Watch for the updated 2026 guideline and adjust."
      ],
      redFlags: [
        "Very high BP with symptoms or end-organ injury (hypertensive emergency: chest pain, neuro signs, AKI, pulmonary oedema, pregnancy with pre-eclampsia features)."
      ],
      kalbarri: [
        "Home BP monitoring suits patients who live out of town, and reduces visits."
      ],
      sources: [
        { title: "Heart Foundation – Hypertension clinical information and guidelines", url: "https://www.heartfoundation.org.au/for-professionals/hypertension" },
        { title: "MJA – Guideline for the diagnosis and management of hypertension in adults 2016", url: "https://www.mja.com.au/journal/2016/205/2/guideline-diagnosis-and-management-hypertension-adults-2016" }
      ]
    },

    {
      id: "t2dm",
      title: "Type 2 diabetes review",
      category: "Chronic disease",
      tags: ["HbA1c", "cycle of care", "SGLT2", "GLP-1", "kidney"],
      overview: "The RACGP/Diabetes Australia handbook (2024 edition, updated August 2025) is the GP reference, including newer agents such as combined GIP/GLP-1 receptor agonists.",
      approach: [
        "Glycaemia, hypos, weight, CVD and kidney disease status, feet, eyes, mental health, sleep, medicines adherence and cost."
      ],
      exam: [
        "BP, weight/waist, feet (sensation, pulses, skin), injection sites, signs of complications."
      ],
      investigations: [
        "HbA1c, lipids, UEC/eGFR, urine ACR; retinal screening on schedule."
      ],
      management: [
        "Individualise targets; follow the handbook's management algorithm, prioritising agents with cardiorenal benefit where indicated.",
        "Annual cycle of care; GP management plan and team care arrangements (MBS) for allied health.",
        "Sick day plan, especially for SGLT2 inhibitor users."
      ],
      redFlags: [
        "Foot ulcer or infection, rapid eGFR decline, recurrent hypoglycaemia, symptomatic hyperglycaemia with ketones."
      ],
      kalbarri: [
        "Visiting diabetes educator, podiatry and retinal screening schedules matter. Find out when they visit and build recalls around them."
      ],
      sources: [
        { title: "RACGP – Management of type 2 diabetes: A handbook for general practice", url: "https://www.racgp.org.au/clinical-resources/clinical-guidelines/key-racgp-guidelines/view-all-racgp-guidelines/management-of-type-2-diabetes/introduction" },
        { title: "RACGP – Updates in this edition (Aug 2025)", url: "https://www.racgp.org.au/clinical-resources/clinical-guidelines/key-racgp-guidelines/view-all-racgp-guidelines/management-of-type-2-diabetes/updates-in-this-edition" }
      ]
    },

    {
      id: "vertigo",
      title: "Dizziness and vertigo",
      category: "Acute & emergency",
      tags: ["BPPV", "vestibular neuritis", "posterior stroke", "HINTS"],
      overview: "Most vertigo is peripheral (BPPV, vestibular neuritis), but posterior circulation stroke can mimic it. Structure your assessment by timing and triggers.",
      approach: [
        "Episodic triggered by head position (BPPV), acute continuous (neuritis vs stroke), recurrent spontaneous (Ménière's, vestibular migraine).",
        "Vascular risk factors, headache, neck pain (dissection), other neuro symptoms (diplopia, dysarthria, dysphagia, ataxia, numbness)."
      ],
      exam: [
        "Nystagmus, gait (inability to walk unaided is concerning), cerebellar signs, cranial nerves, Dix-Hallpike for positional symptoms; HINTS exam only in acute continuous vertigo with nystagmus and if trained."
      ],
      investigations: [
        "Glucose, ECG (arrhythmia presenting as dizziness), lying and standing BP. Imaging for suspected central cause means transfer."
      ],
      management: [
        "BPPV: repositioning manoeuvre (e.g. Epley for posterior canal).",
        "Vestibular neuritis: short-term symptomatic treatment, early mobilisation.",
        "Suspected central cause: manage as stroke (time-critical)."
      ],
      redFlags: [
        "Can't walk, new neurological signs, severe headache or neck pain, vertical or direction-changing nystagmus, vascular risk with acute continuous vertigo."
      ],
      kalbarri: [
        "In a tourist town, many patients don't have a baseline. Have a low threshold to discuss acute continuous vertigo via ETS."
      ],
      sources: [
        { title: "Stroke Foundation – Living Clinical Guidelines (InformMe)", url: "https://informme.org.au" },
        { title: "NSW ACI Emergency Care Institute – clinical tools", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    }
  ]
};
