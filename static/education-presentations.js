/*
 * Vivid Medi – "Approaching common presentations" (Education > Resources).
 * Concise teaching outlines for a GP/rural generalist registrar working in Kalbarri, WA (MM6).
 * Educational only: confirm doses and thresholds against the linked source, eTG and local WACHS policy,
 * and get senior/ETS advice for unwell patients. Sources checked on the `reviewed` date.
 * Fields: patho, keyFacts (numbers/scores/doses), approach, exam, investigations, management,
 *         redFlags, pearls, kalbarri, procedures (ids in education-procedures.js), sources.
 */
window.VIVID_PRESENTATIONS = {
  reviewed: "2026-12-20",

  kalbarri: {
    title: "Kalbarri quick reference",
    points: [
      "Kalbarri Health Centre (WACHS), 5 Kaiber St: 24-hour emergency service, generally nurse-led with local GP on-call cover. Confirm the roster, what POC testing (e.g. i-STAT), drugs and antivenom are stocked, and observation-bed capacity.",
      "WACHS Emergency Telehealth Service (ETS): 24/7 video emergency specialists. 1800 422 190.",
      "WA Poisons Information Centre (toxicology, antivenom advice): 13 11 26.",
      "Nearest regional hospital: Geraldton, about 2 hours by road. Assume no CT or formal ultrasound in town. Imaging, surgery or specialist care means road ambulance or RFDS. Start transfer planning early.",
      "Mental health after hours: Rurallink 1800 552 002 (4.30pm–8.30am weeknights, 24 h weekends and public holidays). 13YARN 13 92 76.",
      "Environment: January mean maximum about 33°C in town; gorges hotter with radiant heat, no drinking water and no mobile reception. Expect heat illness, dehydration, falls, snakebite, fishing and marine injuries.",
      "WACHS stocks antivenom by region; coastal fishing and tourism sites may also hold marine antivenom. Check exactly what Kalbarri holds before you need it."
    ],
    sources: [
      { title: "Healthdirect – Kalbarri Health Centre emergency department service", url: "https://www.healthdirect.gov.au/australian-health-services/healthcare-service/kalbarri-6536-wa/kalbarri-health-centre/emergency-department-service/f598fe5f-04d0-1411-e6ed-131d7eecc555" },
      { title: "WACHS – Emergency Telehealth Service", url: "https://www.wacountry.health.wa.gov.au/Our-patients/Telehealth/Emergency-Telehealth-Service" },
      { title: "WACHS Snakebite Management Guideline (v7.03, 2024)", url: "https://www.wacountry.health.wa.gov.au/~/media/WACHS/Documents/About-us/Policies/Snakebite-Management-Guideline.pdf" },
      { title: "Mental Health Commission WA – Rurallink", url: "https://www.mhc.wa.gov.au/getting-help/helplines/rurallink/" },
      { title: "WA Government – Kalbarri National Park heat and water warning", url: "https://www.wa.gov.au/government/media-statements/McGowan%20Labor%20Government/Take-care-in-WA%27s-national-parks-20181031" }
    ]
  },

  categories: [
    "General practice", "Veterans & military health", "Cardiorespiratory", "Acute & emergency", "Paediatrics", "Environmental, bites & injury",
    "Women's health", "Mental health", "Infection", "Skin", "Eye & ENT", "Musculoskeletal", "Chronic disease"
  ],

  items: [
    // ===================== Veterans & military health =====================
    {
      id: "veterans-general-practice",
      title: "Caring for veterans in general practice",
      category: "Veterans & military health",
      tags: ["veteran", "ADF", "DVA", "Open Arms", "Veteran Card", "Gold Card", "White Card", "PAMT", "moral injury", "transition", "Veterans Health Check", "RPBS"],
      overview: "Veteran-centred general practice starts by identifying service history, listening respectfully and understanding transition, family context and DVA access. Military service is clinically important context, not a diagnosis.",
      keyFacts: [
        "Ask directly and routinely when relevant: “Have you ever served in the Australian Defence Force?” A useful follow-up is “Tell me about your service.”",
        "Transition from Defence can involve an abrupt loss of structure, identity, community and established healthcare supports. Distress, trauma or moral injury may become more apparent after discharge, including years later.",
        "A one-off Veterans’ Health Check is available to former ADF members, including eligible reservists, with at least one day of continuous full-time service. An annual Veterans’ Health Check is available to eligible people who transitioned after 30 June 2019, generally for the first 5 years after transition.",
        "Veteran Card – All Conditions funds clinically necessary treatment for all medical conditions in Australia. Veteran Card – Specific Conditions funds treatment for accepted conditions and can also include specified non-liability healthcare depending on eligibility.",
        "When billing treatment to a Veteran Card, DVA provider arrangements do not allow a gap fee. Confirm the card type and, for Specific Conditions, the accepted conditions before treatment.",
        "Open Arms provides free, confidential, military-aware mental health and wellbeing support. It is available 24/7 on 1800 011 046; eligible veterans and family members can self-refer, or a GP can refer with consent.",
        "Provisional Access to Medical Treatment (PAMT) can fund treatment for specified claimed conditions before DVA has determined liability. Current PAMT registration is available for eligible claims lodged by 30 June 2027, with treatment access to 31 December 2027 or claim determination, whichever occurs first."
      ],
      approach: [
        "Service history: Navy, Army or Air Force; role and trade; length and period of service; postings and deployments where relevant; occupational exposures; injuries or illnesses during service.",
        "Transition: when and how the patient left Defence, how the transition went, current employment, housing, relationships, social connection, sense of purpose and connection with former colleagues or the veteran community.",
        "Health context: chronic pain, sleep, hearing, musculoskeletal problems, alcohol or other substances, mood, anxiety, trauma symptoms, anger or irritability, relationship strain and suicide risk.",
        "DVA context: ask whether the patient has a Veteran Card, what type, what accepted conditions are listed, whether claims are in progress, and which DVA or ex-service supports are already involved.",
        "Do not interrogate a patient about traumatic events or assume every veteran has PTSD. Ask only for the detail needed to understand the presentation and provide care.",
        "Some patients may be cautious about discussing service details. Reassure them that you usually do not need operationally sensitive information to treat the health problem in front of you."
      ],
      exam: [
        "Examination remains complaint-driven. Veteran status changes the clinical context and differential, not the fundamentals of examination.",
        "For mental health presentations, include mental state examination, function, substance use and a direct assessment of suicide and self-harm risk."
      ],
      investigations: [
        "Investigate according to the presenting problem rather than attributing symptoms to military service.",
        "Use a Veterans’ Health Check when eligible to structure a broader review of physical and psychological health and identify issues requiring follow-up."
      ],
      management: [
        "Prioritise continuity and trust. Important service-related, psychological or transition issues may emerge over several consultations rather than at the first visit.",
        "Offer the one-off or annual Veterans’ Health Check when eligible and use the visit to address preventive care, physical health, mental health and social supports.",
        "Check Veteran Card coverage before arranging DVA-funded care. For Specific Conditions holders, confirm that the treatment is for an accepted or otherwise eligible condition.",
        "Use Open Arms for counselling, peer support, relationship support and group programs; patients can contact the service themselves or be referred with consent.",
        "Where a compensation claim is pending, check whether PAMT or another DVA treatment pathway allows care to start before the liability decision.",
        "Use mainstream services as well as veteran-specific services. DVA status should broaden access options, not delay clinically necessary care."
      ],
      redFlags: [
        "Suicidal intent or plan, severe self-neglect, psychosis, mania, severe intoxication or withdrawal, escalating violence or inability to maintain immediate safety: arrange same-day emergency or mental health assessment.",
        "Do not explain new physical symptoms solely through trauma, chronic pain or service history; investigate acute and serious pathology in the usual way.",
        "If DVA eligibility or coverage is uncertain, clarify it rather than promising that DVA will fund a service."
      ],
      pearls: [
        "The most useful first intervention is often simply recognising that the patient served and showing genuine interest in what that experience meant to them.",
        "Military culture may value self-reliance, stoicism and functioning despite discomfort. These can be strengths but may also contribute to delayed help-seeking.",
        "Partners and family members can be central to recognising deterioration and supporting recovery; involve them when appropriate and with the veteran’s consent.",
        "Moral injury is related to, but not synonymous with, PTSD. It describes distress associated with experiences that conflict deeply with a person’s moral or ethical beliefs.",
        "You do not need to be a military-medicine expert to provide good veteran care: identify, ask, listen, assess and connect."
      ],
      kalbarri: [
        "In a remote setting, identify veteran status early because DVA coverage may materially change access to mental health, allied health, travel and medication support.",
        "Open Arms can provide national telephone and telehealth support, which is particularly useful when local counselling options are limited.",
        "For complex physical or mental health needs, combine local GP continuity with WACHS/telehealth services and veteran-specific referral pathways rather than waiting for a single local service to provide everything.",
        "For prescriptions funded through DVA, confirm the patient’s Veteran Card and use the Repatriation Pharmaceutical Benefits Scheme (RPBS) where applicable."
      ],
      procedures: [],
      sources: [
        { title: "ACRRM RG Life Hacks – Caring for Veterans in General Practice (34 min)", url: "https://acrrmlifehacks.podbean.com/e/caring-for-veterans-in-general-practice/" },
        { title: "DVA – Veterans’ Health Check", url: "https://www.dva.gov.au/what-we-help-with/health-support/veterans-health-check" },
        { title: "DVA – Veteran Card", url: "https://www.dva.gov.au/access-benefits/veteran-card" },
        { title: "DVA – Veteran Cards, prior approval and referrals (providers)", url: "https://www.dva.gov.au/providers/veteran-cards-prior-approval-and-referrals" },
        { title: "Open Arms – Veterans & Families Counselling", url: "https://www.openarms.gov.au/" },
        { title: "DVA – Provisional Access to Medical Treatment (PAMT)", url: "https://www.dva.gov.au/access-benefits/claims-and-compensation-for-illness-or-injury/get-treatment-while-you-wait-on-a-claim-pamt" }
      ]
    },

    // ===================== General practice (clinic) =====================
    {
      id: "gp-chronic-care",
      title: "Chronic condition plans, health assessments and Medicare",
      category: "General practice",
      tags: ["GPCCMP", "965", "967", "MyMedicare", "715", "75+ health assessment", "allied health", "DMMR", "billing"],
      overview: "The structured chronic care work that underpins Australian general practice: a GP chronic condition management plan (GPCCMP), regular reviews, allied health referrals and targeted health assessments.",
      keyFacts: [
        "From 1 July 2025 the GPMP (721) and TCA (723) were replaced by one GP chronic condition management plan: prepare with item 965 (video 92029) and review with item 967 (video 92030), up to every 3 months if clinically relevant.",
        "Patients registered in MyMedicare must have the plan done at their registered practice; patients not registered can get it from their usual GP.",
        "Plans made before 1 July 2025 keep working (and their allied health referrals stay valid) until 30 June 2027; from 1 July 2027 a GPCCMP is required for allied health and DMMR access.",
        "A plan gives up to 5 Medicare-rebated individual allied health services per calendar year (physio, podiatry, dietitian, diabetes educator, psychologist and others).",
        "Health assessments: 715 for Aboriginal and Torres Strait Islander people (any age, yearly); 75+ assessment (701–707 by length) yearly; 45–49 assessment for people at risk of chronic disease.",
        "Domiciliary medication management review (DMMR, item 900) by a pharmacist suits patients on many medicines, after hospital discharge or with falls or confusion."
      ],
      approach: [
        "Who qualifies: a chronic or terminal condition present (or likely) for 6 months or more, e.g. diabetes, CKD, asthma/COPD, heart disease, arthritis, chronic pain, mental illness.",
        "Agree goals with the patient in their words, list the actions (patient, GP, practice nurse, allied health) and set the review date before they leave.",
        "Use the practice nurse for data collection (weight, BP, foot check, ACR, immunisations) to make the GP time count."
      ],
      management: [
        "Set up recalls: 3-monthly reviews for unstable conditions, at least yearly for stable ones; a cycle-of-care checklist for diabetes.",
        "Write allied health referrals as the plan requires (referral letter with relevant history and the plan goals).",
        "Combine with a 715 or 75+ assessment where eligible; immunisations, cancer screening and falls risk fit naturally into the same visit.",
        "Document consent and that the patient received a copy of the plan."
      ],
      redFlags: [
        "Don't let the plan replace clinical review: deterioration (falling eGFR, rising HbA1c, new symptoms) needs action, not just the next scheduled review.",
        "Medicare compliance: claim only what you have done and documented; check item descriptors when in doubt."
      ],
      pearls: [
        "Billing well is part of good care: an unplanned 30-minute consult for a complex patient often fits better as a plan review plus a standard item for the acute problem (if genuinely separate).",
        "A one-page plan the patient actually reads beats a templated 8-page document."
      ],
      kalbarri: [
        "Allied health is thin locally: use telehealth allied health, visiting WACHS Midwest services and Geraldton providers; PATS can help with travel for specialist visits.",
        "Chronic care plans are how you keep remote patients engaged between Geraldton or Perth specialist reviews."
      ],
      procedures: [],
      sources: [
        { title: "Services Australia – GP chronic condition management plans (MBSM12)", url: "https://hpe.servicesaustralia.gov.au/html/mbs/mbsm12.htm" },
        { title: "RACGP – 1 July 2025 MBS updates", url: "https://www.racgp.org.au/running-a-practice/practice-resources/medicare/medicare-benefits-schedule/1-july-2025-mbs-updates" },
        { title: "MBS Online", url: "https://www.mbsonline.gov.au/" }
      ]
    },

    {
      id: "cvd-risk",
      title: "Cardiovascular risk assessment and lipids",
      category: "General practice",
      tags: ["Aus CVD Risk Calculator", "Heart Health Check", "statin", "lipids", "absolute risk", "Lp(a)"],
      overview: "Treat absolute cardiovascular risk, not single numbers. The 2023 Australian guideline and its calculator (based on PREDICT) replaced the old Framingham chart.",
      keyFacts: [
        "Assess CVD risk in people aged 45–79 without known CVD (from 30 for Aboriginal and Torres Strait Islander people; from 35 for people with diabetes).",
        "5-year risk categories: high ≥10%, intermediate 5 to <10%, low <5%.",
        "Already high risk without calculation: known CVD, diabetes with microalbuminuria or eGFR <45, moderate–severe CKD, familial hypercholesterolaemia, very high BP (≥160/100) or total cholesterol >7.5.",
        "Reclassifying factors can move people up a category: family history of premature CVD, coronary artery calcium score, severe mental illness, South Asian/Middle Eastern/Māori/Pacific background, eGFR or ACR abnormalities.",
        "High risk: lifestyle plus BP-lowering and lipid-lowering treatment unless contraindicated. Intermediate: consider treatment, guided by preferences and reclassifying factors. Low: lifestyle.",
        "Statins lower events by about 20–25% per 1 mmol/L fall in LDL; ezetimibe is the usual add-on."
      ],
      approach: [
        "Smoking, diabetes, BP, lipids, eGFR/ACR, family history, ethnicity, weight, activity, alcohol.",
        "Explain risk in plain numbers (e.g. 12 out of 100 people like you would have a heart attack or stroke in 5 years)."
      ],
      investigations: [
        "Fasting not required for lipids; HbA1c, eGFR, urine ACR; consider coronary artery calcium score (not Medicare-rebated) when it would change the decision in intermediate risk.",
        "Lipoprotein(a) once in a lifetime is increasingly recommended, especially with premature CVD in the family."
      ],
      management: [
        "Lifestyle: stop smoking, Mediterranean-style diet, 150–300 min/week activity, alcohol limits.",
        "Statin: start at moderate–high intensity, recheck lipids and LFTs at 6–8 weeks; muscle symptoms often settle with a different statin or alternate-day dosing.",
        "Treat BP to target (usually <130/80 when tolerated in high risk).",
        "Repeat risk assessment every 2 years for low risk, yearly for intermediate."
      ],
      redFlags: [
        "LDL ≥5 mmol/L or tendon xanthomata: think familial hypercholesterolaemia and screen relatives.",
        "Triglycerides >10 mmol/L: pancreatitis risk; look for secondary causes."
      ],
      pearls: [
        "The calculator underestimates risk in Aboriginal and Torres Strait Islander people unless you apply the guideline's adjustment.",
        "Book a dedicated longer consult (or combine with a health assessment) so the risk talk isn't rushed."
      ],
      kalbarri: [
        "Point-of-care lipids and HbA1c (if available) let you complete the assessment in one visit for patients who travel far."
      ],
      procedures: [],
      sources: [
        { title: "Australian Guideline and Calculator for Assessing and Managing CVD Risk (2023)", url: "https://www.cvdcheck.org.au/" },
        { title: "Heart Foundation – health professionals", url: "https://www.heartfoundation.org.au/" }
      ]
    },

    {
      id: "heart-failure-gp",
      title: "Heart failure in general practice",
      category: "General practice",
      tags: ["HFrEF", "HFpEF", "BNP", "echo", "SGLT2 inhibitor", "four pillars"],
      overview: "Suspect it in breathless, fatigued or oedematous older patients; confirm with BNP and echo; for reduced ejection fraction start the four foundation drugs early.",
      keyFacts: [
        "Types: HFrEF (LVEF ≤40%), HFmrEF (41–49%), HFpEF (≥50%).",
        "HFrEF 'four pillars': ACE inhibitor/ARB or sacubitril-valsartan, a heart-failure beta-blocker (bisoprolol, carvedilol, metoprolol succinate, nebivolol), mineralocorticoid antagonist (spironolactone/eplerenone) and an SGLT2 inhibitor (dapagliflozin/empagliflozin).",
        "SGLT2 inhibitors also help HFpEF; loop diuretics are for congestion only, at the lowest effective dose.",
        "A normal BNP/NT-proBNP makes heart failure unlikely in an untreated breathless patient."
      ],
      approach: [
        "Breathlessness, orthopnoea, PND, ankle swelling, weight gain, exercise tolerance; cause: ischaemia, hypertension, AF, valve disease, alcohol, thyroid."
      ],
      exam: ["JVP, crackles, oedema, displaced apex, murmurs, AF, weight and BP (lying/standing)."],
      investigations: ["ECG, BNP/NT-proBNP, FBC, UEC, LFT, TSH, iron studies, HbA1c, lipids, chest X-ray, echo."],
      management: [
        "Start or uptitrate one drug every 2 weeks as BP, potassium and renal function allow; check UEC 1–2 weeks after each RAAS or MRA change.",
        "Daily weights with a diuretic action plan; fluid advice individualised; influenza, COVID and pneumococcal vaccines.",
        "Iron deficiency (ferritin <100, or 100–299 with TSAT <20%) in HFrEF: IV iron improves symptoms.",
        "Refer to a heart failure service or cardiac rehab; AF anticoagulation where indicated."
      ],
      redFlags: [
        "Rest breathlessness, hypotension, rising creatinine with congestion, syncope, new arrhythmia: same-day review or ED.",
        "Avoid NSAIDs, non-dihydropyridine CCBs (in HFrEF), glitazones."
      ],
      pearls: [
        "Creatinine may rise up to 30% after starting ACEi/ARB/ARNI or SGLT2i; that alone isn't a reason to stop.",
        "Dapagliflozin and empagliflozin are PBS-listed for HFrEF regardless of diabetes."
      ],
      kalbarri: [
        "Echo is in Geraldton: request early; telehealth cardiology and the WACHS heart failure nurse can share titration."
      ],
      procedures: [],
      sources: [
        { title: "NHFA/CSANZ – Australian heart failure guidelines (2018)", url: "https://doi.org/10.1016/j.hlc.2018.06.1042" },
        { title: "Heart Foundation", url: "https://www.heartfoundation.org.au/" }
      ]
    },

    {
      id: "depression-anxiety",
      title: "Depression and anxiety in general practice",
      category: "General practice",
      tags: ["mental health treatment plan", "2700", "2715", "Better Access", "K10", "PHQ-9", "GAD-7", "SSRI", "safety plan"],
      overview: "The commonest mental health work in general practice: assess properly, ask about suicide, match care to severity, and use Medicare-supported psychology.",
      keyFacts: [
        "GP mental health treatment plan: items 2700/2701 (without mental health skills training), 2715/2717 (with training), by length. Review with 2712.",
        "Better Access gives up to 10 Medicare-rebated individual psychological sessions per calendar year (referral in blocks, with a GP review after the first block).",
        "Screening tools: K10, PHQ-9 (depression), GAD-7 (anxiety), EPDS (perinatal).",
        "Mild depression: psychological therapy (including digital CBT) first; moderate–severe: therapy plus an antidepressant.",
        "First-line antidepressants: SSRIs (e.g. sertraline, escitalopram) or SNRIs; review at 2–4 weeks; continue 6–12 months after remission before a slow taper."
      ],
      approach: [
        "Mood, anhedonia, sleep, appetite, concentration, worry, panic, function; alcohol and drug use; trauma; physical causes.",
        "Ask directly about suicidal thoughts, plans, means and protective factors; ask about domestic violence.",
        "Bipolar screen before starting an antidepressant (past mania/hypomania, family history)."
      ],
      investigations: ["When indicated: FBC, TSH, B12/folate, iron studies, UEC/LFT, HbA1c; check medicines (steroids, isotretinoin, beta-blockers)."],
      management: [
        "Psychoeducation, sleep, activity, alcohol reduction, social connection.",
        "Psychology via treatment plan or digital programs (MindSpot, THIS WAY UP) when waits are long.",
        "Collaborative safety plan for anyone with suicidal thoughts; restrict means; involve supports with consent.",
        "Warn about early activation, GI upset and sexual side effects; under-25s need closer monitoring for suicidality on starting.",
        "Refer to psychiatry for diagnostic doubt, bipolar, psychosis, treatment resistance (two adequate trials) or high risk."
      ],
      redFlags: [
        "Suicidal plan or intent, psychosis, severe self-neglect, mania, perinatal severe illness: same-day mental health assessment.",
        "Serotonin syndrome with combinations (tramadol, triptans, St John's wort)."
      ],
      pearls: [
        "Many patients prefer to start with one practical step; book the follow-up before they leave.",
        "Discontinuation symptoms are common with paroxetine and venlafaxine; taper slowly."
      ],
      kalbarri: [
        "Telehealth psychology and the WACHS Midwest Mental Health service fill local gaps; rural telehealth psychology is Medicare-rebated.",
        "Crisis contacts: RuralLink (WA after-hours mental health, rural) 1800 552 002, Lifeline 13 11 14, 13YARN 13 92 76 for Aboriginal people."
      ],
      procedures: [],
      sources: [
        { title: "Department of Health – Better Access initiative", url: "https://www.health.gov.au/our-work/better-access-initiative" },
        { title: "RANZCP – Mood disorders clinical practice guidelines (2020)" },
        { title: "Head to Health", url: "https://www.headtohealth.gov.au/" }
      ]
    },

    {
      id: "contraception",
      title: "Contraception and emergency contraception",
      category: "General practice",
      tags: ["LARC", "Implanon", "IUD", "Mirena", "COC", "MEC", "emergency contraception", "ulipristal"],
      overview: "Offer long-acting reversible contraception (LARC) first: implants and IUDs are over 99% effective and need no daily effort.",
      keyFacts: [
        "Etonogestrel implant (Implanon NXT): 3 years; most common side effect is unpredictable bleeding.",
        "Hormonal IUD (52 mg levonorgestrel) lasts 5+ years for contraception (check the current product information for extended use); copper IUD 5–10 years by device.",
        "Use the medical eligibility criteria (UK MEC, used in Australia) before oestrogen: avoid combined pills with migraine with aura, age ≥35 and smoking, VTE history, BP ≥160/100, <6 weeks postpartum breastfeeding.",
        "Emergency contraception: copper IUD within 5 days (most effective); ulipristal 30 mg within 120 h; levonorgestrel 1.5 mg within 72 h (less effective after). Ulipristal is less effective if a progestogen is started within 5 days after it.",
        "Quick start: start most methods any day if pregnancy is reasonably excluded, with condoms for 7 days and a pregnancy test at 3–4 weeks if risk."
      ],
      approach: [
        "Preferences, future pregnancy plans, bleeding, acne, migraine, BP, BMI, smoking, VTE history, medicines (enzyme inducers), STI risk."
      ],
      management: [
        "Combined pill: start a 30 microgram or lower ethinylestradiol pill with levonorgestrel or norethisterone; continuous use (skip placebos) reduces bleeds.",
        "Progestogen-only pill: drospirenone POP has a 24 h window; traditional POPs 3 h.",
        "DMPA injection every 12 weeks; consider bone health with long-term use in teens.",
        "Offer STI testing; condoms for STI protection."
      ],
      redFlags: [
        "Calf pain, chest pain, breathlessness, severe headache or visual change on combined hormones: stop and assess urgently.",
        "Pregnancy with an IUD in place: exclude ectopic."
      ],
      pearls: [
        "Train in implant insertion and removal: a 10-minute procedure with big access benefits in rural towns.",
        "Liver enzyme inducers (carbamazepine, rifampicin, some antiretrovirals) cut implant and pill efficacy; IUDs and DMPA are unaffected."
      ],
      kalbarri: [
        "IUD insertion may need referral to Geraldton or a visiting service if no local GP is trained; stock implants and EC locally."
      ],
      procedures: [],
      sources: [
        { title: "Jean Hailes – Contraception", url: "https://www.jeanhailes.org.au/health-a-z/contraception" },
        { title: "UK Medical Eligibility Criteria for Contraceptive Use (FSRH)", url: "https://www.fsrh.org/standards-and-guidance/uk-medical-eligibility-criteria-for-contraceptive-use-ukmec/" },
        { title: "Therapeutic Guidelines – Sexual and reproductive health" }
      ]
    },

    {
      id: "menopause",
      title: "Menopause and menopausal hormone therapy",
      category: "General practice",
      tags: ["MHT", "HRT", "vasomotor", "estradiol", "progesterone", "POI", "vaginal oestrogen"],
      overview: "For healthy symptomatic women under 60 or within 10 years of menopause, the benefits of MHT usually outweigh the risks. Individualise and review yearly.",
      keyFacts: [
        "Diagnosis is clinical over 45 (12 months without periods, or symptoms with irregular cycles); FSH is not needed and unreliable in perimenopause.",
        "Women with a uterus need a progestogen with oestrogen (micronised progesterone, dydrogesterone or the LNG-IUD).",
        "Transdermal estradiol carries no increased VTE or stroke risk at standard doses, so it suits women with migraine, obesity or VTE risk factors.",
        "Breast cancer risk is small with combined MHT (less than 1 extra case per 1,000 women per year of use) and lower with oestrogen alone.",
        "Premature ovarian insufficiency (<40): give MHT or the COC until about age 51 for bone and cardiovascular protection.",
        "Non-hormonal options for hot flushes: SSRIs/SNRIs (e.g. escitalopram, venlafaxine), gabapentin, clonidine, CBT."
      ],
      approach: [
        "Symptom pattern (vasomotor, sleep, mood, joint pain, genitourinary), last period, contraception needs, breast and VTE history, migraine, CVD risk."
      ],
      investigations: ["BP, weight, CVD risk; breast screening up to date; cervical screening; DXA if fracture risk factors."],
      management: [
        "Start low-dose transdermal or oral estradiol with progesterone (cyclical if within 12 months of the last period, continuous after).",
        "Vaginal oestrogen for genitourinary symptoms is safe long term and needs no progestogen.",
        "Review at 3 months then yearly; no arbitrary stop date, reassess risk and benefit each year.",
        "Testosterone may help low libido (hypoactive sexual desire) in postmenopausal women; monitor levels."
      ],
      redFlags: [
        "Postmenopausal bleeding, or unscheduled bleeding after 6 months of MHT: investigate (transvaginal ultrasound ± endometrial sampling).",
        "Avoid MHT with active breast cancer, active liver disease, unexplained vaginal bleeding or recent VTE (specialist advice)."
      ],
      pearls: [
        "Perimenopausal women still need contraception: the LNG-IUD covers contraception, heavy bleeding and endometrial protection.",
        "Mood symptoms in perimenopause often respond to MHT itself."
      ],
      kalbarri: [
        "Many women won't raise menopause unprompted; ask during chronic care or cervical screening visits."
      ],
      procedures: [],
      sources: [
        { title: "Australasian Menopause Society", url: "https://www.menopause.org.au/" },
        { title: "Jean Hailes – Menopause", url: "https://www.jeanhailes.org.au/health-a-z/menopause" }
      ]
    },

    {
      id: "antenatal-care",
      title: "Antenatal care and GP shared care",
      category: "General practice",
      tags: ["first visit", "booking bloods", "folic acid", "GDM", "pertussis", "RSV vaccine", "anti-D", "shared care"],
      overview: "GPs see most women first in pregnancy: confirm and date the pregnancy, do the booking tests, start supplements and vaccines, and plan who provides care.",
      keyFacts: [
        "Supplements: folic acid 0.4–0.5 mg daily (5 mg if diabetes, obesity, epilepsy medicines or previous neural tube defect) and iodine 150 micrograms daily.",
        "First visit tests: FBC, blood group and antibodies, rubella, syphilis, HIV, hepatitis B and C, urine culture; varicella if immunity unknown; consider TSH, HbA1c, vitamin D, ferritin by risk; cervical screening if due.",
        "Aneuploidy screening options: combined first-trimester screening (11–13+6 weeks) or cell-free DNA (from 10 weeks); offer to all, explain cost.",
        "Vaccines: influenza (any trimester), pertussis (20–32 weeks, every pregnancy), RSV (28–36 weeks, funded on the NIP), COVID-19 per current advice.",
        "GDM: 75 g OGTT at 24–28 weeks; early testing if high risk (previous GDM, BMI >30, ethnicity, PCOS, family history).",
        "Rh-negative: anti-D prophylaxis at 28 and 34 weeks (or a single 28-week dose per local protocol) and after sensitising events."
      ],
      approach: [
        "LMP and cycle, previous pregnancies and births, medical conditions, medicines (stop or switch teratogens, e.g. valproate, ACE inhibitors, isotretinoin), smoking, alcohol, drugs, family violence (ask privately), mental health (EPDS)."
      ],
      investigations: ["Dating ultrasound if dates uncertain; morphology scan at 18–20 weeks; repeat FBC and antibodies at 28 weeks; GBS swab at 35–37 weeks per local policy."],
      management: [
        "Shared care: GP does most visits with hospital visits at booking, ~20 weeks and from 36 weeks (varies by hospital).",
        "Low-dose aspirin 150 mg nightly from 12–16 weeks to 36 weeks for women at high risk of pre-eclampsia.",
        "Advice: food safety (listeria), exercise, travel, seatbelt, stop smoking; reduced fetal movements → same-day assessment."
      ],
      redFlags: [
        "Bleeding, severe pain, BP ≥140/90 with symptoms, severe headache or visual change, reduced fetal movements, ruptured membranes, fever: urgent obstetric review."
      ],
      pearls: [
        "WA is in a syphilis outbreak: repeat syphilis serology later in pregnancy per WA Health advice, especially for Aboriginal women and those at risk.",
        "Write the EDD, blood group and key results on the pregnancy record the woman carries."
      ],
      kalbarri: [
        "No birthing service locally: plan birth at Geraldton (or Perth for complex care) and talk early about travel, accommodation from 37–38 weeks and PATS.",
        "Know the local after-hours obstetric pathway via Geraldton and ETS for bleeding or labour before transfer."
      ],
      procedures: [],
      sources: [
        { title: "Australian Government – Pregnancy Care Guidelines", url: "https://www.health.gov.au/resources/pregnancy-care-guidelines" },
        { title: "Australian Immunisation Handbook – Pregnant women", url: "https://immunisationhandbook.health.gov.au/" },
        { title: "KEMH (WA) – clinical guidelines", url: "https://kemh.health.wa.gov.au/" }
      ]
    },

    {
      id: "child-health",
      title: "Childhood immunisation and well-child checks",
      category: "General practice",
      tags: ["NIP", "WA schedule", "catch-up", "AIR", "development", "4-year check", "Purple Book"],
      overview: "Every child visit is a chance to check immunisations, growth and development, and to support parents.",
      keyFacts: [
        "Australian NIP schedule points: birth (hep B), 2, 4, 6, 12 and 18 months, and 4 years; WA adds state-funded vaccines (check the current WA schedule, e.g. infant RSV immunisation and influenza for children).",
        "Check the Australian Immunisation Register (AIR) and plan catch-up with the Handbook's catch-up calculator.",
        "Healthy Kids Check at 3–5 years (MBS health assessment, often with the 4-year vaccines): growth, vision, hearing, teeth, development, toileting, allergies.",
        "Developmental red flags: no smile by 10 weeks, not sitting by 9 months, not walking by 18 months, no words by 18 months, any loss of skills, parental concern."
      ],
      approach: [
        "Pregnancy and birth history, feeding, sleep, development milestones, family and social situation, parental mental health, smoke exposure."
      ],
      exam: ["Growth plotted on charts, hips (to 12 months), red reflex, testes, heart, fontanelle, skin, teeth."],
      management: [
        "Give all due vaccines at the same visit; paracetamol only for fever or pain after vaccination, not routinely (except with MenB under 2 years, where prophylactic paracetamol is recommended).",
        "Report to AIR; record adverse events to WAVSS (WA Vaccine Safety Surveillance).",
        "Refer early for developmental concerns (child development service, paediatrician, audiology)."
      ],
      redFlags: [
        "Faltering growth, regression, unexplained bruising or injuries in a non-mobile infant (think non-accidental injury), persistent parental concern."
      ],
      pearls: [
        "The only true contraindications are anaphylaxis to a previous dose or component, and live vaccines in pregnancy or significant immunosuppression.",
        "Aboriginal children have extra funded vaccines (e.g. MenB, hep A, pneumococcal schedules differ): check Indigenous status."
      ],
      kalbarri: [
        "The community child health nurse is a key partner; coordinate catch-up with them and the school immunisation program."
      ],
      procedures: [],
      sources: [
        { title: "Australian Immunisation Handbook", url: "https://immunisationhandbook.health.gov.au/" },
        { title: "WA Health – WA immunisation schedule (check the current version)" }
      ]
    },

    {
      id: "ckd",
      title: "Chronic kidney disease",
      category: "General practice",
      tags: ["eGFR", "ACR", "Kidney Health Check", "SGLT2 inhibitor", "ACE inhibitor", "referral"],
      overview: "Detect it early with eGFR and urine ACR in at-risk people, slow progression with BP control, RAAS blockade and SGLT2 inhibitors, and cut cardiovascular risk.",
      keyFacts: [
        "Kidney Health Check (eGFR, urine ACR, BP) every 1–2 years for people with diabetes, hypertension, CVD, smoking, obesity, family history, Aboriginal or Torres Strait Islander people aged 18+, or past AKI.",
        "CKD = eGFR <60 or albuminuria (ACR ≥2.5 mg/mmol men, ≥3.5 women) or other kidney damage for at least 3 months; stage by both eGFR and ACR.",
        "BP target generally ≤130/80; ACEi or ARB for albuminuria (max tolerated dose), accept a creatinine rise up to 30%.",
        "SGLT2 inhibitors slow decline with or without diabetes (start when eGFR ≥20–25 per product); add statin for CVD risk.",
        "Refer to nephrology: eGFR <30, ACR ≥30 mg/mmol persistently, sustained eGFR fall of ≥25% (or ≥15 mL/min) within 12 months, hard-to-control BP, glomerulonephritis suspicion."
      ],
      approach: ["Medicines (NSAIDs, lithium, PPIs), urinary symptoms, haematuria, systemic disease, family history."],
      investigations: ["Repeat eGFR and ACR to confirm chronicity; urine microscopy for haematuria; renal ultrasound; FBC, iron, calcium, phosphate, PTH from stage 3b."],
      management: [
        "Sick-day plan: pause SGLT2i, metformin, ACEi/ARB, diuretics and NSAIDs when vomiting or dehydrated (SADMANS).",
        "Dose-adjust renally cleared medicines; avoid NSAIDs; vaccinate (influenza, pneumococcal, hepatitis B before dialysis).",
        "Manage anaemia, acidosis and mineral bone disease with renal input from stage 4."
      ],
      redFlags: [
        "Rapid eGFR fall, K+ ≥6.5, heavy proteinuria with oedema (nephrotic), haematuria with proteinuria and rising creatinine (nephritic): urgent discussion."
      ],
      pearls: [
        "Aboriginal people develop CKD younger and progress faster; start checks at 18.",
        "A stable eGFR of 50 in a 90-year-old without albuminuria needs a different conversation from the same eGFR at 40."
      ],
      kalbarri: [
        "Telehealth nephrology from Geraldton or Perth works well; dialysis planning (home dialysis or relocation) needs early discussion."
      ],
      procedures: [],
      sources: [
        { title: "Kidney Health Australia – CKD Management in Primary Care handbook", url: "https://kidney.org.au/health-professionals" }
      ]
    },

    {
      id: "osteoporosis",
      title: "Osteoporosis and fracture prevention",
      category: "General practice",
      tags: ["DXA", "bisphosphonate", "denosumab", "minimal trauma fracture", "falls", "vitamin D"],
      overview: "A minimal-trauma fracture after 50 is osteoporosis until proven otherwise: investigate, treat and prevent the next fracture.",
      keyFacts: [
        "Who to assess: anyone over 50 with a minimal-trauma fracture, people on long-term glucocorticoids, early menopause, aromatase inhibitors or androgen deprivation, and everyone aged 70 or more.",
        "Diagnosis: DXA T-score ≤ −2.5, or any minimal-trauma hip or vertebral fracture regardless of BMD.",
        "Estimate fracture risk with FRAX or the Garvan calculator; treat high-risk people.",
        "First line: oral bisphosphonate (alendronate, risedronate) or zoledronic acid yearly; denosumab 6-monthly. Very high risk (multiple or recent vertebral fractures): anabolic agents (teriparatide, romosozumab) via specialist criteria.",
        "Never stop denosumab without a follow-on bisphosphonate: rebound vertebral fractures can occur."
      ],
      approach: ["Fractures, falls, height loss, back pain, medicines, menopause age, alcohol, smoking, diet, malabsorption, endocrine disease."],
      investigations: ["DXA (Medicare criteria apply), calcium, vitamin D, UEC, LFT, TSH, testosterone in men, coeliac serology, SPEP if vertebral fracture; spine X-ray for height loss or back pain."],
      management: [
        "Resistance and impact exercise, balance training, falls prevention, dietary calcium about 1,000–1,300 mg/day, vitamin D if low.",
        "Dental review before starting antiresorptives where possible; jaw osteonecrosis is rare at osteoporosis doses.",
        "Bisphosphonate 'drug holiday' after 5 years oral or 3 years IV in lower-risk people; reassess."
      ],
      redFlags: ["New thigh or groin pain on bisphosphonates (atypical femoral fracture); hypocalcaemia with denosumab in CKD."],
      pearls: [
        "Vertebral fractures are often silent: measure height yearly and image if it falls by 3 cm.",
        "Check PBS criteria before prescribing; they differ by age, T-score and fracture history."
      ],
      kalbarri: ["DXA is in Geraldton; zoledronic acid infusions can be arranged locally or there to save repeat trips."],
      procedures: [],
      sources: [
        { title: "RACGP/Healthy Bones Australia – Osteoporosis management and fracture prevention (2024)", url: "https://www.racgp.org.au/clinical-resources/clinical-guidelines/key-racgp-guidelines/view-all-racgp-guidelines/osteoporosis" },
        { title: "Healthy Bones Australia", url: "https://healthybonesaustralia.org.au/" }
      ]
    },

    {
      id: "sti",
      title: "Sexual health and STI testing",
      category: "General practice",
      tags: ["chlamydia", "gonorrhoea", "syphilis", "HIV", "PrEP", "contact tracing", "WA syphilis outbreak"],
      overview: "Test opportunistically, treat promptly, trace contacts. Syphilis is resurging in WA, including congenital syphilis.",
      keyFacts: [
        "Chlamydia/gonorrhoea: NAAT on first-pass urine or self-collected vaginal swab; add throat and anal swabs by sexual practice (MSM, sex workers).",
        "Offer yearly chlamydia testing to sexually active people under 30; add syphilis, HIV and hepatitis B serology as indicated.",
        "Chlamydia: doxycycline 100 mg twice daily for 7 days (azithromycin 1 g in pregnancy).",
        "Gonorrhoea: ceftriaxone 500 mg IM plus azithromycin 1 g orally (check local resistance guidance; take a culture before treatment if possible).",
        "Early syphilis: benzathine benzylpenicillin 2.4 million units IM once; late latent: weekly for 3 weeks. Syphilis, gonorrhoea, chlamydia and HIV are notifiable."
      ],
      approach: ["Symptoms, partners (gender, number, overseas), condom use, PrEP, previous STIs, pregnancy, injecting drug use; check confidentiality and consent."],
      management: [
        "Treat contacts empirically; use Let Them Know or health department support for partner notification.",
        "Abstain from sex until 7 days after treatment and until partners are treated; retest at 3 months (reinfection is common).",
        "HIV PrEP for those at risk (tenofovir/emtricitabine, PBS-listed): HIV, renal and STI tests every 3 months.",
        "Test of cure for gonorrhoea (throat) and syphilis serology follow-up (RPR at 3, 6, 12 months)."
      ],
      redFlags: [
        "Pelvic pain with an STI: treat as PID (ceftriaxone + doxycycline + metronidazole).",
        "Syphilis in pregnancy: urgent treatment and specialist liaison to prevent congenital syphilis."
      ],
      pearls: [
        "Syphilis is the great mimic: rash on palms and soles, painless ulcer, alopecia, uveitis, neuro symptoms.",
        "The WA Silver Book is the go-to reference for WA STI management and contact tracing."
      ],
      kalbarri: [
        "Small towns make confidentiality vital: offer self-collected swabs and discreet results; WACHS Midwest public health supports contact tracing."
      ],
      procedures: [],
      sources: [
        { title: "Australian STI Management Guidelines", url: "https://sti.guidelines.org.au/" },
        { title: "WA Health – Silver Book (STI/BBV management)", url: "https://www.health.wa.gov.au/silverbook" }
      ]
    },

    {
      id: "dementia",
      title: "Cognitive decline and dementia",
      category: "General practice",
      tags: ["GPCOG", "RUDAS", "KICA", "memory clinic", "driving", "advance care planning", "BPSD"],
      overview: "Take memory concerns seriously, exclude reversible causes, make a timely diagnosis, and plan care with the person and their family.",
      keyFacts: [
        "Screening tools: GPCOG or MiniCog (quick), MoCA, RUDAS for culturally and linguistically diverse people, KICA-Cog for Aboriginal and Torres Strait Islander people.",
        "Delirium and depression are common mimics and co-exist with dementia.",
        "Anticholinergic medicines (oxybutynin, amitriptyline, some antihistamines) worsen cognition: review the medicine list.",
        "Cholinesterase inhibitors (donepezil, rivastigmine, galantamine) for mild–moderate Alzheimer's; PBS requires specialist confirmation of diagnosis.",
        "Antipsychotics for BPSD only after non-drug approaches, at the lowest dose and shortest time (risperidone is PBS-listed with limits)."
      ],
      approach: ["Onset and course, which domains, function (finances, medicines, driving), safety, mood, alcohol, vascular risk, family history; collateral history from family."],
      investigations: ["FBC, UEC, calcium, LFT, TSH, B12/folate, glucose/HbA1c, syphilis and HIV if risk; CT brain (MRI via specialist referral)."],
      management: [
        "Refer to a memory clinic or geriatrician for diagnosis and treatment decisions.",
        "Discuss driving and fitness-to-drive reporting (WA: Department of Transport medical assessment).",
        "Advance care planning, enduring power of attorney and guardianship while the person can still decide.",
        "Carer support: Dementia Australia helpline 1800 100 500, Dementia Support Australia (BPSD advice, 24/7), My Aged Care for services."
      ],
      redFlags: ["Rapid decline over weeks, young onset (<65), focal neurology, gait disturbance with incontinence, headache: urgent investigation."],
      pearls: [
        "Say the word 'dementia' clearly and with kindness; families usually want a name for it.",
        "A 75+ health assessment is a natural place to screen."
      ],
      kalbarri: [
        "Telehealth geriatrics and the WACHS Midwest aged care assessment team (ACAT) can reduce trips; plan for residential care options in Geraldton early."
      ],
      procedures: [],
      sources: [
        { title: "Dementia Australia – health professionals", url: "https://www.dementia.org.au/" },
        { title: "Dementia Support Australia", url: "https://www.dementia.com.au/" },
        { title: "RACGP – aged care clinical guide (Silver Book)" }
      ]
    },

    {
      id: "iron-fatigue",
      title: "Fatigue and iron deficiency",
      category: "General practice",
      tags: ["ferritin", "iron infusion", "ferric carboxymaltose", "coeliac", "B12", "TATT"],
      overview: "Tiredness is one of the commonest GP presentations. Look for treatable causes; iron deficiency is common and always needs a cause.",
      keyFacts: [
        "Ferritin <30 microg/L confirms iron deficiency; ferritin is falsely raised by inflammation (check CRP), so iron deficiency is possible up to about 100 with inflammation.",
        "In men and postmenopausal women, iron deficiency needs GI investigation (gastroscopy and colonoscopy) unless another cause is clear; coeliac serology for everyone.",
        "Oral iron: 60–100 mg elemental iron once daily or on alternate days (better absorbed and tolerated); recheck Hb in 2–4 weeks (should rise ~10 g/L) and ferritin after 3 months.",
        "IV iron when oral fails or isn't tolerated, severe deficiency, late pregnancy, or malabsorption; ferric carboxymaltose can cause hypophosphataemia with repeated doses.",
        "Other fatigue causes: depression, sleep apnoea, hypothyroidism, diabetes, anaemia, B12 deficiency, medicines, alcohol, post-viral illness, cancer (red flags)."
      ],
      approach: ["Sleep and snoring, mood, workload, menstrual losses, diet (vegetarian), GI symptoms, weight loss, fevers, sweats, medicines, alcohol."],
      investigations: ["FBC, iron studies, CRP, UEC, LFT, TSH, HbA1c, B12/folate, coeliac serology; urine for blood; consider sleep study."],
      management: [
        "Treat the cause (heavy menstrual bleeding, GI loss, diet).",
        "Explain realistic expectations; follow up rather than over-investigating when initial tests are normal."
      ],
      redFlags: ["Weight loss, night sweats, lymphadenopathy, GI bleeding, iron deficiency anaemia in men or postmenopausal women: investigate promptly."],
      pearls: ["Take oral iron with vitamin C and away from tea, coffee, calcium and PPIs.", "IV iron skin staining is permanent: use a good cannula and stop if extravasation."],
      kalbarri: ["Iron infusions can be done locally if the clinic has monitoring and anaphylaxis capability; otherwise Geraldton day unit."],
      procedures: [],
      sources: [
        { title: "Australian Prescriber – Iron deficiency and iron deficiency anaemia", url: "https://australianprescriber.tg.org.au/" },
        { title: "Gastroenterological Society of Australia – iron deficiency clinical update", url: "https://www.gesa.org.au/" }
      ]
    },

    {
      id: "thyroid",
      title: "Abnormal thyroid function",
      category: "General practice",
      tags: ["TSH", "hypothyroidism", "Graves", "thyroiditis", "levothyroxine", "pregnancy", "nodule"],
      overview: "TSH is the screening test; interpret free T4 alongside it, repeat borderline results, and treat overt disease.",
      keyFacts: [
        "Overt hypothyroidism (high TSH, low fT4): levothyroxine about 1.6 microg/kg/day; start 25–50 microg in older people or with heart disease; recheck TSH 6 weeks after each change.",
        "Subclinical hypothyroidism (TSH up, fT4 normal): repeat in 6–12 weeks with TPO antibodies; treat if TSH >10, pregnancy or planning pregnancy, or symptoms with positive antibodies.",
        "Hyperthyroidism: Graves' (TRAb positive), toxic nodule(s) or thyroiditis (painful or postpartum, self-limiting); beta-blocker for symptoms, carbimazole for Graves' with endocrinology input.",
        "Pregnancy: increase levothyroxine by about 25–30% (e.g. two extra doses a week) as soon as pregnancy is confirmed; aim for TSH in the trimester-specific range.",
        "Thyroid nodules: TSH then ultrasound; fine-needle aspiration based on ultrasound risk features (TIRADS)."
      ],
      approach: ["Symptoms, goitre, eye signs, medicines (amiodarone, lithium, immune checkpoint inhibitors, biotin interferes with assays), pregnancy, recent illness."],
      investigations: ["TSH ± fT4, fT3 if TSH low; TPO and TRAb antibodies; thyroid ultrasound only for nodules or goitre, not for simple hypothyroidism."],
      management: [
        "Take levothyroxine on an empty stomach, separate from iron and calcium by 4 hours.",
        "Agranulocytosis warning with carbimazole: sore throat or fever → urgent FBC.",
        "Refer: Graves' disease, toxic nodules, thyroid eye disease, suspicious nodules, pregnancy with hyperthyroidism."
      ],
      redFlags: ["Thyroid storm or myxoedema coma (confusion, fever or hypothermia, cardiovascular instability): ED.", "Rapidly enlarging neck mass, stridor, hoarse voice: urgent assessment."],
      pearls: ["Don't test thyroid function during acute illness unless it's relevant; sick euthyroid results mislead.", "Overtreatment raises AF and osteoporosis risk in older people; keep TSH in range."],
      kalbarri: ["Thyroid ultrasound and FNA are in Geraldton; telehealth endocrinology for Graves' disease."],
      procedures: [],
      sources: [
        { title: "Therapeutic Guidelines – Endocrinology" },
        { title: "Australian Prescriber – thyroid articles", url: "https://australianprescriber.tg.org.au/" }
      ]
    },

    {
      id: "rural-gp",
      title: "Rural general practice and rural generalism",
      category: "General practice",
      tags: ["rural generalist", "ACRRM", "RVTS", "MMM", "PATS", "telehealth", "RFDS", "scope of practice"],
      overview: "Rural GPs combine clinic, emergency, inpatient and procedural care with population health, often with limited backup. Plan for distance in every decision.",
      keyFacts: [
        "Modified Monash Model (MM 1–7) classifies remoteness; Kalbarri is MM6. Many incentives and training rules depend on it.",
        "Training pathways: AGPT (ACRRM or RACGP Rural Generalist), RVTS for doctors already in remote or First Nations communities, and practice-based pathways; additional skills (emergency, obstetrics, anaesthetics, mental health, Aboriginal health).",
        "Rural emergency work: stabilise, call for help early (ETS, retrieval), and keep skills current (EMST/ETM, ALS, paediatric emergency courses).",
        "Patient Assisted Travel Scheme (PATS, WA) subsidises travel and accommodation for specialist care more than 100 km away.",
        "Telehealth (video) for specialists and allied health is routine and Medicare-rebated in rural areas."
      ],
      approach: [
        "Every plan asks: what can be safely done here, what needs Geraldton or Perth, and how will the patient get there and back.",
        "Know your community: Aboriginal health services, pharmacy hours, police, ambulance (St John WA, often volunteer-run in small towns), RFDS, schools and aged care."
      ],
      management: [
        "Build relationships with the regional hospital, retrieval services and visiting specialists; a phone call is often better than a letter.",
        "Keep good procedural and emergency kits; run regular team drills (anaphylaxis, paediatric resus, PPH).",
        "Use chronic care plans, recall systems and the practice nurse to cover a wide population.",
        "Protect your own health: boundaries when everyone knows you, peer support, leave cover (locum programs), CRANAplus Bush Support Line 1800 805 391."
      ],
      redFlags: ["Weather, road closures and limited flights change your options: escalate earlier than you would in the city."],
      pearls: [
        "Document your reasoning when you manage locally what a city doctor would send to ED.",
        "Retain and learn from cases: rural practice gives broad, high-value CPD."
      ],
      kalbarri: [
        "Kalbarri: remote coastal town with a WACHS health centre, Geraldton about 2 hours away, RFDS for urgent retrieval, and tourism-driven seasonal workload (injuries, snakebite, marine stings, heat)."
      ],
      procedures: [],
      sources: [
        { title: "ACRRM – Rural Generalist training", url: "https://www.acrrm.org.au/" },
        { title: "RVTS – Remote Vocational Training Scheme", url: "https://rvts.org.au/" },
        { title: "Department of Health – Modified Monash Model", url: "https://www.health.gov.au/topics/rural-health-workforce/classifications/mmm" },
        { title: "CRANAplus Bush Support Line", url: "https://crana.org.au/" }
      ]
    },

    {
      id: "chest-pain",
      title: "Chest pain (suspected ACS)",
      category: "Cardiorespiratory",
      tags: ["ACS", "STEMI", "OMI", "troponin", "thrombolysis"],
      overview: "Exclude the killers first: ACS, aortic dissection, PE, tension pneumothorax, tamponade, oesophageal rupture. The 2025 Australian ACS guideline adds 'acute coronary occlusion MI' (ACOMI) for occlusion patterns without classic ST elevation.",
      patho: "Atherosclerotic plaque rupture or erosion exposes thrombogenic core, so platelets aggregate and thrombus forms. Complete occlusion causes transmural ischaemia (STEMI/OMI); partial or intermittent occlusion causes NSTEMI or unstable angina. Myocyte necrosis releases troponin, which rises 1–3 h after onset.",
      keyFacts: [
        "ECG within 10 min. STEMI: new ST elevation at the J point in 2 contiguous leads, ≥1 mm (except V2–V3: ≥2 mm men ≥40, ≥2.5 mm men <40, ≥1.5 mm women).",
        "Occlusion equivalents: posterior MI (ST depression V1–V3 → do V7–V9), de Winter T waves, hyperacute T waves, new LBBB with Sgarbossa criteria, aVR elevation with diffuse depression (left main/3-vessel).",
        "Fibrinolysis if primary PCI can't be done within about 120 min of first medical contact and symptoms are under 12 h, with no absolute contraindication.",
        "Aspirin 300 mg chewed. Oxygen only if SpO2 <90–92%.",
        "Use the lab's validated hs-troponin 0/1 h or 0/2 h pathway. POC troponin is less sensitive: a single negative doesn't exclude MI."
      ],
      approach: [
        "Character, onset, radiation, exertional pattern, autonomic symptoms, syncope, prior CAD, risk factors, stimulant use.",
        "Ask about tearing pain to the back, sudden pleuritic pain with dyspnoea, recent vomiting (Boerhaave)."
      ],
      exam: [
        "BP both arms (difference >20 mmHg suggests dissection), perfusion, HF signs, new murmur (MR from papillary rupture, AR from dissection), rub, calves."
      ],
      investigations: [
        "Serial ECGs every 15–30 min if symptoms persist and the first is non-diagnostic; right-sided V4R in inferior STEMI.",
        "hs-troponin, FBC, UEC, glucose, lipids, coags; CXR (widened mediastinum)."
      ],
      management: [
        "STEMI/OMI: aspirin, analgesia, call ETS early, weight-based fibrinolytic per WACHS protocol with anticoagulant, then transfer for angiography (pharmaco-invasive).",
        "Inferior STEMI with RV involvement: avoid nitrates; give fluid for hypotension.",
        "NSTEACS: antithrombotic therapy per cardiology advice and transfer for risk-stratified angiography.",
        "Discharge planning: DAPT, high-intensity statin, beta-blocker/ACEi as indicated, cardiac rehab."
      ],
      redFlags: [
        "Persistent pain, haemodynamic instability, VT/VF, acute pulmonary oedema, new murmur.",
        "Pulse or BP differential, neuro deficit with chest pain: suspect dissection and never thrombolyse."
      ],
      pearls: [
        "Wellens' pattern (biphasic or deep T inversion V2–V3, pain-free) means a critical LAD stenosis. Don't stress test; refer urgently.",
        "A normal first ECG occurs in a significant minority of MIs. Repeat it.",
        "Troponin rises without ACS in PE, myocarditis, sepsis, CKD, tachyarrhythmia and stroke. Interpret the delta, not the single value.",
        "Women, people with diabetes, older and Aboriginal patients more often present with dyspnoea, fatigue or epigastric pain."
      ],
      kalbarri: [
        "Primary PCI is not reachable in time: know the fibrinolysis checklist and drug location before your first on-call.",
        "Transmit ECGs to ETS; arrange RFDS in parallel with treatment."
      ],
      procedures: [],
      sources: [
        { title: "Heart Foundation/CSANZ – Australian ACS guideline 2025", url: "https://www.heartfoundation.org.au/for-professionals/acs-guideline" },
        { title: "MJA summary of the 2025 ACS guideline", url: "https://www.mja.com.au/journal/2026/224/2/national-heart-foundation-australia-and-cardiac-society-australia-and-new" }
      ]
    },

    {
      id: "breathless",
      title: "Acute shortness of breath (adult)",
      category: "Cardiorespiratory",
      tags: ["dyspnoea", "PE", "Wells", "PERC", "heart failure", "pneumothorax"],
      overview: "Stabilise, then work through airway, lungs, heart, pulmonary vasculature and metabolic causes. In older patients causes often coexist (e.g. pneumonia triggering AF and heart failure).",
      patho: "Dyspnoea comes from increased respiratory drive (hypoxaemia, hypercapnia, acidosis), increased work of breathing (bronchoconstriction, stiff oedematous lungs) or reduced oxygen delivery (anaemia, low cardiac output). PE causes V/Q mismatch and acute RV pressure overload; pulmonary oedema follows raised LV filling pressure.",
      keyFacts: [
        "Wells (PE): signs of DVT 3; PE most likely 3; HR >100 1.5; immobilisation/surgery in 4 weeks 1.5; previous VTE 1.5; haemoptysis 1; active cancer 1. ≤4 = PE unlikely.",
        "PERC (only if pre-test probability is low): age ≥50, HR ≥100, SpO2 <95%, haemoptysis, oestrogen use, prior VTE, unilateral leg swelling, surgery/trauma in 4 weeks. All negative = no further testing.",
        "Age-adjusted D-dimer for >50 years: age × 10 µg/L FEU.",
        "Oxygen targets: 92–96% for most; 88–92% if at risk of hypercapnia."
      ],
      approach: [
        "Tempo: seconds–minutes (PE, pneumothorax, anaphylaxis, flash oedema) vs hours–days (pneumonia, HF, COPD/asthma).",
        "Orthopnoea/PND, leg swelling, chest pain, fever, haemoptysis, travel/immobility, oestrogen, cancer."
      ],
      exam: [
        "RR, SpO2, speech, accessory muscles, mental state; trachea, percussion, breath sounds, crackles, wheeze; JVP, S3, oedema; calves."
      ],
      investigations: [
        "ECG (RV strain S1Q3T3 is insensitive; sinus tachycardia is the commonest PE finding), CXR, gas (POC), FBC, UEC, troponin, BNP.",
        "Point-of-care lung ultrasound if trained: B-lines (oedema), absent lung sliding (pneumothorax), effusion."
      ],
      management: [
        "Pulmonary oedema with adequate BP: sit up, GTN, IV furosemide, CPAP if available, treat the trigger (ischaemia, AF, hypertension).",
        "Tension pneumothorax: needle decompression 4th–5th intercostal space anterior to mid-axillary line (adults) or 2nd ICS mid-clavicular, then chest drain.",
        "Suspected PE, no contraindication, imaging delayed: start therapeutic anticoagulation after ETS discussion. Massive PE with shock: thrombolysis per ETS."
      ],
      redFlags: [
        "Exhaustion, silent chest, rising CO2, SpO2 below target on oxygen, hypotension, altered mental state, stridor."
      ],
      pearls: [
        "A normal SpO2 doesn't exclude PE; a normal CXR in a hypoxic patient should make you think of it.",
        "Bilateral wheeze in an older person may be cardiac asthma (pulmonary oedema).",
        "Metabolic acidosis (DKA, sepsis, salicylates) presents as 'breathlessness' with clear lungs."
      ],
      kalbarri: [
        "No CTPA locally: Wells + D-dimer guides who must travel. Discuss intermediate-risk patients via ETS."
      ],
      procedures: [],
      sources: [
        { title: "Therapeutic Guidelines (eTG complete) – cardiovascular, respiratory", url: "https://www.tg.org.au" },
        { title: "Australian Asthma Handbook – oxygen targets", url: "https://www.asthmahandbook.org.au/acute-asthma/adults-and-adolescents/managing-acute-asthma-in-adults-and-adolescents-in-primary-care" }
      ]
    },

    {
      id: "asthma",
      title: "Acute asthma (adult/adolescent)",
      category: "Cardiorespiratory",
      tags: ["wheeze", "salbutamol", "prednisolone", "magnesium"],
      overview: "Treat bronchospasm fast and recognise the patient who is tiring. The Australian Asthma Handbook v3.0 (2025) sets current national practice.",
      patho: "Airway inflammation, smooth muscle bronchoconstriction and mucus plugging narrow the airways, causing air trapping, hyperinflation and V/Q mismatch. Early, hyperventilation lowers CO2. A normal or rising CO2 means fatigue and impending respiratory failure.",
      keyFacts: [
        "Salbutamol 100 mcg/puff via pMDI and spacer: 4–12 puffs for mild/moderate, 12 puffs for severe; repeat every 20 min in the first hour if not resolved.",
        "Prednisolone 37.5–50 mg daily for 5–10 days in adults (1 mg/kg, max 50 mg, for 3–5 days in adolescents); no taper needed.",
        "Start oxygen if SpO2 <92%; target 93–95%; avoid >95% in adults.",
        "Transfer to acute care if the patient can't speak in full sentences or SpO2 ≤94%.",
        "Severe/life-threatening in ED pathways: add ipratropium, consider IV magnesium sulfate (adult 2 g over 20 min) and ETS escalation."
      ],
      approach: [
        "Severity, trigger, reliever use in last 24 h, previous ICU/intubation, recent ED visits, adherence, NSAID/beta-blocker exposure."
      ],
      exam: [
        "Speech, posture, RR, HR, SpO2, accessory muscles, wheeze vs silent chest, conscious state; look for pneumothorax and anaphylaxis."
      ],
      investigations: [
        "Gas if severe or not improving (normal/high pCO2 is ominous); CXR only if pneumothorax, pneumonia or poor response."
      ],
      management: [
        "Bronchodilator via spacer (nebuliser only if life-threatening), oxygen to target, early systemic steroid.",
        "Not responding within 5 minutes or severe: repeat bronchodilator, call ETS and arrange transfer.",
        "Discharge: written action plan, check technique, review regimen per v3.0, follow-up within 1 week."
      ],
      redFlags: [
        "Drowsiness, exhaustion, cyanosis, silent chest, SpO2 <90%, normal/rising CO2, hypotension."
      ],
      pearls: [
        "Wheeze can disappear as obstruction worsens: a quiet chest is not reassuring.",
        "Lactic acidosis with tachycardia after lots of salbutamol is a drug effect, not necessarily deterioration.",
        "Ask about the last time they used oral steroids; repeated courses signal poor control and need preventer review."
      ],
      kalbarri: [
        "Ventilating a severe asthmatic in a small centre is high risk: escalate early. Keep spacers in the clinic and health centre."
      ],
      procedures: [],
      sources: [
        { title: "Australian Asthma Handbook v3.0 – acute asthma in adults/adolescents (primary care)", url: "https://www.asthmahandbook.org.au/acute-asthma/adults-and-adolescents/managing-acute-asthma-in-adults-and-adolescents-in-primary-care" },
        { title: "Australian Asthma Handbook (National Asthma Council)", url: "https://www.asthmahandbook.org.au/" }
      ]
    },

    {
      id: "copd",
      title: "COPD exacerbation",
      category: "Cardiorespiratory",
      tags: ["COPD-X", "hypercapnia", "NIV"],
      overview: "Worsening dyspnoea, cough or sputum beyond daily variation, usually viral or bacterial. Controlled oxygen, bronchodilators, a short steroid course and selective antibiotics.",
      patho: "Infection or pollutants increase airway inflammation and dynamic hyperinflation, so the respiratory muscles work at a mechanical disadvantage. Excess oxygen worsens hypercapnia mainly through V/Q mismatch (loss of hypoxic vasoconstriction) and the Haldane effect, not just 'loss of hypoxic drive'.",
      keyFacts: [
        "Target SpO2 88–92%.",
        "Prednisolone 30–50 mg daily for 5 days (COPD-X).",
        "Antibiotics if sputum is purulent or there are signs of infection: e.g. amoxicillin or doxycycline for 5 days per eTG.",
        "NIV indication: respiratory acidosis (pH <7.35 with PaCO2 >45 mmHg) despite initial treatment."
      ],
      approach: [
        "Baseline exercise tolerance and home oxygen, previous NIV/ICU, sputum colour, fever, chest pain, leg swelling; current inhalers and technique."
      ],
      exam: [
        "RR, SpO2, accessory muscles, flap/drowsiness (CO2), signs of cor pulmonale, pneumothorax."
      ],
      investigations: [
        "Venous gas for pH/CO2, CXR, FBC, UEC, CRP, ECG; sputum culture if severe or recent antibiotics."
      ],
      management: [
        "Bronchodilators (salbutamol ± ipratropium), controlled oxygen via Venturi or nasal prongs, steroid, antibiotics if indicated.",
        "Hypercapnic acidosis or drowsiness: ETS and retrieval for NIV.",
        "Recovery: action plan, vaccination, pulmonary rehab, smoking cessation, inhaler review within 7 days."
      ],
      redFlags: [
        "Drowsiness, pH <7.35, rising CO2, SpO2 below target on oxygen, new arrhythmia, inability to cope at home."
      ],
      pearls: [
        "Always look for an alternative: pneumothorax, PE, HF and arrhythmia commonly mimic or accompany an exacerbation.",
        "Nebulise with air (not oxygen) in CO2 retainers, adding nasal-prong oxygen if needed."
      ],
      kalbarri: [
        "No NIV locally: act on the first abnormal gas. Written COPD action plans and 'rescue packs' suit people far from care."
      ],
      procedures: [],
      sources: [
        { title: "COPD-X Plan (Lung Foundation Australia/TSANZ)", url: "https://copdx.org.au/" },
        { title: "COPD-X Handbook (2024)", url: "https://lungfoundation.com.au/wp-content/uploads/2024/08/COPD-X_Handbook_Version1.pdf" }
      ]
    },

    {
      id: "af",
      title: "Palpitations and atrial fibrillation",
      category: "Cardiorespiratory",
      tags: ["AF", "CHA2DS2-VA", "anticoagulation", "rate control", "WPW"],
      overview: "Stabilise, find the trigger, control rate, decide on rhythm control, and protect against stroke.",
      patho: "Ectopic triggers (often from the pulmonary veins) plus an atrial substrate remodelled by stretch, fibrosis and inflammation sustain multiple re-entrant wavelets. Loss of atrial kick and fast ventricular rates reduce cardiac output; stasis in the left atrial appendage forms thrombus.",
      keyFacts: [
        "CHA2DS2-VA (sex-neutral, Australian 2018 guideline): CHF 1, Hypertension 1, Age ≥75 2, Diabetes 1, Stroke/TIA/thromboembolism 2, Vascular disease 1, Age 65–74 1.",
        "Score 0: no anticoagulation. Score 1: consider. Score ≥2: anticoagulate. NOACs preferred over warfarin unless mechanical valve or moderate–severe mitral stenosis.",
        "Cardioversion without prior anticoagulation only if onset is clearly <48 h (some newer guidance uses <24 h); otherwise 3 weeks of anticoagulation or TOE first.",
        "Lenient rate control (resting HR <110) is acceptable for most."
      ],
      approach: [
        "Onset time, symptoms, triggers: infection, alcohol ('holiday heart'), thyroid, PE, ischaemia, electrolytes, stimulants, OSA."
      ],
      exam: [
        "Haemodynamics, HF signs, murmurs, thyroid, signs of the precipitant."
      ],
      investigations: [
        "12-lead ECG, UEC with K and Mg, TSH, FBC, LFT; troponin if ischaemia suspected; echo electively."
      ],
      management: [
        "Unstable: synchronised DC cardioversion (with sedation) via ETS.",
        "Stable: treat trigger; rate control with beta-blocker or diltiazem/verapamil (avoid if HFrEF); digoxin as add-on in HF or sedentary patients.",
        "Anticoagulate per CHA2DS2-VA and bleeding risk; manage risk factors (weight, alcohol, BP, OSA)."
      ],
      redFlags: [
        "Shock, ischaemic chest pain, syncope, acute pulmonary oedema.",
        "Irregular broad complexes at very fast rates (pre-excited AF): avoid AV-nodal blockers; give procainamide/amiodarone or cardiovert per ETS."
      ],
      pearls: [
        "Rapid AF is often the response to another illness (sepsis, PE, dehydration). Treat the cause before slamming the rate.",
        "Check the creatinine clearance and weight when choosing a NOAC dose.",
        "Paroxysmal AF carries similar stroke risk to persistent AF."
      ],
      kalbarri: [
        "Holter/event monitors and echo come via Geraldton or telehealth cardiology. Make sure NOAC/INR monitoring is realistic for patients living out of town."
      ],
      procedures: [],
      sources: [
        { title: "NHFA/CSANZ – Australian AF guidelines (2018)", url: "https://heartfoundation.org.au/for-professionals/atrial-fibrillation-for-professionals" },
        { title: "MJA guideline summary", url: "https://www.mja.com.au/journal/2018/209/8/national-heart-foundation-australia-and-cardiac-society-australia-and-new" }
      ]
    },

    {
      id: "syncope",
      title: "Syncope / collapse",
      category: "Cardiorespiratory",
      tags: ["faint", "arrhythmia", "ECG", "Brugada", "driving"],
      overview: "Transient loss of consciousness from global cerebral hypoperfusion with spontaneous full recovery. Most is reflex or orthostatic; your job is to find the cardiac causes.",
      patho: "Reflex (vasovagal): a trigger causes vagal bradycardia and/or loss of sympathetic vasoconstriction. Orthostatic: volume depletion, drugs or autonomic failure stop BP being maintained on standing. Cardiac: arrhythmia or structural obstruction (AS, HOCM, PE) drops output abruptly, often without warning.",
      keyFacts: [
        "Orthostatic hypotension: SBP fall ≥20 or DBP fall ≥10 mmHg within 3 min of standing, or SBP <90.",
        "High-risk ECG: Mobitz II/complete heart block, bifascicular block, sinus pauses >3 s, VT, pre-excitation (short PR, delta wave), long QT (QTc >470 men, >480 women), Brugada type 1, epsilon waves, LVH with deep T inversion (HCM), Q waves.",
        "Canadian Syncope Risk Score helps stratify ED patients for 30-day serious outcomes.",
        "Driving advice per Austroads 'Assessing Fitness to Drive'."
      ],
      approach: [
        "Before: posture, trigger, prodrome (sweating, nausea = reflex), exertion, palpitations, chest pain. During: witness account, duration, colour, jerks. After: rapid recovery vs post-ictal confusion.",
        "Drugs (antihypertensives, QT-prolongers), bleeding, pregnancy, family history of sudden death <40."
      ],
      exam: [
        "Lying and standing BP, murmurs (AS, HOCM increases with Valsalva), injuries, neuro exam."
      ],
      investigations: [
        "12-lead ECG for all; glucose; Hb; beta-hCG; troponin/echo if cardiac suspected."
      ],
      management: [
        "Low risk: education, hydration, counter-pressure manoeuvres, review medications.",
        "High risk: monitor, ETS discussion and transfer for telemetry and echo."
      ],
      redFlags: [
        "Exertional or supine syncope, preceding palpitations or chest pain, abnormal ECG, structural heart disease, family history of sudden death, significant injury from no-warning collapse."
      ],
      pearls: [
        "Brief myoclonic jerks are common in syncope and don't mean seizure; prolonged confusion afterwards suggests seizure.",
        "Syncope while sitting or lying down is rarely vasovagal.",
        "In summer tourists, dehydration plus alcohol plus heat is common, but still get an ECG."
      ],
      kalbarri: [
        "No telemetry locally: high-risk syncope needs transfer even if the patient looks well now."
      ],
      procedures: [],
      sources: [
        { title: "Austroads – Assessing Fitness to Drive", url: "https://austroads.gov.au/drivers-and-vehicles/assessing-fitness-to-drive" },
        { title: "Therapeutic Guidelines (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "sepsis",
      title: "Suspected sepsis (adult)",
      category: "Acute & emergency",
      tags: ["sepsis", "lactate", "antibiotics", "septic shock"],
      overview: "Life-threatening organ dysfunction from a dysregulated response to infection. Recognise early, give antimicrobials fast, resuscitate, find the source.",
      patho: "Pathogen products trigger widespread inflammation and endothelial injury, causing vasodilatation, capillary leak and microcirculatory failure. Tissues can't use oxygen well, so lactate rises. Septic shock adds vasopressor-requiring hypotension with lactate >2 despite fluid.",
      keyFacts: [
        "Lactate ≥2 mmol/L is abnormal; ≥4 mmol/L marks high risk. Point-of-care lactate is especially useful in rural settings (ACSQHC standard).",
        "qSOFA (RR ≥22, altered mentation, SBP ≤100) flags risk but is not sensitive enough to exclude sepsis.",
        "Antimicrobials within 60 minutes when sepsis with shock or high risk is recognised. Undifferentiated adult regimen (NSW CEC / TG: Antibiotic): gentamicin 4–7 mg/kg IV single dose (ideal body weight) PLUS ceftriaxone 2 g IV; add vancomycin 25–30 mg/kg IV (actual weight) if MRSA, a line, or skin/soft-tissue source; add metronidazole 500 mg IV for a biliary/GI source.",
        "Fluids: 0.9% sodium chloride 500 mL IV boluses, reassessing after each (chest, JVP, SpO2); usual initial target ~30 mL/kg (≈2 L in a 70 kg adult). Target MAP ≥65 mmHg, urine output ≥0.5 mL/kg/h.",
        "Two sets of blood cultures before antibiotics only if it doesn't delay them."
      ],
      approach: [
        "Source: chest, urine, skin/soft tissue, abdomen, CNS, lines/devices; water exposure, bites, recent travel.",
        "Host: age, immunosuppression, chemotherapy (neutropenia), diabetes, CKD, liver disease, alcohol, pregnancy/postpartum."
      ],
      exam: [
        "Full obs and mental state, capillary refill, mottling, urine output; head-to-toe skin and joint check for a source."
      ],
      investigations: [
        "Cultures, lactate, FBC, UEC, LFT, glucose, coags, urine, CXR; consider pregnancy test."
      ],
      management: [
        "Give oxygen, IV/IO access, and the first antibiotics within the hour. Unknown-source adult regimen: gentamicin 4–7 mg/kg IV single dose (ideal body weight) PLUS ceftriaxone 2 g IV. Add vancomycin 25–30 mg/kg IV (actual weight) for MRSA, line or skin source; add metronidazole 500 mg IV for a biliary/GI source. Known source: use the source-specific regimen (e.g. pneumonia, pyelonephritis, cellulitis, meningitis items).",
        "Fluid: 0.9% sodium chloride 500 mL IV boluses, reassessing after each; aim ~30 mL/kg initially. Call ETS early for vasopressors (noradrenaline) if MAP <65 mmHg persists after ~30 mL/kg.",
        "Source control (drain an abscess, remove an infected line/catheter); two sets of blood cultures before antibiotics only if it doesn't delay them; review antibiotics against cultures within 48 h.",
        "Document 'suspected sepsis', the time of the first antibiotic dose, and hand over clearly for retrieval."
      ],
      redFlags: [
        "Hypotension, lactate ≥4, altered mental state, RR ≥25, SpO2 <92%, mottling, oliguria, purpuric rash, pain out of proportion (necrotising fasciitis)."
      ],
      pearls: [
        "Older patients may be hypothermic or just 'off legs' and confused.",
        "Neutropenic fever: antibiotics within 30–60 min, don't wait for the FBC.",
        "Tachycardia may be blunted by beta-blockers. Look at the whole picture."
      ],
      kalbarri: [
        "Start antibiotics before the retrieval team arrives. For a saltwater-related wound source add doxycycline 100 mg IV/PO for Vibrio cover — see Marine stings and wounds."
      ],
      procedures: ["io-access"],
      sources: [
        { title: "ACSQHC – Sepsis Clinical Care Standard (2022)", url: "https://www.safetyandquality.gov.au/standards/clinical-care-standards/sepsis-clinical-care-standard" },
        { title: "NSW CEC – Adult Sepsis Pathway and Antibiotic Guideline", url: "https://www.cec.health.nsw.gov.au/keep-patients-safe/sepsis" },
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "abdo-pain",
      title: "Acute abdominal pain (adult)",
      category: "Acute & emergency",
      tags: ["appendicitis", "AAA", "ectopic", "mesenteric ischaemia", "torsion"],
      overview: "Without local CT or ultrasound, careful serial examination and an early transfer threshold matter more than in a city ED.",
      patho: "Visceral pain (stretch or ischaemia of a hollow organ) is dull and midline, located by embryology: foregut epigastric, midgut periumbilical, hindgut suprapubic. Somatic pain from parietal peritoneum is sharp and localised. Referred pain follows shared dermatomes (e.g. shoulder tip from diaphragm).",
      keyFacts: [
        "Beta-hCG in every woman of reproductive age with abdominal pain.",
        "AAA: pain plus collapse or hypotension over 50 years old is ruptured AAA until proven otherwise; permissive hypotension (SBP 70–90 if mentating).",
        "Mesenteric ischaemia: pain out of proportion to signs, AF or vascular disease; lactate rises late.",
        "Alvarado/AIR scores help risk-stratify appendicitis; neither replaces surgical review.",
        "Early analgesia doesn't mask surgical signs or delay diagnosis."
      ],
      approach: [
        "Onset (sudden = vascular, perforation, torsion), site and migration, vomiting (bilious?), bowels/flatus, urinary, gynae, LMP, previous surgery (adhesions), alcohol, NSAIDs."
      ],
      exam: [
        "Obs, peritonism (percussion tenderness, guarding, rigidity), hernial orifices, pulsatile mass, femoral pulses, testes in males, rectal/pelvic exam when indicated."
      ],
      investigations: [
        "Urine dipstick, beta-hCG, glucose/ketones, FBC, UEC, LFT, lipase, lactate, VBG; ECG in older patients.",
        "Bedside US only within your skills (aorta, free fluid, gallbladder, hydronephrosis)."
      ],
      management: [
        "Analgesia (IV opioid ± paracetamol), antiemetic, IV fluids, nil by mouth, catheter if unwell.",
        "Bowel obstruction: NGT and IV fluids. Perforation/peritonitis: resuscitate, nil by mouth, and give IV antibiotics for an intra-abdominal source — ceftriaxone 1 g IV daily (or gentamicin 4–7 mg/kg IV) PLUS metronidazole 500 mg IV 12-hourly, adding ampicillin 2 g IV 6-hourly for enterococcal cover if unwell; ETS and surgical referral.",
        "Repeat examination within a few hours if discharging, with explicit return advice."
      ],
      redFlags: [
        "Hypotension, peritonitis, pain out of proportion, pulsatile mass, positive pregnancy test with pain, bilious vomiting, testicular pain, elderly with severe pain."
      ],
      pearls: [
        "Inferior MI, DKA, lower lobe pneumonia and testicular torsion all present as abdominal pain.",
        "Elderly patients with an acute abdomen have high mortality and few signs.",
        "Biliary colic pain lasts hours, not seconds; constant RUQ pain with fever is cholecystitis or cholangitis."
      ],
      kalbarri: [
        "Imaging means a 2-hour trip: transfer on clinical suspicion rather than waiting for certainty."
      ],
      procedures: [],
      sources: [
        { title: "Therapeutic Guidelines (eTG complete)", url: "https://www.tg.org.au" },
        { title: "NSW ACI Emergency Care Institute – clinical tools", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    },

    {
      id: "headache",
      title: "Acute headache",
      category: "Acute & emergency",
      tags: ["SAH", "Ottawa", "meningitis", "migraine", "GCA", "carbon monoxide"],
      overview: "Most headaches are primary. Your job is to find the few secondary headaches: SAH, meningitis, GCA, venous sinus thrombosis, raised ICP, CO poisoning, pre-eclampsia.",
      patho: "Brain parenchyma is pain-insensitive; pain arises from meninges, vessels and the trigeminovascular system. Migraine involves trigeminovascular activation with CGRP release and neurogenic inflammation. SAH causes sudden meningeal irritation and raised ICP.",
      keyFacts: [
        "Ottawa SAH rule (alert patients, new severe atraumatic headache peaking within 1 h): investigate if age ≥40, neck pain/stiffness, witnessed LOC, onset with exertion, thunderclap (instant peak), or limited neck flexion.",
        "Non-contrast CT within 6 h of onset (modern scanner, expert read) is highly sensitive for SAH.",
        "GCA: age >50, new headache, jaw claudication, scalp tenderness, visual symptoms, raised ESR/CRP. Start prednisolone the same day (higher or IV doses if visual loss) and get temporal artery biopsy/US within 1–2 weeks.",
        "Suspected bacterial meningitis: give antibiotics before CT/LP, don't wait. Adult: dexamethasone 10 mg IV just before or with ceftriaxone 2 g IV (then 12-hourly); add benzylpenicillin or amoxicillin/ampicillin 2 g IV for Listeria if >50 years, pregnant or immunocompromised; add aciclovir 10 mg/kg IV if encephalitis is possible. Child ≥2 months: ceftriaxone 50 mg/kg (max 2 g) IV plus dexamethasone 0.15 mg/kg (max 10 mg) IV. In the community before transfer: benzylpenicillin (adult 2.4 g; child 60 mg/kg) IV, or IM if no IV access.",
        "Migraine: aspirin 900–1000 mg or NSAID plus metoclopramide 10 mg; triptan if no vascular disease; avoid opioids."
      ],
      approach: [
        "SNOOP4 red flags: systemic symptoms, neuro signs, onset sudden, older (>50), pattern change, positional, precipitated by Valsalva, papilloedema, pregnancy/postpartum."
      ],
      exam: [
        "Temperature, BP, meningism, rash, full neuro exam including fundi and visual fields, temporal arteries, sinuses, teeth."
      ],
      investigations: [
        "Primary headache: none. Red flags: CT (transfer) ± LP; ESR/CRP for GCA; COHb on gas if CO suspected; urine protein and BP in pregnancy."
      ],
      management: [
        "Treat the cause; analgesia plus antiemetic for primary headache; transfer for imaging if red flags."
      ],
      redFlags: [
        "Thunderclap onset, focal deficit, papilloedema, fever with neck stiffness or rash, reduced GCS, visual loss, immunosuppression, anticoagulation, pregnancy/postpartum."
      ],
      pearls: [
        "Response to analgesia doesn't exclude SAH.",
        "Several people with headache from one house or campsite means carbon monoxide until proven otherwise (generators, gas heaters).",
        "Medication-overuse headache: simple analgesics ≥15 days/month or triptans/opioids ≥10 days/month."
      ],
      kalbarri: [
        "Thunderclap headache needs CT within hours: discuss via ETS and transfer."
      ],
      procedures: [],
      sources: [
        { title: "Therapeutic Guidelines – Neurology / Antibiotic (eTG complete)", url: "https://www.tg.org.au" },
        { title: "RCH Melbourne – Meningitis and encephalitis CPG", url: "https://www.rch.org.au/clinicalguide/guideline_index/Meningitis_and_encephalitis/" },
        { title: "NSW ACI Emergency Care Institute – clinical tools", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    },

    {
      id: "stroke",
      title: "Stroke / TIA",
      category: "Acute & emergency",
      tags: ["FAST", "thrombolysis", "thrombectomy", "TIA", "telestroke"],
      overview: "Time is brain. Establish time last known well, exclude hypoglycaemia, and get specialist stroke input immediately. The ACSQHC Stroke Clinical Care Standard was updated in June 2026.",
      patho: "Ischaemic stroke (about 80%): arterial occlusion from thrombosis or embolism (AF, carotid plaque) leaves a core of infarct surrounded by salvageable penumbra that dies over hours. Haemorrhagic stroke: vessel rupture (hypertension, amyloid, anticoagulation). TIA: transient ischaemia without infarction on imaging.",
      keyFacts: [
        "Thrombolysis within 4.5 h of onset (selected later/wake-up cases with advanced imaging); endovascular thrombectomy for large-vessel occlusion up to 24 h in selected patients.",
        "BP must be <185/110 before thrombolysis.",
        "Check glucose immediately: hypoglycaemia is the classic mimic.",
        "Don't rely on ABCD2 alone to triage TIA; all TIAs need urgent assessment and imaging."
      ],
      approach: [
        "Exact time last seen well; FAST plus posterior signs (vertigo, ataxia, diplopia, dysarthria, dysphagia); anticoagulants; pre-stroke function; mimics (seizure, migraine, sepsis, hypoglycaemia)."
      ],
      exam: [
        "NIHSS if trained, GCS, glucose, BP, rhythm, murmurs, carotid bruits."
      ],
      investigations: [
        "Glucose, ECG, FBC, UEC, coags; CT/CTA (transfer) before any reperfusion."
      ],
      management: [
        "Call ETS/stroke advice at first suspicion; organise retrieval; nil by mouth until swallow screen; keep SpO2 >92%, treat fever and glucose >10.",
        "Don't lower BP aggressively unless advised (except before lysis or in haemorrhage per specialist).",
        "TIA: same-day assessment, antiplatelet after haemorrhage excluded per specialist advice, imaging pathway, address AF and carotids."
      ],
      redFlags: [
        "Any acute focal deficit, reduced GCS, severe headache with deficit (haemorrhage), crescendo TIAs, deficit while anticoagulated."
      ],
      pearls: [
        "Posterior circulation stroke often presents as vertigo with a 'negative' FAST: check gait and HINTS.",
        "Wake-up strokes are timed from when last seen well, not when found.",
        "Young stroke with neck pain: think dissection."
      ],
      kalbarri: [
        "Distance is the main delay. Phone ETS before or alongside your own assessment."
      ],
      procedures: [],
      sources: [
        { title: "ACSQHC – Stroke Clinical Care Standard (June 2026)", url: "https://www.safetyandquality.gov.au/clinical-care-standards/stroke" },
        { title: "Stroke Foundation – Living Clinical Guidelines (InformMe)", url: "https://informme.org.au" }
      ]
    },

    {
      id: "seizure",
      title: "Seizure (adult and child)",
      category: "Acute & emergency",
      tags: ["status epilepticus", "midazolam", "febrile seizure", "eclampsia", "driving"],
      overview: "Terminate seizures lasting 5 minutes or more, treat reversible causes, then plan investigation, safety and driving advice.",
      patho: "Abnormal, excessive, synchronous neuronal firing from an imbalance of excitation (glutamate) and inhibition (GABA). The longer status continues, the more GABA-A receptors are internalised, which is why benzodiazepines work best early.",
      keyFacts: [
        "Status epilepticus: seizure ≥5 min or recurrent seizures without recovery.",
        "First line: midazolam (adult 10 mg IM/buccal/IN; paediatric doses weight-based per RCH, e.g. 0.15 mg/kg IV/IM or 0.3 mg/kg buccal/IN, max 10 mg). Repeat once after 5–10 min.",
        "Second line after 2 benzodiazepine doses: levetiracetam (e.g. 40–60 mg/kg IV, max per protocol), phenytoin or valproate with ETS.",
        "Simple febrile seizure: 6 months–6 years, generalised, <15 min, single in 24 h, full recovery. Doesn't need EEG or imaging.",
        "Eclampsia (>20 weeks to 6 weeks postpartum): magnesium sulfate is first line."
      ],
      approach: [
        "Witness account, duration, focal onset, tongue biting (lateral), incontinence, post-ictal confusion; triggers: sleep deprivation, alcohol withdrawal, missed medication, drugs, head injury, infection, pregnancy."
      ],
      exam: [
        "ABC, glucose, temperature, injuries, focal neuro signs, meningism, toxidrome."
      ],
      investigations: [
        "Glucose, UEC, Ca, Mg, FBC, ECG (exclude syncope/arrhythmia), beta-hCG, drug levels; first seizure needs imaging and EEG (outpatient if back to baseline with no red flags)."
      ],
      management: [
        "Recovery position, oxygen, glucose if low, time the seizure, benzodiazepine at 5 min.",
        "First unprovoked seizure: no driving (private licence usually 6 months; check Austroads), no swimming or bathing alone, refer to neurology/first seizure clinic."
      ],
      redFlags: [
        "Status, not returning to baseline, focal deficit, fever with altered mental state, head injury, anticoagulation, pregnancy, first seizure in an infant."
      ],
      pearls: [
        "Pseudo-seizures are diagnoses of exclusion. Treat as real until proven otherwise.",
        "Hyponatraemia, hypoglycaemia and alcohol withdrawal are common reversible causes.",
        "Convulsive syncope is brief (<30 s) with quick recovery."
      ],
      kalbarri: [
        "Status means retrieval: involve ETS early and prepare airway equipment. Water safety advice matters in a beach town."
      ],
      procedures: ["io-access"],
      sources: [
        { title: "RCH Clinical Practice Guidelines (seizures, febrile seizures)", url: "https://www.rch.org.au/clinicalguide/" },
        { title: "Austroads – Assessing Fitness to Drive", url: "https://austroads.gov.au/drivers-and-vehicles/assessing-fitness-to-drive" },
        { title: "Therapeutic Guidelines – Neurology (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "delirium",
      title: "Acute confusion / delirium",
      category: "Acute & emergency",
      tags: ["delirium", "4AT", "older person", "anticholinergic"],
      overview: "Acute, fluctuating disturbance of attention and awareness caused by an underlying medical problem. A medical emergency with high mortality, and often missed when hypoactive.",
      patho: "Thought to involve acetylcholine deficiency and dopamine excess, systemic inflammation crossing into the brain, and impaired cerebral metabolism. A vulnerable brain (age, dementia) needs only a small insult such as a UTI or new drug.",
      keyFacts: [
        "4AT: score ≥4 suggests delirium; 1–3 suggests cognitive impairment.",
        "Risk factors: age ≥65 (≥45 for Aboriginal and Torres Strait Islander people), dementia, previous delirium, severe illness, hip fracture.",
        "Hypoactive delirium (quiet, withdrawn) is the most commonly missed subtype.",
        "Antipsychotics don't shorten delirium; reserve the lowest dose for severe distress or danger. Avoid haloperidol in Parkinson's or Lewy body dementia."
      ],
      approach: [
        "Collateral history of baseline cognition and time course. Systematic cause search: infection, drugs (anticholinergics, opioids, benzodiazepines, new medicines), retention, constipation, pain, hypoxia, dehydration, electrolytes, alcohol withdrawal, head injury, stroke."
      ],
      exam: [
        "Obs, hydration, bladder scan/palpation, abdomen, chest, skin, neuro exam, attention test (months backwards)."
      ],
      investigations: [
        "Glucose, FBC, UEC, Ca, LFT, CRP, TSH, ECG, CXR, urine culture only if urinary symptoms (asymptomatic bacteriuria is common)."
      ],
      management: [
        "Treat causes; orientation, glasses and hearing aids, sleep hygiene, mobilisation, family at bedside, avoid restraints and catheters where possible."
      ],
      redFlags: [
        "Reduced GCS, focal signs, fever with neck stiffness, hypoxia, suspected anticoagulant head bleed."
      ],
      pearls: [
        "A positive urine dipstick in a confused older person is often a red herring.",
        "Add up the anticholinergic burden (oxybutynin, TCAs, antihistamines, some antipsychotics)."
      ],
      kalbarri: [
        "Many residents are retirees with family far away: get collateral history by phone early."
      ],
      procedures: [],
      sources: [
        { title: "ACSQHC – Delirium Clinical Care Standard (2021)", url: "https://safetyandquality.gov.au/delirium-ccs" }
      ]
    },

    {
      id: "anaphylaxis",
      title: "Anaphylaxis",
      category: "Acute & emergency",
      tags: ["adrenaline", "ASCIA", "allergy", "bee sting"],
      overview: "Adrenaline IM is the first and most important treatment. Antihistamines and steroids don't treat anaphylaxis.",
      patho: "IgE-mediated (or direct) mast cell and basophil degranulation releases histamine, tryptase and leukotrienes, causing vasodilatation, capillary leak (up to a third of plasma volume in minutes), bronchospasm and mucosal oedema.",
      keyFacts: [
        "Adrenaline IM into the outer mid-thigh: 0.01 mg/kg (0.01 mL/kg of 1:1000), max 0.5 mg. Repeat every 5 min if needed.",
        "Adrenaline devices: 150 mcg for 7.5–20 kg, 300 mcg for >20 kg (check current ASCIA device guidance for larger patients).",
        "Lie flat (sit if breathless; left lateral if pregnant). Standing up can cause cardiac arrest (empty ventricle).",
        "Fluids for hypotension: 20 mL/kg crystalloid boluses.",
        "After 2–3 IM doses with ongoing shock: adrenaline infusion per ASCIA flowchart with ETS. On beta-blockers: consider glucagon."
      ],
      approach: [
        "Acute onset with respiratory, cardiovascular or severe GI involvement after a likely allergen. Skin features are absent in a significant minority."
      ],
      exam: [
        "Airway (stridor, hoarse voice, tongue swelling), wheeze, BP, perfusion, skin, conscious state."
      ],
      investigations: [
        "None should delay treatment. Mast cell tryptase within 1–4 h supports the diagnosis later."
      ],
      management: [
        "Adrenaline, call for help, lie flat, oxygen, IV access, fluids; nebulised adrenaline as an adjunct for upper airway swelling.",
        "Observe after the last adrenaline dose per ASCIA guidance (longer or overnight for severe or nocturnal reactions, or poor access to care).",
        "Discharge with an adrenaline device, training, ASCIA action plan, allergist referral and medical alert advice."
      ],
      redFlags: [
        "Stridor, hoarse voice, persistent hypotension, collapse, need for ≥2 adrenaline doses, severe asthma."
      ],
      pearls: [
        "Isolated hypotension after a sting can be anaphylaxis even without rash.",
        "Biphasic reactions are uncommon but more likely with severe reactions or delayed adrenaline.",
        "Asthma is the biggest risk factor for fatal food anaphylaxis."
      ],
      kalbarri: [
        "Know where adrenaline is kept in the practice and health centre and check expiry dates. Bee and wasp stings in the park are realistic triggers."
      ],
      procedures: ["io-access"],
      sources: [
        { title: "ASCIA – Acute Management of Anaphylaxis", url: "https://allergy.org.au/hp/papers/acute-management-of-anaphylaxis-guidelines" },
        { title: "ASCIA – Adrenaline device prescription", url: "https://allergy.org.au/hp/anaphylaxis/adrenaline-injector-prescription" },
        { title: "ACSQHC – Acute Anaphylaxis Clinical Care Standard", url: "https://www.safetyandquality.gov.au/standards/clinical-care-standards/acute-anaphylaxis-clinical-care-standard" }
      ]
    },

    {
      id: "diabetes-emergency",
      title: "DKA, HHS and hypoglycaemia",
      category: "Acute & emergency",
      tags: ["DKA", "HHS", "SGLT2", "euglycaemic DKA", "hypo", "glucagon"],
      overview: "Check glucose and ketones in every unwell, vomiting, breathless or confused person with diabetes, including those on SGLT2 inhibitors with normal glucose.",
      patho: "Insulin deficiency plus counter-regulatory hormones drive lipolysis and hepatic ketogenesis (ketoacidosis) and hyperglycaemia with osmotic diuresis (dehydration, total-body potassium depletion). HHS has enough insulin to suppress ketosis but severe hyperosmolality. SGLT2 inhibitors can cause DKA with glucose <14.",
      keyFacts: [
        "DKA: glucose >11 mmol/L (or known diabetes), ketones ≥3 mmol/L, and pH <7.3 and/or bicarbonate <15 mmol/L.",
        "Adult DKA: 0.9% saline 1 L in the first hour; fixed-rate insulin 0.1 units/kg/h; don't start insulin until K ≥3.5 mmol/L.",
        "Add glucose when BGL <14 while continuing insulin until ketones clear.",
        "Paediatric DKA: slower fluids and close neuro observation (cerebral oedema risk). Follow paediatric protocol with ETS.",
        "Hypoglycaemia <4 mmol/L: 15 g fast carbohydrate, recheck in 15 min; if unable to swallow, IV glucose (adult e.g. 10% 150–200 mL or 50% 25–50 mL; child 10% 2 mL/kg) or glucagon 1 mg IM (0.5 mg if <25 kg)."
      ],
      approach: [
        "Precipitant: infection, missed insulin, new diagnosis, MI, pancreatitis, alcohol, steroids, SGLT2i with fasting or surgery."
      ],
      exam: [
        "Hydration, perfusion, Kussmaul breathing, ketotic breath, GCS, infection source."
      ],
      investigations: [
        "Capillary glucose and ketones, VBG (pH, HCO3, K), UEC, FBC, lipase, ECG, cultures."
      ],
      management: [
        "Resuscitate, start protocol, hourly glucose/ketones/K; ETS and retrieval for DKA/HHS.",
        "Sulfonylurea hypoglycaemia: admit and observe; it can recur for 24 h or more.",
        "Sick day rules: withhold SGLT2i and metformin when acutely unwell or fasting."
      ],
      redFlags: [
        "pH <7.1, K <3.5 or >6, reduced GCS, child with DKA (headache, bradycardia, rising BP = cerebral oedema), HHS osmolality >320."
      ],
      pearls: [
        "Serum potassium may look normal or high while total-body potassium is depleted: it falls fast with insulin.",
        "Abdominal pain and vomiting in DKA usually settle with treatment; if not, look for a surgical cause.",
        "In HHS, correct glucose and sodium slowly."
      ],
      kalbarri: [
        "DKA and HHS are retrieval cases: start fluids and protocol and call early."
      ],
      procedures: [],
      sources: [
        { title: "RACGP/Diabetes Australia – Management of type 2 diabetes (2024 edition)", url: "https://www.racgp.org.au/clinical-resources/clinical-guidelines/key-racgp-guidelines/view-all-racgp-guidelines/management-of-type-2-diabetes/introduction" },
        { title: "Therapeutic Guidelines – Diabetes (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "vertigo",
      title: "Dizziness and vertigo",
      category: "Acute & emergency",
      tags: ["BPPV", "Dix-Hallpike", "Epley", "HINTS", "posterior stroke"],
      overview: "Classify by timing and triggers rather than the word the patient uses. Peripheral causes dominate, but don't miss a posterior circulation stroke.",
      patho: "BPPV: otoconia displaced into a semicircular canal (usually posterior) move with gravity and deflect the cupula when the head is repositioned. Vestibular neuritis: inflammation of the vestibular nerve causes asymmetric tonic input. Central vertigo: brainstem or cerebellar ischaemia or haemorrhage.",
      keyFacts: [
        "Triggered episodic vertigo lasting <1 min with positional change = BPPV. Dix-Hallpike: torsional upbeating nystagmus after a few seconds' latency, fatiguing within 60 s.",
        "Acute continuous vertigo with nystagmus: use HINTS only if trained. Central features: normal head impulse, direction-changing nystagmus, skew deviation.",
        "Inability to walk unaided in acute vertigo is a central red flag.",
        "Epley manoeuvre treats posterior canal BPPV in most patients within 1–3 manoeuvres."
      ],
      approach: [
        "Episodic triggered (BPPV, orthostatic), acute continuous (neuritis vs stroke), episodic spontaneous (Ménière's with hearing loss/tinnitus, vestibular migraine).",
        "Vascular risk, headache, neck pain, diplopia, dysarthria, dysphagia, numbness."
      ],
      exam: [
        "Nystagmus, gait, cerebellar signs, cranial nerves, hearing, Dix-Hallpike (positional), lying/standing BP, ECG for presyncope."
      ],
      investigations: [
        "Glucose, ECG; imaging (MRI preferred) for suspected central cause means transfer."
      ],
      management: [
        "BPPV: Epley manoeuvre; no vestibular suppressants long term.",
        "Vestibular neuritis: short course of antiemetic/vestibular suppressant (≤3 days), early mobilisation; steroids are debated.",
        "Suspected central cause: treat as stroke."
      ],
      redFlags: [
        "Can't walk, new neuro signs, severe headache or neck pain, vertical or direction-changing nystagmus, acute deafness with vertigo (AICA stroke)."
      ],
      pearls: [
        "A normal head impulse test in a patient with continuous vertigo is worrying (suggests central).",
        "Prolonged vestibular suppressants slow compensation."
      ],
      kalbarri: [
        "Tourists lack a baseline: discuss acute continuous vertigo with ETS early."
      ],
      procedures: ["epley"],
      sources: [
        { title: "Stroke Foundation – Living Clinical Guidelines (InformMe)", url: "https://informme.org.au" },
        { title: "NSW ACI Emergency Care Institute – clinical tools", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    },

    {
      id: "febrile-child",
      title: "Febrile child",
      category: "Paediatrics",
      tags: ["fever", "SBI", "UTI", "traffic light", "neonate", "Kawasaki"],
      overview: "Most fevers are viral. Age, appearance and behaviour, not the height of the fever, decide who needs investigation and antibiotics. UTI is the commonest serious bacterial infection.",
      patho: "Pyrogenic cytokines (IL-1, IL-6, TNF) reset the hypothalamic set point. Young infants have immature immunity and non-specific signs, so serious bacterial infection (UTI, bacteraemia, meningitis) and HSV are harder to detect.",
      keyFacts: [
        "Fever: ≥38.0°C.",
        "≤21 days (corrected): full septic work-up (FBE, CRP, blood, urine and CSF cultures ± CXR) and empiric IV antibiotics regardless of appearance; add aciclovir if unwell.",
        "22–28 days: admit; LP and antibiotics may be deferred if well with low-risk markers.",
        "1–3 months: lower threshold for investigation; discharge only if source found, well, reassuring markers and follow-up in 24–48 h.",
        "Red traffic-light features: pale/mottled/cyanosed, no response to social cues, weak or high-pitched cry, grunting, SpO2 <90%, non-blanching rash, bulging fontanelle, neck stiffness, focal seizures.",
        "Shock: fluid bolus 10–20 mL/kg 0.9% saline, reassess."
      ],
      approach: [
        "Age, immunisations, duration, focus, intake and wet nappies, contacts, travel, rash, previous UTI."
      ],
      exam: [
        "Full obs with age-appropriate norms, capillary refill, hydration, ENT, chest, abdomen, skin (including nappy area), joints, fontanelle."
      ],
      investigations: [
        "Urine (clean catch or catheter, not bag) for any febrile infant without a clear source; bloods per age band."
      ],
      management: [
        "Well, clear viral source: fluids, antipyretic for comfort, written safety-netting with a review time.",
        "Unwell: manage as sepsis (IV/IO access, cultures, antibiotics per local guideline, fluid bolus) and transfer."
      ],
      redFlags: [
        "Any red feature, age <3 months, petechiae with fever, reduced urine output, parental concern of deterioration."
      ],
      pearls: [
        "Response to paracetamol doesn't separate serious from benign illness.",
        "Fever ≥5 days: check Kawasaki criteria (conjunctivitis, oral changes, rash, extremity changes, cervical node). Incomplete Kawasaki is common in infants.",
        "Petechiae only above the nipple line after coughing/vomiting in a well child are usually benign, but observe."
      ],
      kalbarri: [
        "Holiday families are far from their usual GP: write the safety-net plan down. Low threshold to discuss infants with ETS/Geraldton paediatrics."
      ],
      procedures: ["io-access"],
      sources: [
        { title: "RCH/PIC Clinical Practice Guideline – Febrile child", url: "https://www.rch.org.au/clinicalguide/guideline_index/Febrile_child/" },
        { title: "RCH Clinical Practice Guidelines index (sepsis, UTI, Kawasaki)", url: "https://www.rch.org.au/clinicalguide/" }
      ]
    },

    {
      id: "child-breathing",
      title: "Child with breathing difficulty (croup, bronchiolitis, wheeze)",
      category: "Paediatrics",
      tags: ["croup", "dexamethasone", "bronchiolitis", "asthma", "stridor"],
      overview: "Separate upper airway (stridor) from lower airway (wheeze, crackles) problems, grade severity, and keep the child calm.",
      patho: "Croup: parainfluenza causes subglottic oedema, the narrowest part of a child's airway, so small swelling greatly increases resistance (Poiseuille). Bronchiolitis: RSV causes small airway inflammation, mucus and air trapping in infants. Preschool wheeze and asthma: bronchoconstriction responsive to salbutamol.",
      keyFacts: [
        "Croup, mild (stridor only when upset) with risk factors or moderate: dexamethasone 0.15 mg/kg oral or prednisolone 1 mg/kg oral.",
        "Severe croup: dexamethasone 0.6 mg/kg (max 12 mg) plus nebulised adrenaline; life-threatening: nebulised adrenaline 5 mL of 1:1000, repeat as needed.",
        "Observe at least 3 h after nebulised adrenaline (longer if overnight, limited access to care or recurrent stridor).",
        "Bronchiolitis: supportive care; oxygen if SpO2 persistently <90%; no salbutamol, steroids, antibiotics or adrenaline.",
        "Asthma in children: salbutamol 6 puffs (<6 years) or 12 puffs (≥6 years) via spacer, repeat every 20 min in the first hour."
      ],
      approach: [
        "Age, onset, barking cough, stridor at rest, feeding, apnoea, choking episode, atopy, previous episodes."
      ],
      exam: [
        "Appearance, work of breathing, RR, SpO2, recession, tracheal tug, colour, agitation or drowsiness; don't examine the throat in suspected epiglottitis."
      ],
      investigations: [
        "Clinical diagnosis; no routine X-ray or bloods in typical croup or bronchiolitis."
      ],
      management: [
        "Croup: steroid for all with stridor; adrenaline for severe; keep with parent.",
        "Bronchiolitis: small frequent feeds or NG fluids; high-flow per local capacity; transfer if increasing oxygen need or apnoea."
      ],
      redFlags: [
        "Biphasic or soft stridor, drooling, toxic appearance (epiglottitis, bacterial tracheitis), cyanosis, exhaustion, apnoea, infant <6 weeks with bronchiolitis, poor feeding <50%."
      ],
      pearls: [
        "Hypoxia is a late sign in croup.",
        "Bronchiolitis typically worsens on days 2–3 of illness: tell parents.",
        "Sudden stridor without a viral prodrome: think foreign body."
      ],
      kalbarri: [
        "Nocturnal croup is common. With 2 hours to Geraldton, involve ETS early for severe cases and observe longer."
      ],
      procedures: [],
      sources: [
        { title: "RCH CPG – Croup (laryngotracheobronchitis)", url: "https://www.rch.org.au/clinicalguide/guideline_index/Croup_laryngotracheobronchitis/" },
        { title: "RCH Clinical Practice Guidelines (bronchiolitis, asthma)", url: "https://www.rch.org.au/clinicalguide/" }
      ]
    },

    {
      id: "paeds-gastro",
      title: "Vomiting and diarrhoea in children",
      category: "Paediatrics",
      tags: ["gastroenteritis", "dehydration", "ORS", "ondansetron"],
      overview: "Most children rehydrate orally. Assess dehydration well and look for surgical and systemic mimics.",
      patho: "Viral infection (rotavirus, norovirus) damages enterocytes, causing malabsorption and secretory losses. Children have a high surface-area-to-weight ratio and turnover, so they dehydrate quickly.",
      keyFacts: [
        "Best dehydration signs: prolonged capillary refill, abnormal skin turgor and abnormal (deep) respiratory pattern.",
        "Oral rehydration: aim for 10 mL/kg/h of ORS in small frequent sips.",
        "Ondansetron (oral, >6 months): 2 mg for 8–15 kg, 4 mg for 15–30 kg, 8 mg for >30 kg; ongoing 0.15 mg/kg (max 8 mg) 8-hourly.",
        "If oral fails: NG rehydration is preferred over IV where possible.",
        "Check electrolytes and glucose before IV fluids; shock needing ≥40 mL/kg of boluses means transfer."
      ],
      approach: [
        "Duration, frequency, blood or bile, pain, urine output, intake, contacts, travel, water source."
      ],
      exam: [
        "Weight (compare previous), CRT, turgor, mucous membranes, eyes, fontanelle, mental state, abdomen."
      ],
      investigations: [
        "Usually none; glucose if lethargic; stool culture if bloody, prolonged or outbreak."
      ],
      management: [
        "ORS trial, single ondansetron dose if vomiting, written plan; review within 24 h if at risk."
      ],
      redFlags: [
        "Bilious vomit, blood with systemic illness, severe abdominal pain or distension, shock, lethargy, age <6 months, diabetes (DKA)."
      ],
      pearls: [
        "Vomiting without diarrhoea is not gastroenteritis until you've excluded UTI, DKA, raised ICP, intussusception and appendicitis.",
        "Intussusception: episodic inconsolable crying with pallor, 3 months–3 years; red-currant stool is a late sign."
      ],
      kalbarri: [
        "Summer heat and camping families: make sure the plan is achievable (clean water, ORS available)."
      ],
      procedures: [],
      sources: [
        { title: "RCH CPG – Gastroenteritis", url: "https://www.rch.org.au/clinicalguide/guideline_index/Gastroenteritis/" },
        { title: "RCH Clinical Practice Guidelines (dehydration, NG fluids)", url: "https://www.rch.org.au/clinicalguide/" }
      ]
    },

    {
      id: "snakebite",
      title: "Snakebite",
      category: "Environmental, bites & injury",
      tags: ["envenomation", "antivenom", "PIB", "VICC", "brown snake", "dugite"],
      overview: "Manage every suspected bite as potentially serious until serial bloods and observation exclude envenoming. WACHS guidance: manage with ETS (1800 422 190) and toxicologists via WA Poisons (13 11 26).",
      patho: "Brown snake venom contains a prothrombin activator that consumes clotting factors: venom-induced consumption coagulopathy (VICC), raised INR, low fibrinogen, very high D-dimer. Early collapse is from transient hypotension. Other syndromes: presynaptic or postsynaptic neurotoxicity (ptosis first), myotoxicity (CK rise, renal injury) and thrombotic microangiopathy.",
      keyFacts: [
        "Bloods on arrival: FBC, UEC, CK, INR, APTT, fibrinogen, D-dimer. If normal, repeat 1 h after PIB removal, then 6 h and 12 h after PIB removal (WACHS).",
        "Observe hourly for at least 12 h after PIB removal, with neuro exam at baseline, 1, 6 and 12 h; discharge at 12 h only if well and labs confirmed normal.",
        "Point-of-care INR devices can't be used to assess coagulopathy (WACHS).",
        "Remove the PIB once antivenom has been given or full assessment (including labs) shows no envenoming; in envenomed patients it may come off midway through the AV infusion as advised.",
        "Antivenom type is chosen with ETS/toxicologist advice on geography and clinical/lab findings. One vial of the appropriate antivenom is generally sufficient (Isbister, MJA)."
      ],
      approach: [
        "Time of bite and PIB application, circumstances, symptoms: headache, nausea, vomiting, abdominal pain, collapse, seizure, bleeding, blurred vision, weakness, dark urine."
      ],
      exam: [
        "Leave the PIB on. Obs, bite site (often trivial), oozing from gums or cannula, ptosis, diplopia, dysarthria, bulbar or limb weakness, muscle tenderness."
      ],
      investigations: [
        "Lab coags, CK, UEC, FBC with film, urinalysis (myoglobin/haemoglobin), ECG. Venom detection kit only on toxicologist advice."
      ],
      management: [
        "First aid: pressure immobilisation bandage and whole-patient immobilisation; don't wash, cut or tourniquet.",
        "Prepare for antivenom: two IV lines, adrenaline drawn up, resuscitation equipment; give AV per ETS/toxicology; treat anaphylaxis to AV with adrenaline.",
        "FFP and cryoprecipitate are not routinely used before antivenom; discuss with toxicologist."
      ],
      redFlags: [
        "Collapse, seizure, abnormal coags, neurotoxic signs, rising CK, oliguria/AKI, falling platelets with haemolysis (TMA)."
      ],
      pearls: [
        "The bite site is usually unremarkable in brown snake bites. Don't be reassured by it.",
        "Sudden early collapse that recovers is typical of brown snake envenoming.",
        "Neurotoxicity from presynaptic toxins doesn't reverse with antivenom once established: early recognition matters."
      ],
      kalbarri: [
        "Gorge bites can take hours to reach care; record exactly when the PIB went on.",
        "Confirm what antivenom Kalbarri holds; this decides treat-locally versus retrieve."
      ],
      procedures: ["pib"],
      sources: [
        { title: "WACHS Snakebite Management Guideline (v7.03, Nov 2024)", url: "https://www.wacountry.health.wa.gov.au/~/media/WACHS/Documents/About-us/Policies/Snakebite-Management-Guideline.pdf" },
        { title: "PCH ED guideline – Snake bite", url: "https://pch.health.wa.gov.au/For-health-professionals/Emergency-Department-Guidelines/Snake-bite" },
        { title: "Isbister et al. Snakebite in Australia: a practical approach (MJA 2013)", url: "https://www.mja.com.au/journal/2013/199/11/snakebite-australia-practical-approach-diagnosis-and-treatment" }
      ]
    },

    {
      id: "marine",
      title: "Marine stings and spine injuries",
      category: "Environmental, bites & injury",
      tags: ["bluebottle", "stingray", "stonefish", "sea urchin", "hot water"],
      overview: "Kalbarri is south of the tropics: bluebottles and penetrating spines (stingray, venomous fish, sea urchin) are the realistic presentations.",
      patho: "Jellyfish nematocysts discharge venom on contact. Fish and stingray venoms are heat-labile proteins, which is why hot water relieves pain. Stingray barbs also cause deep penetrating wounds with retained sheath material and contamination.",
      keyFacts: [
        "Bluebottle: pick off tentacles, rinse with seawater, hot water immersion at about 45°C (tolerable) for 20 min. No vinegar, no pressure bandage.",
        "Stingray/venomous fish/sea urchin: hot water immersion (tolerable, about 45°C) for up to 90 min, plus analgesia (regional block helps).",
        "Test the water with the unaffected hand: pain and numbness impair heat perception and cause scalds.",
        "Stonefish antivenom for severe persistent pain or systemic features on Poisons advice.",
        "Image for retained spines (X-ray or US); explore, irrigate, tetanus."
      ],
      approach: [
        "What, where, when; local vs systemic symptoms; retained material; tetanus status."
      ],
      exam: [
        "Wound depth and site (chest/abdomen = surgical), neurovascular status, joint involvement, obs."
      ],
      investigations: [
        "Imaging for foreign body (may need Geraldton); bloods only if systemic."
      ],
      management: [
        "Hot water, analgesia, wound exploration and irrigation, remove fragments, leave stingray/penetrating wounds open or only loosely closed.",
        "Antibiotics for an infected or high-risk marine wound must cover skin flora AND marine gram-negatives. Oral adult: flucloxacillin 500 mg (child 12.5 mg/kg) PO 6-hourly (or cephalexin) PLUS doxycycline 100 mg PO 12-hourly (or ciprofloxacin). Severe/systemic: ceftriaxone 2 g IV daily PLUS doxycycline 100 mg IV/PO 12-hourly (covers Vibrio and Aeromonas); discuss with ETS. Review at 48 h — stingray wounds commonly get infected."
      ],
      redFlags: [
        "Penetrating chest/abdominal wound, severe delayed generalised pain with hypertension (Irukandji-like), spreading infection, systemic toxicity."
      ],
      pearls: [
        "Sea urchin spines in joints cause chronic synovitis: refer for removal.",
        "Stingray wounds commonly get infected: review in 48 h."
      ],
      kalbarri: [
        "Keep a thermometer and basin ready for hot water immersion; fishing and reef walking make spine and hook injuries common."
      ],
      procedures: ["hot-water", "digital-block", "laceration"],
      sources: [
        { title: "NSW ACI ECI – Non-venomous marine stings", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools/non-venomous-marine-stings" },
        { title: "NSW ACI ECI – Venomous marine stings", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools/venomous-marine-stings" },
        { title: "Berling & Isbister – Marine envenomations (Aust Fam Physician 2015)", url: "https://www.racgp.org.au/afp/2015/january-february/marine-envenomations" },
        { title: "Foote et al – Australian Mid-West Coastal Marine Wound Infections Study (AFP 2017; Carnarvon & Exmouth)", url: "https://www.racgp.org.au/afp/2017/december/marine-infections-study" }
      ]
    },

    {
      id: "heat",
      title: "Heat illness and heat stroke",
      category: "Environmental, bites & injury",
      tags: ["hyperthermia", "cold water immersion", "exertional", "hyponatraemia"],
      overview: "Heat stroke is core temperature above 40°C with CNS dysfunction. Cooling is the treatment: cool first, transport second.",
      patho: "Heat gain (exertion, environment) exceeds loss (sweating, radiation, convection). Above about 40°C, proteins denature, the gut becomes leaky (endotoxaemia) and a SIRS-like response with DIC, rhabdomyolysis, AKI and liver injury follows. Damage depends on degree and duration of hyperthermia.",
      keyFacts: [
        "Cold water immersion (neck down in ice water) is the gold standard; ANZCOR 2020 recommends whole-body cold water immersion where possible.",
        "Measure rectal (core) temperature; stop active cooling at about 38.5–39°C to avoid overshoot.",
        "If no immersion: strip, soak with water and fan continuously; add ice packs to neck, axillae and groin.",
        "Exercise-associated hyponatraemia (drank lots of water): confusion or seizures with Na <135. Avoid hypotonic fluids; give hypertonic saline per ETS.",
        "Heat exhaustion: normal mental state, temperature usually <40°C."
      ],
      approach: [
        "Exertion, hours in the heat, water carried and drunk, alcohol/drugs, medicines (diuretics, anticholinergics, antipsychotics, stimulants), age extremes."
      ],
      exam: [
        "GCS, core temp, obs, hydration, seizures, signs of rhabdomyolysis."
      ],
      investigations: [
        "Glucose, sodium (POC), UEC, CK, LFT, coags, FBC, ECG, urine."
      ],
      management: [
        "Cool immediately; protect airway; benzodiazepine for seizures or shivering; IV fluid guided by sodium and perfusion; treat hypoglycaemia; ETS and retrieval for heat stroke."
      ],
      redFlags: [
        "Confusion, seizure, collapse, temperature >40°C, hyponatraemia, rising CK or creatinine, coagulopathy."
      ],
      pearls: [
        "Antipyretics don't work: the set point is normal.",
        "Sweating may still be present in exertional heat stroke.",
        "Delaying cooling to transport is the commonest avoidable error."
      ],
      kalbarri: [
        "The gorges can reach about 40°C with no drinking water; visitors are advised to carry 3–4 L per person per day. Plan a cold-water immersion setup before summer."
      ],
      procedures: ["cold-water-immersion"],
      sources: [
        { title: "National Trauma Research Institute – Exertional heat stroke treatment (ANZCOR 2020)", url: "https://nationaltraumacentre.gov.au/news/exertional-heat-stroke-treatment-in-austere-settings/" },
        { title: "ACEM – Heat Health resource", url: "https://acem.org.au/getmedia/2496aaa3-3dcc-4c63-8769-e24736f73710/Heat_Health_Resource_v2-3" },
        { title: "WA Government – Kalbarri National Park heat and water warning", url: "https://www.wa.gov.au/government/media-statements/McGowan%20Labor%20Government/Take-care-in-WA%27s-national-parks-20181031" }
      ]
    },

    {
      id: "head-injury",
      title: "Head injury",
      category: "Environmental, bites & injury",
      tags: ["TBI", "Canadian CT head rule", "PECARN", "anticoagulation"],
      overview: "Most head injuries are minor. Without local CT, the imaging decision is a transfer decision: use validated rules.",
      patho: "Primary injury occurs at impact (contusion, axonal shear, vessel tear). Secondary injury follows from hypoxia, hypotension, raised ICP and seizures. An extradural haematoma (middle meningeal artery) can follow a lucid interval; subdurals (bridging veins) are common in elderly and anticoagulated patients.",
      keyFacts: [
        "Canadian CT Head Rule (GCS 13–15 with LOC, amnesia or disorientation; not anticoagulated). High risk: GCS <15 at 2 h, suspected open/depressed fracture, signs of basal skull fracture, vomiting ≥2 episodes, age ≥65.",
        "Medium risk: amnesia for >30 min before impact; dangerous mechanism (pedestrian struck, ejected, fall from >3 ft or 5 stairs).",
        "Children: PECARN-based rules; for intermediate risk, observation for 4–6 h from injury is an alternative to CT (RCH).",
        "Anticoagulated or antiplatelet patients have a lower threshold for CT and need reversal advice if bleeding.",
        "Avoid hypoxia (SpO2 <90%) and hypotension (SBP <90): each worsens outcome."
      ],
      approach: [
        "Mechanism, LOC, amnesia, vomiting, seizure, headache, intoxication, anticoagulants; in children consider non-accidental injury."
      ],
      exam: [
        "GCS (serial), pupils, focal signs, scalp, basal skull signs (raccoon eyes, Battle's sign, CSF leak, haemotympanum), C-spine (Canadian C-spine/NEXUS), secondary survey."
      ],
      investigations: [
        "CT per rule (transfer); coags if anticoagulated; glucose and alcohol level if altered."
      ],
      management: [
        "Minor: discharge with written advice and a responsible adult for 24 h.",
        "Moderate/severe: airway protection, C-spine precautions, head up 30°, avoid hypoxia/hypotension, ETS and urgent retrieval."
      ],
      redFlags: [
        "Falling GCS, unequal pupils, focal deficit, seizure, repeated vomiting, worsening headache, anticoagulation, dangerous mechanism."
      ],
      pearls: [
        "Intoxication confounds GCS: never attribute a low GCS to alcohol until injury is excluded.",
        "Elderly patients on anticoagulants can bleed late: give clear return advice."
      ],
      kalbarri: [
        "Gorge and cliff falls are high-energy: treat as multi-trauma. Make the CT decision early because transfer takes hours."
      ],
      procedures: [],
      sources: [
        { title: "RCH/PIC CPG – Head injury", url: "https://www.rch.org.au/clinicalguide/guideline_index/Head_injury/" },
        { title: "NSW ACI Emergency Care Institute – clinical tools", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    },

    {
      id: "burns",
      title: "Burns",
      category: "Environmental, bites & injury",
      tags: ["first aid", "TBSA", "Parkland", "Fiona Stanley", "Perth Children's", "escharotomy", "chemical", "electrical", "Acticoat", "Mepilex Ag"],
      overview: "Manage as trauma first: complete the primary survey before focusing on the burn. Then cool, keep warm, assess size and depth, give analgesia and call the burns unit early. In Kalbarri the key early decision is transfer or not, because it decides how you dress the burn.",
      patho: "Heat coagulates the centre of the burn (zone of coagulation). Around it, a zone of stasis can still be saved by prompt cooling and good resuscitation, or lost to drying, infection and hypoperfusion; outside that is a zone of hyperaemia. Large burns cause systemic capillary leak (burn shock) over the first 24 h, with fluid sequestered into burnt and unburnt tissue. Inhaled heat and smoke cause upper-airway oedema that progresses over hours, and carbon monoxide or cyanide toxicity in enclosed-space fires.",
      keyFacts: [
        "Depth: epidermal = red, painful, no blisters, heals <7 days. Superficial dermal = thin-walled blisters, pink base that blanches, wet and very painful, heals <14 days without scarring. Deep dermal = mottled red/white, thick blisters, sluggish or absent blanching, reduced sensation, little ooze, 14–28 days, scars. Full thickness = white, leathery or charred, no blanching, painless.",
        "TBSA: Lund–Browder chart (always in children, as head and leg proportions change with age); rule of nines is a rough adult guide; the patient's palm plus fingers ≈ 1%. Count only dermal and full-thickness burns, never simple erythema.",
        "IV burn fluids: adults >20% TBSA (EMSB/RAH; some ED texts use >15%); children >10%.",
        "Modified Parkland: 3 mL × kg × %TBSA of Hartmann's (0.9% saline if unavailable) over 24 h, timed from the injury, not arrival. Give half in the first 8 h and half over the next 16 h. Add glucose-containing maintenance fluid in children, not adults. Avoid colloid in the first 24 h.",
        "Urine output targets: adults 0.5–1 mL/kg/h; high-voltage electrical or pigmenturia 1–2 mL/kg/h. Catheterise anyone on burn fluids.",
        "Analgesia: intranasal fentanyl 1–2 microg/kg (children, no IV needed, repeat every 5–10 min); IV morphine 0.1–0.2 mg/kg or fentanyl 1–2 microg/kg titrated; IV ketamine 0.2–0.3 mg/kg over 10 min as an adjunct. Minor burns: paracetamol, ibuprofen (over 6 months), oxycodone 0.1–0.2 mg/kg. IM, SC and oral absorption are unreliable in major burns.",
        "Burns are tetanus-prone wounds: give tetanus vaccine (and immunoglobulin if indicated) per the Australian Immunisation Handbook."
      ],
      approach: [
        "Mechanism: flame, scald, contact, chemical (agent and concentration), electrical (voltage, AC/DC, lightning), bitumen, friction.",
        "Time of injury, and the first aid given (water? how long?).",
        "Enclosed space or smoke exposure (carbon monoxide), explosion, fall or vehicle crash: look for other injuries.",
        "Age, comorbidities (cardiac, respiratory, renal, diabetes), pregnancy, psychiatric illness; last tetanus dose.",
        "Social: who will do dressings, and can they get to review? Children: is the story consistent with the burn pattern and the child's development?"
      ],
      exam: [
        "Primary survey with C-spine care. Airway clues: facial burns, singed nasal hair, burnt lips, soot in the mouth or sputum, hoarse or changed voice (early), stridor and distress (late).",
        "Breathing: circumferential chest burns can restrict ventilation. Circulation: shock is unusual early from the burn alone, so look for bleeding.",
        "Disability: reduced GCS suggests carbon monoxide, head injury or other intoxication. Exposure: keep the patient warm while examining.",
        "Burn map: Lund–Browder chart for TBSA, depth (reassess after deroofing blisters), circumferential burns, distal perfusion (capillary refill, sensation) hourly, and special areas: face, hands, feet, perineum and major joints.",
        "Electrical: look for entry and exit wounds (scalp, hands, feet), do a full documented neurological examination, check compartments. Eyes in facial or chemical burns: fluorescein."
      ],
      investigations: [
        "Major burns: FBC/Hb, UEC, glucose, venous gas with carboxyhaemoglobin, group and hold, urinalysis (myoglobin or pigment), trauma imaging as indicated.",
        "Electrical: 12-lead ECG for all. CK and serial troponin, plus 24 h cardiac monitoring, if loss of consciousness, arrest, an abnormal ECG, cardiac history or high-voltage injury."
      ],
      management: [
        "First aid (useful up to 3 h after injury): remove hot or soaked clothing and jewellery, then cool running tap water for 20 min. Never use ice. Keep the rest of the patient warm with a warm room and blankets, because hypothermia is a major risk in children and large burns.",
        "Hydrogels (e.g. Burn Aid) cool less effectively than water. Use them only if there is no water, for no more than 20 min, avoid large trunk areas and small children, and never on chemical burns.",
        "Chemical: wear PPE, remove contaminated clothing, brush off powders, then irrigate with large volumes of lukewarm running water down to the floor (up to 2 h, longer for alkali) until the burning stops. Do not use water for elemental sodium, potassium or lithium, phenol or dry lime. Eyes: continuous irrigation until ophthalmology review. Call WA Poisons 13 11 26, especially for hydrofluoric acid.",
        "Electrical: C-spine precautions, ECG, neurological examination and compartment checks. High-voltage injury needs IV fluids regardless of the visible skin burn, plus a catheter and urine output of 1–2 mL/kg/h.",
        "Bitumen: cool with water until the bitumen is cold, leave it on, and later soften with soft paraffin.",
        "Major burn: oxygen; two large-bore IV lines (through burnt skin if necessary); Parkland fluids; IDC; NGT if >20% (adult) or >10% (child); titrated IV opioid; elevate limbs.",
        "Intubate early if there are airway burn signs and the patient faces a long transfer. Swelling worsens over hours, and a delayed tube may be impossible.",
        "Before transfer: wrap loosely in cling film (not the face, not chemical burns, never tight around a limb), cover with dry linen and keep warm. Don't debride or apply silver dressings. Keep nil by mouth.",
        "Escharotomy: consider for circumferential deep dermal or full-thickness burns with worsening distal perfusion or poor ventilation when transfer is delayed. Do it only after discussion with the burns consultant; watch for the common peroneal nerve, superficial radial nerve, ulnar nerve and the cephalic and great saphenous veins.",
        "Minor burn kept local: clean with an antiseptic sponge, shave hair in a 2.5 cm margin (not eyebrows), deroof blisters and remove loose tissue, then reassess depth.",
        "Epidermal burns: moisturiser 2–3 times daily, wash before reapplying, and sun protection for months.",
        "Superficial dermal burns: silver dressing. Acticoat: wet it with water, not saline, keep it damp under Hypafix and crepe, change every 3 days. Mepilex Ag: can stay up to 7 days, but not on the perineum. Always use silver for burns contaminated by petrol, oil, sauces, radiator or dirty water. No prophylactic antibiotics.",
        "Review minor burns within 3 days, then every 3–7 days. Discuss with the burns unit if a burn is not healing by 10–14 days.",
        "Facial burns: eye check within 12 h, clean every 6 h, soft paraffin to raw areas, nurse sitting up at about 45°.",
        "Admit or transfer even small burns if pain isn't controlled orally, infection needs IV antibiotics, the patient needs leg elevation and bed rest, can't manage dressings or has no support at home, or can't get to follow-up."
      ],
      redFlags: [
        "Burns unit referral criteria (ANZBA): >10% TBSA; face, hands, feet, genitals, perineum or major joints; any full-thickness burn; circumferential burns; inhalation injury; electrical or chemical burns; associated trauma; extremes of age; significant comorbidity, pregnancy or psychiatric illness; and any burn you're not comfortable sending home.",
        "Immediate transfer: >10% TBSA, full thickness >5%, high-risk sites, circumferential burns, inhalation injury, suspected non-accidental injury.",
        "Suspected non-accidental injury in a child: refer and admit regardless of burn size."
      ],
      pearls: [
        "The burn is distracting. Finish the primary survey, look for other injuries and protect the C-spine after electrical injury or explosion.",
        "Voice change is the early airway sign; stridor is late.",
        "Scalds are deepest where clothing is thick or where liquid pools in skin folds and creases, so remove soaked clothing at once.",
        "Burns deepen over 48–72 h, especially if they dry out or become infected. Reassess the depth at each dressing change.",
        "Calculate fluids from the time of injury. If the patient arrives 3 h late, the first half of the 24-h volume is due over the next 5 h.",
        "Deep dermal and full-thickness burns need burns unit input before you choose a dressing: cling film if transferring, silver if they agree to outpatient review."
      ],
      kalbarri: [
        "Common local patterns: campfire coals (children stepping on coals buried in sand), BBQ and hot-oil burns, motorbike exhaust contact burns, sunburn in visitors, plus chemical burns from farm chemicals and pool chlorine.",
        "Keep ready: cling film, Lund–Browder charts, an intranasal fentanyl atomiser, warm blankets and a heater, Acticoat or Mepilex Ag, Hypafix and crepe.",
        "Road transfer to Geraldton takes about 2 h, so plan analgesia, fluids and warming for the whole trip, not just the first hour."
      ],
      referral: [
        "Locally: Kalbarri Health Centre, 5 Kaiber St, (08) 9937 0100. Confirm the current after-hours arrangement: the after-hours front door may route through Healthdirect, and on-call cover varies with staffing. Use the WACHS Emergency Telehealth Service (ETS) early. It gives country sites 24/7 video access to specialist emergency clinicians for airway, fluid and transfer decisions.",
        "Adults (16 and over): State Adult Burns Service, Fiona Stanley Hospital. Phone the FSH Helpdesk on (08) 6152 2222 and ask for the Burns Registrar. If unavailable, the Burns Clinical Nurse Consultant is on (08) 6152 7611, 7:30am–4pm weekdays. The walk-in outpatient clinic runs 10–11am Monday to Friday for non-urgent follow-up.",
        "Children (under 16): Perth Children's Hospital Burns Service, (08) 6456 2222. In hours ask for the Burns CNC or on-call Burns Registrar; after hours ask for the on-call Burns Registrar or Consultant. Then complete an e-referral for outpatient follow-up. The walk-in burns clinic runs Monday to Friday at 10am.",
        "After hours or emergency: call the burns registrar via the switchboards above (24/7) and connect to ETS. For retrieval, RFDS Western Operations is on 1800 625 800 (24/7); the WACHS Command Centre coordinates interhospital transfers with RFDS and St John Ambulance. Life-threatening emergencies: 000.",
        "Regional: Geraldton Health Campus, 24-hour ED, switchboard (08) 9956 2222. For stabilisation or admission when the burns unit agrees regional care is appropriate (e.g. pain control, IV antibiotics, dressings).",
        "Chemical burns, including hydrofluoric acid: WA Poisons Information Centre, 13 11 26 (24 h).",
        "With consent, send photos via a secure clinical channel. They help the burns registrar decide between transfer, telehealth and outpatient review.",
        "Follow-up locally: GP or practice nurse dressings every 3–7 days, telehealth review with the burns unit, and the Patient Assisted Travel Scheme (PATS) for trips to Perth clinics."
      ],
      procedures: [],
      sources: [
        { title: "LearnEM – ABCDs of Emergency Medicine, Ch 26: Emergency Management of Burns (2021) – provided" },
        { title: "LearnEM – Clinical Management Summary: Management of Burns (2020) – provided" },
        { title: "CALHN Royal Adelaide Hospital Burns Unit – First aid and emergency management of adult burns, 2023 Practice Guidelines (EMSB-consistent) – provided", url: "https://rah.sa.gov.au/health-professionals/clinical-services/surgical/burns-surgery" },
        { title: "Fiona Stanley Hospital – State Adult Burns Service referral", url: "https://fionastanley.health.wa.gov.au/For-health-professionals/Refer-a-patient/Service-specific-referrals/State-Adult-Burns-Service-referrals" },
        { title: "Perth Children's Hospital – Burns Service", url: "https://www.pch.health.wa.gov.au/Our-services/Burns" },
        { title: "PCH ED guideline – Burns", url: "https://pch.health.wa.gov.au/For-health-professionals/Emergency-Department-Guidelines/Burns" },
        { title: "WACHS – Emergency Telehealth Service", url: "https://www.wacountry.health.wa.gov.au/Our-patients/Telehealth/Emergency-Telehealth-Service" },
        { title: "WACHS Command Centre – Acute Patient Transfer Coordination", url: "https://wacountry.health.wa.gov.au/Our-services/Command-Centre/Acute-Patient-Transfer-Coordination" },
        { title: "RFDS Western Operations – Transporting Your Patient", url: "https://www.flyingdoctor.org.au/assets/files/Transporting_Your_Patient_2nd_Ed_RFDS_Western_Operations_2015_with_Bookmarks.pdf" },
        { title: "ANZBA – Emergency Management of Severe Burns (EMSB) course", url: "https://anzba.org.au/care/emsb/" }
      ]
    },

    {
      id: "wounds",
      title: "Lacerations, wounds and fish hooks",
      category: "Environmental, bites & injury",
      tags: ["suturing", "tetanus", "fish hook", "wound infection", "bites"],
      overview: "Explore, irrigate, close appropriately, and get tetanus right. Check function distal to every hand or limb wound.",
      patho: "Healing goes through haemostasis, inflammation (days 1–4), proliferation (granulation, epithelialisation, days 4–21) and remodelling (months). Contamination, dead tissue, tension and foreign bodies impair healing and raise infection risk.",
      keyFacts: [
        "Tetanus-prone wound with <3 doses or unknown history: tetanus vaccine plus tetanus immunoglobulin. ≥3 doses: vaccine if last dose >5 years ago (tetanus-prone) or >10 years ago (clean minor wound).",
        "Suture removal: face 3–5 days, scalp 7–10, trunk and arms 7–10, back 10–14, legs 10–14, over joints and hands 10–14.",
        "Suture size: face 5-0/6-0, hands 4-0/5-0, limbs and trunk 4-0, scalp 3-0/4-0 or staples.",
        "Primary closure is reasonable for most clean wounds within 12–24 h (longer on face); bites and heavily contaminated wounds: delayed closure or no closure, except the face.",
        "Lidocaine max 3 mg/kg plain, 7 mg/kg with adrenaline (1% = 10 mg/mL)."
      ],
      approach: [
        "Mechanism, time, contamination (soil, sea or fresh water, bite), glass, hand dominance and occupation, tetanus, immune status, anticoagulants."
      ],
      exam: [
        "Neurovascular status distal to the wound before anaesthesia, tendon function against resistance, explore in a bloodless field under good light."
      ],
      investigations: [
        "X-ray for glass or metal, or suspected fracture (glass >2 mm is usually visible on X-ray)."
      ],
      management: [
        "Irrigate (tap water is as good as saline), debride, close with glue, strips or sutures depending on site and tension.",
        "Antibiotics are not routine for clean wounds. Bites, hand wounds or immunocompromised: amoxicillin+clavulanate 875/125 mg PO 12-hourly (child 22.5 mg/kg of the amoxicillin component 12-hourly) — 5 days as prophylaxis, 5–10 days if already infected. Penicillin allergy: metronidazole 400 mg PO 12-hourly PLUS doxycycline 100 mg PO 12-hourly. Severe/for IV: amoxicillin+clavulanate 1.2 g IV 8-hourly. Water-contaminated wounds: see Marine stings and wounds for Vibrio/Aeromonas cover."
      ],
      redFlags: [
        "Tendon or nerve injury, joint penetration, arterial bleeding, high-pressure injection, fight bite over MCP joint, wounds near the eye."
      ],
      pearls: [
        "A 'fight bite' over the knuckles goes into the joint until proven otherwise: explore with the hand in a fist position and give antibiotics.",
        "Lidocaine with adrenaline is safe for most finger and toe blocks in healthy patients.",
        "Glue the scalp by tying hair across the wound (hair apposition technique)."
      ],
      kalbarri: [
        "Fishing tourism means many hook injuries; keep wire cutters in the procedure room."
      ],
      procedures: ["laceration", "digital-block", "fish-hook", "abscess"],
      sources: [
        { title: "Australian Immunisation Handbook – tetanus", url: "https://immunisationhandbook.health.gov.au" },
        { title: "Austin Health – Local anaesthetic toxicity (max doses)", url: "https://austin.org.au/Assets/Files/Local%20Anaesthetics.July%202023[1].pdf" },
        { title: "Therapeutic Guidelines – Antibiotic (bites, water-related wounds)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "early-pregnancy",
      title: "Bleeding or pain in early pregnancy",
      category: "Women's health",
      tags: ["ectopic", "miscarriage", "beta-hCG", "PUL", "Rh"],
      overview: "About one in four women bleed or have pain in the first trimester. The priority is excluding ectopic pregnancy, especially without local ultrasound.",
      patho: "Most miscarriages are due to chromosomal abnormality. Ectopic pregnancy implants outside the uterus (about 95% tubal); the tube can't expand, so it ruptures, typically at 6–10 weeks, with intraperitoneal bleeding.",
      keyFacts: [
        "Ectopic risk factors: previous ectopic, tubal surgery or PID, IVF, IUD in situ, smoking; but many have none.",
        "A viable intrauterine pregnancy usually shows a beta-hCG rise of at least about 35–50% over 48 h; a slower rise or plateau suggests ectopic or failing pregnancy.",
        "Transvaginal US usually shows an intrauterine sac once hCG exceeds the discriminatory zone (about 1500–3500 IU/L, depending on the unit).",
        "Check blood group and antibodies; give RhD immunoglobulin per current National Blood Authority guidance."
      ],
      approach: [
        "LMP, gestation, bleeding volume (pads/clots), pain site, shoulder-tip pain, dizziness, syncope, previous ultrasound."
      ],
      exam: [
        "Obs (tachycardia may be the only early sign; bradycardia can occur with haemoperitoneum), abdomen, speculum (open os, products in canal)."
      ],
      investigations: [
        "Quantitative beta-hCG, FBC, group and antibody screen; TVUS through Geraldton/EPAS pathway."
      ],
      management: [
        "Unstable: two large-bore IVs, crossmatch, ETS, urgent surgical retrieval.",
        "Products of conception in the os causing cervical shock (bradycardia, hypotension): remove with sponge forceps.",
        "Stable PUL: serial hCG at 48 h and ultrasound; strict return advice."
      ],
      redFlags: [
        "Haemodynamic instability, peritonism, unilateral pain, shoulder-tip pain, syncope, heavy bleeding with clots."
      ],
      pearls: [
        "Always do a pregnancy test in women of reproductive age with abdominal pain, syncope or abnormal bleeding.",
        "A heterotopic pregnancy (intrauterine plus ectopic) is more common after IVF."
      ],
      kalbarri: [
        "No local ultrasound: plan the scan trip and give clear return instructions, or transfer if pain is significant."
      ],
      procedures: [],
      sources: [
        { title: "KEMH – Early Pregnancy Assessment Service (WA)", url: "https://kemh.health.wa.gov.au/For-Health-Professionals/Gynaecology/Early-pregnancy" },
        { title: "WNHS – Bleeding and/or pain in early pregnancy (patient information)", url: "https://www.wnhs.health.wa.gov.au/~/media/HSPs/NMHS/Hospitals/WNHS/Documents/Patients-resources/Bleeding-and-or-pain-in-early-pregnancy.pdf" }
      ]
    },

    {
      id: "mh-crisis",
      title: "Mental health crisis, suicidal thoughts and overdose",
      category: "Mental health",
      tags: ["suicide", "self-harm", "paracetamol", "Rurallink", "Mental Health Act"],
      overview: "Engage, keep the person safe, assess needs (not just 'risk level'), and use the supports available: Rurallink after hours, WACHS Mental Health ETS and the local mental health team.",
      patho: "Suicidal crises usually involve acute distress, hopelessness and perceived burden on a background of mental illness, substance use or adversity. Crises are often short-lived, which is why means restriction and staying connected save lives.",
      keyFacts: [
        "Asking directly about suicidal thoughts doesn't increase risk.",
        "Risk prediction scales can't reliably predict suicide and shouldn't decide care; use a needs-based assessment and collaborative safety plan.",
        "Paracetamol: risk assessment if ≥200 mg/kg or ≥10 g (whichever is less) in 24 h. Single acute ingestion: 4-hour level against the nomogram (treatment line 150 mg/L at 4 h). Start acetylcysteine if >8 h since ingestion or level unavailable in time.",
        "Contact WA Poisons (13 11 26) for any overdose; consider co-ingestants and do an ECG.",
        "Involuntary assessment follows the Mental Health Act 2014 (WA) with mental health service advice."
      ],
      approach: [
        "Thoughts, intent, plans, preparations, access to means (firearms, medicines), previous attempts, current stressors, substance use, psychosis, supports, reasons for living."
      ],
      exam: [
        "Mental state exam; physical injuries; signs of intoxication, toxidrome or medical cause."
      ],
      investigations: [
        "Overdose: paracetamol and salicylate levels, ECG, glucose, UEC, LFT, VBG as indicated."
      ],
      management: [
        "Safe environment, don't leave high-risk patients alone, remove means, involve supports with consent, written safety plan, follow-up within 24–72 h.",
        "Non-crisis: GP mental health treatment plan and psychological therapy (including telehealth)."
      ],
      redFlags: [
        "Clear plan or intent, recent attempt, access to lethal means, psychosis, severe agitation, intoxication, hopelessness, social isolation."
      ],
      pearls: [
        "The period after discharge from care is a time of high risk: follow up early.",
        "Men in rural areas often present with physical complaints, anger or alcohol, not low mood."
      ],
      kalbarri: [
        "Small towns mean little anonymity; offer telehealth options. Rurallink 1800 552 002 (after hours); 13YARN 13 92 76; emergency 000."
      ],
      procedures: [],
      sources: [
        { title: "Mental Health Commission WA – Rurallink", url: "https://www.mhc.wa.gov.au/getting-help/helplines/rurallink/" },
        { title: "WACHS – Mental Health Emergency Telehealth Service", url: "https://www.wacountry.health.wa.gov.au/News/2021/07/20/Mental-Health-Emergency-Telehealth-Service-celebrates-two-years-of-successful-operation" },
        { title: "Chiew et al. Updated guidelines for paracetamol poisoning in Australia and NZ (MJA 2020)", url: "https://www.mja.com.au/journal/2020/212/4/updated-guidelines-management-paracetamol-poisoning-australia-and-new-zealand" }
      ]
    },

    {
      id: "sore-throat",
      title: "Sore throat and ARF prevention",
      category: "Infection",
      tags: ["tonsillitis", "Strep A", "ARF", "RHD", "benzathine"],
      overview: "Most sore throats are viral and need no antibiotics, except in people at high risk of acute rheumatic fever (ARF), who should get antibiotics for sore throat and skin sores.",
      patho: "Group A Streptococcus infection can trigger an autoimmune cross-reaction (molecular mimicry) against cardiac, joint, skin and brain tissue, causing ARF 2–3 weeks later. Recurrent ARF damages heart valves (RHD), mostly the mitral valve.",
      keyFacts: [
        "High ARF risk: Aboriginal and/or Torres Strait Islander people living in rural or remote settings, people living in ARF-endemic settings, and others with personal risk factors (e.g. prior ARF, age 5–20, household crowding).",
        "Benzathine benzylpenicillin G IM single dose: <10 kg 450 000 units; 10 to <20 kg 600 000 units; ≥20 kg 1 200 000 units. Or oral phenoxymethylpenicillin for 10 days.",
        "Quinsy: unilateral swelling, uvular deviation, trismus, 'hot potato' voice: needs drainage.",
        "Avoid amoxicillin when EBV is possible (rash)."
      ],
      approach: [
        "ARF risk, duration, fever, cough (suggests viral), drooling, trismus, rash, skin sores, previous ARF/RHD."
      ],
      exam: [
        "Tonsils, uvula, nodes, hydration, airway, skin sores, heart murmur in high-risk patients."
      ],
      investigations: [
        "Throat swab when it changes management or for surveillance in high-risk groups."
      ],
      management: [
        "Low risk: analgesia, fluids, no antibiotics.",
        "High risk (treat for Strep A): benzathine benzylpenicillin G IM single dose (≥20 kg/adult 1 200 000 units; 10–<20 kg 600 000 units; <10 kg 450 000 units) is first line. Oral alternative: phenoxymethylpenicillin 500 mg (child 15 mg/kg up to 500 mg) PO 12-hourly for 10 days. Penicillin hypersensitivity (rash): cefalexin 1 g (child 25 mg/kg up to 1 g) PO 12-hourly for 10 days. Anaphylaxis to penicillin: azithromycin 500 mg (child 12 mg/kg up to 500 mg) PO daily for 5 days.",
        "Treat coexisting skin sores, and review for ARF features (migratory arthritis, carditis, chorea) at follow-up."
      ],
      redFlags: [
        "Stridor, drooling, trismus, unilateral bulge, inability to swallow fluids, toxic appearance."
      ],
      pearls: [
        "A new murmur, migratory arthritis or chorea after a sore throat or skin sores in a high-risk child is ARF until proven otherwise.",
        "Benzathine injections hurt less with lidocaine diluent and room-temperature syringes."
      ],
      kalbarri: [
        "Know your local Aboriginal community context: children with sore throats or skin sores may meet high-risk criteria even if well."
      ],
      procedures: ["abscess"],
      sources: [
        { title: "RHDAustralia – Australian ARF/RHD guideline (edition 3.3, 2025)", url: "https://rhdaustralia.org.au/arf-rhd-guidelines/" },
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "uti",
      title: "Urinary tract infection",
      category: "Infection",
      tags: ["cystitis", "pyelonephritis", "trimethoprim", "nitrofurantoin"],
      overview: "Uncomplicated cystitis in non-pregnant women can be treated empirically. Men, pregnancy, children, catheters and systemic features need a different approach.",
      patho: "Usually ascending infection by gut flora (E. coli in about 80%) via the urethra; female anatomy, sexual activity, obstruction, catheters and incomplete emptying increase risk. Pyelonephritis is upper tract infection with fever and loin pain.",
      keyFacts: [
        "Uncomplicated cystitis in women (per eTG): trimethoprim 300 mg nightly for 3 days, or cefalexin 500 mg 12-hourly for 5 days, or nitrofurantoin 100 mg 6-hourly for 5 days (avoid if eGFR low), or amoxicillin+clavulanate 500/125 mg 12-hourly for 5 days.",
        "Men: culture first; treat for 7 days; consider prostatitis.",
        "Pregnancy: always culture and treat, including asymptomatic bacteriuria; cefalexin is a common choice per eTG.",
        "Don't treat asymptomatic bacteriuria in older adults or catheterised patients."
      ],
      approach: [
        "Dysuria, frequency, urgency, haematuria, fever, rigors, loin pain, discharge (consider STI), pregnancy, recent antibiotics, recurrence."
      ],
      exam: [
        "Obs, renal angle tenderness, abdomen, palpable bladder."
      ],
      investigations: [
        "Dipstick (nitrites more specific than leucocytes), MSU culture for men, pregnancy, children, pyelonephritis, recurrence or failure."
      ],
      management: [
        "Cystitis: use a keyFacts regimen and adjust to culture. Acute pyelonephritis (per eTG) — oral if well enough to stay: trimethoprim 300 mg daily, cefalexin 500 mg 6-hourly, amoxicillin+clavulanate 875/125 mg 12-hourly, or ciprofloxacin 500 mg 12-hourly, for 7–10 days (not nitrofurantoin — it doesn't reach the kidney). Systemically unwell, vomiting or pregnant: gentamicin 4–7 mg/kg IV single dose (ideal body weight) OR ceftriaxone 1 g IV daily, give fluids, step down to oral on sensitivities, and transfer.",
        "Recurrent UTI: behavioural measures, consider vaginal oestrogen post-menopause, prophylaxis per eTG."
      ],
      redFlags: [
        "Sepsis, pregnancy with pyelonephritis, obstruction (stones), anuria, child <3 months."
      ],
      pearls: [
        "Cloudy or smelly urine alone isn't a UTI.",
        "Pyelonephritis with an obstructing stone is a urological emergency."
      ],
      kalbarri: [
        "Collect cultures early in the day so they catch the courier."
      ],
      procedures: [],
      sources: [
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" },
        { title: "RCH Clinical Practice Guidelines – UTI (children)", url: "https://www.rch.org.au/clinicalguide/" }
      ]
    },

    {
      id: "cellulitis",
      title: "Cellulitis, abscess and skin infection",
      category: "Infection",
      tags: ["cellulitis", "abscess", "necrotising fasciitis", "Vibrio", "I&D"],
      overview: "Distinguish cellulitis, abscess, necrotising infection and mimics (venous stasis dermatitis, gout, DVT, contact dermatitis).",
      patho: "Cellulitis is infection of dermis and subcutaneous fat, usually streptococcal (non-purulent) or staphylococcal (purulent), entering through a skin break. Abscess is a walled-off pus collection, mostly S. aureus. Necrotising fasciitis spreads along fascial planes with thrombosis of perforating vessels, so skin signs lag behind deep destruction.",
      keyFacts: [
        "Mild cellulitis (per eTG): cefalexin 500 mg 6-hourly or flucloxacillin 500 mg 6-hourly, usually 5 days; extend if not improving.",
        "Abscess: incision and drainage is the main treatment; add antibiotics if surrounding cellulitis, systemic features, immunocompromise, face/hand or very young/old.",
        "Water-associated wounds need extra cover for water organisms — see Marine stings and wounds (add doxycycline for saltwater Vibrio; ciprofloxacin for freshwater Aeromonas).",
        "Necrotising infection: pain out of proportion, rapid spread, bullae, crepitus, skin anaesthesia, systemic toxicity: urgent surgical debridement."
      ],
      approach: [
        "Portal of entry, water exposure, diabetes, PVD, lymphoedema, previous MRSA, recurrent episodes."
      ],
      exam: [
        "Mark the border with time and date, fluctuance, lymphangitis, systemic features, pain, crepitus, skin necrosis."
      ],
      investigations: [
        "Usually clinical; swab pus; bloods and cultures if unwell; bedside US to find hidden abscess if trained."
      ],
      management: [
        "Elevate and give analgesia. Mild/non-purulent: cefalexin 500 mg (child 12.5 mg/kg) PO 6-hourly, or flucloxacillin 500 mg PO 6-hourly, for 5 days (extend if slow). Moderate–severe or failing oral: flucloxacillin 2 g (child 50 mg/kg up to 2 g) IV 6-hourly, or cefazolin 2 g IV 8-hourly; use vancomycin instead if MRSA risk or severe penicillin allergy. Review in 24–48 h.",
        "Bilateral 'cellulitis' is rarely cellulitis: think stasis dermatitis."
      ],
      redFlags: [
        "Rapid spread, severe pain, systemic toxicity, crepitus, necrosis, periorbital/orbital cellulitis (pain on eye movement, proptosis), hand infections."
      ],
      pearls: [
        "Redness spreading slightly in the first 24 h of treatment is common and doesn't mean failure.",
        "Treat tinea between the toes to prevent recurrent leg cellulitis."
      ],
      kalbarri: [
        "Ask about the Murchison River mouth, estuary and reef-walking exposures."
      ],
      procedures: ["abscess"],
      sources: [
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "skin-check",
      title: "Skin lesion / skin cancer assessment",
      category: "Skin",
      tags: ["melanoma", "BCC", "SCC", "dermoscopy", "margins"],
      overview: "Australia has the world's highest melanoma incidence and keratinocyte cancers are its commonest cancers. Expect plenty of skin work on the WA coast.",
      patho: "UV radiation causes DNA damage (e.g. TP53 mutations in keratinocytes). BCC arises from basal cells and grows locally; SCC arises from keratinocytes (often via actinic keratosis) and can metastasise; melanoma arises from melanocytes and spreads early when invasive (prognosis tracks Breslow thickness).",
      keyFacts: [
        "Suspected melanoma: complete excisional biopsy with a 2 mm margin, oriented along lymphatic drainage. Avoid shave or partial biopsy of suspicious pigmented lesions.",
        "Definitive melanoma margins by Breslow (Cancer Council): in situ 5–10 mm; ≤1 mm 1 cm; 1–2 mm 1–2 cm; >2 mm 2 cm.",
        "Dermoscopy improves diagnostic accuracy; use a structured method (e.g. chaos and clues, 3-point checklist).",
        "Nodular melanomas often break the ABCD rules: use EFG (elevated, firm, growing over >1 month).",
        "Punch or shave biopsy is appropriate to confirm many suspected BCCs and SCCs before definitive treatment.",
        "Choosing a biopsy: a 2–3 mm punch or a shave biopsy for suspected BCC or SCC; a 3–4 mm punch for a rash; a complete 2 mm-margin excision for anything that might be melanoma (MJA 2020).",
        "Keratinocyte cancer margins (commonly used, per Cancer Council guidance): small, well-defined primary BCC 2–3 mm; low-risk SCC about 4 mm; high-risk SCC (large, poorly differentiated, perineural, high-risk site, immunosuppressed) 6 mm or more, or refer. Ill-defined, morphoeic or recurrent BCC and central-face lesions are best referred (Mohs or plastics).",
        "Know your lesions: nodular BCC = pearly papule with arborising vessels; superficial BCC = pink scaly patch with a thready edge (eczema mimic); morphoeic BCC = scar-like plaque. AK = rough scale on sun-damaged skin; IEC/Bowen's = well-defined red scaly plaque; SCC = tender, keratotic, growing nodule; keratoacanthoma = rapid crater with a keratin plug (treat as SCC). Benign mimics: seborrhoeic keratosis (stuck-on, milia-like cysts), dermatofibroma (firm, dimples, central white patch), solar lentigo."
      ],
      approach: [
        "New or changing lesion, bleeding, itch, personal/family melanoma history, multiple or atypical naevi, immunosuppression, sun exposure history."
      ],
      exam: [
        "Full skin exam with good light and dermoscopy, 'ugly duckling' sign, regional nodes for melanoma or SCC."
      ],
      investigations: [
        "Histology with clinical details, diagnosis and dermoscopy notes; photograph and measure."
      ],
      management: [
        "Excise, biopsy or field-treat according to diagnosis and site; refer melanoma >in situ, high-risk SCC, facial lesions needing flaps, and lesions you aren't trained for.",
        "Sun protection, surveillance by risk; skin self-examination teaching."
      ],
      redFlags: [
        "Rapidly growing nodule, ulcerated or bleeding lesion, lesion in an immunosuppressed patient, palpable nodes, perineural symptoms (numbness, formication)."
      ],
      pearls: [
        "Amelanotic melanoma looks pink and banal: take changing pink lesions seriously.",
        "Organ transplant recipients develop many aggressive SCCs: keep surveillance tight."
      ],
      kalbarri: [
        "A good procedure setup (nurse assist, dedicated sessions) makes skin work efficient and saves patients the trip to Geraldton."
      ],
      procedures: ["excision", "punch-biopsy", "shave-biopsy", "cryotherapy"],
      sources: [
        { title: "Cancer Council – Melanoma clinical practice guidelines", url: "https://cancer.org.au/clinical-guidelines/skin-cancer/melanoma" },
        { title: "Cancer Council – Keratinocyte cancer guidelines", url: "https://cancer.org.au/clinical-guidelines/skin-cancer/keratinocyte-cancer" },
        { title: "MJA – How to perform a skin biopsy (2020)", url: "https://www.mja.com.au/journal/2020/212/4/how-perform-skin-biopsy" },
        { title: "AJGP – Skin procedures in general practice (Dicker, 2024)", url: "https://www1.racgp.org.au/ajgp/2024/august/skin-procedures-in-general-practice" }
      ]
    },

    {
      id: "eye",
      title: "Red eye and eye injury",
      category: "Eye & ENT",
      tags: ["foreign body", "chemical", "flash burn", "angle closure", "visual acuity"],
      overview: "Visual acuity is the vital sign of the eye. The NSW ACI Eye Emergency Manual (3rd edition, 2023) and app are written for rural doctors and EDs.",
      patho: "Corneal abrasions and foreign bodies expose dense corneal nerve endings (pain, photophobia). Alkali burns saponify tissue and penetrate deeply, so they are worse than acid. Acute angle closure: the iris blocks aqueous outflow, intraocular pressure rises fast and damages the optic nerve within hours.",
      keyFacts: [
        "Chemical injury: irrigate immediately with ≥1–2 L until pH is 7.0–7.5, checking 5 min after stopping; evert the lids and sweep the fornices.",
        "High-velocity mechanism (hammering metal, grinding) = penetrating injury until proven otherwise: shield, no pressure, no drops, X-ray/CT orbit.",
        "Seidel test: fluorescein streaming from a wound means a full-thickness corneal laceration.",
        "Pain relieved by a topical anaesthetic drop suggests a surface cause. Never prescribe topical anaesthetic drops to take home.",
        "Contact lens wearer with corneal abrasion or ulcer: cover Pseudomonas and refer for ulcers."
      ],
      approach: [
        "Mechanism, pain vs grittiness, photophobia, discharge, vision change, halos, headache and vomiting, contact lenses, welding or UV exposure (flash burn 6–12 h later)."
      ],
      exam: [
        "Acuity each eye (with pinhole), pupils, fluorescein with blue light, upper lid eversion, anterior chamber (hyphaema, hypopyon), red reflex, fundus."
      ],
      investigations: [
        "Clinical; imaging for suspected intraocular foreign body (transfer)."
      ],
      management: [
        "Corneal foreign body: remove if superficial and trained; rust ring removal at 24–48 h or by referral; chloramphenicol; review in 24 h.",
        "Acute angle closure: urgent ophthalmology via ETS; acetazolamide and topical agents per Eye Emergency Manual."
      ],
      redFlags: [
        "Reduced acuity, severe pain, chemical injury, penetrating injury, irregular or peaked pupil, hyphaema, corneal ulcer, painful red eye with vomiting."
      ],
      pearls: [
        "Multiple vertical linear abrasions mean a foreign body under the upper lid: evert it.",
        "Shingles on the tip of the nose (Hutchinson's sign) predicts eye involvement."
      ],
      kalbarri: [
        "No local ophthalmology: phone photos through a slit lamp or phone adaptor help telehealth review."
      ],
      procedures: ["corneal-fb"],
      sources: [
        { title: "NSW ACI – Eye Emergency Manual (3rd edition, 2023)", url: "https://aci.health.nsw.gov.au/__data/assets/pdf_file/0013/155011/eye_manual.pdf" },
        { title: "NSW ACI – Eye emergency app", url: "https://aci.health.nsw.gov.au/networks/ophthalmology/eye-emergency-app" }
      ]
    },

    {
      id: "ear",
      title: "Ear pain (otitis externa and otitis media)",
      category: "Eye & ENT",
      tags: ["swimmer's ear", "otitis media", "mastoiditis", "CSOM"],
      overview: "Swimmer's ear is common in a beach town; otitis media is common in young children. Aboriginal children have higher rates of chronic suppurative disease.",
      patho: "Otitis externa: water and trauma remove protective cerumen and macerate canal skin, allowing Pseudomonas and S. aureus infection. Acute otitis media: a viral URTI causes Eustachian tube dysfunction and middle ear effusion that becomes infected (pneumococcus, H. influenzae, Moraxella).",
      keyFacts: [
        "OE: tragal tenderness and canal oedema; treat with aural toilet plus topical antibiotic-steroid drops for about 7 days; use a wick if the canal is swollen shut.",
        "If the drum is perforated or can't be seen, use non-ototoxic drops (e.g. ciprofloxacin-based).",
        "AOM: analgesia for all. Antibiotics for <6 months, <2 years with bilateral AOM, perforation/otorrhoea, systemic illness, or high-risk (Aboriginal and Torres Strait Islander) children. Amoxicillin 15 mg/kg (max 500 mg; up to 30 mg/kg, max 1 g, in high-risk children or recent amoxicillin) PO 8-hourly; usual duration 5 days (7 days if <2 years, perforation or high-risk). Fails at 48–72 h or recent amoxicillin: amoxicillin+clavulanate. Penicillin allergy: cefuroxime, or azithromycin if anaphylaxis.",
        "Malignant (necrotising) otitis externa: older diabetic, severe pain, granulation tissue at bony-cartilaginous junction, cranial nerve palsies."
      ],
      approach: [
        "Swimming, cotton buds, discharge, hearing loss, fever, diabetes, previous ear disease."
      ],
      exam: [
        "Canal, drum (bulging, perforation), tragal and mastoid tenderness, facial nerve, hearing."
      ],
      investigations: [
        "Swab for chronic discharge, treatment failure or immunosuppression."
      ],
      management: [
        "OE: keep dry, drops, review if not settling in 1 week; antifungal drops for otomycosis (fluffy debris).",
        "CSOM: dry mopping and topical ciprofloxacin per guidelines; ENT and audiology referral.",
        "AOM needing antibiotics: amoxicillin 15 mg/kg (max 500 mg) PO 8-hourly for 5 days (7 days if <2 years, perforation or high-risk); switch to amoxicillin+clavulanate if no better at 48–72 h."
      ],
      redFlags: [
        "Mastoid swelling or protruding ear, facial palsy, severe pain in an older diabetic, headache or neck stiffness."
      ],
      pearls: [
        "Vesicles in the canal with facial palsy is Ramsay Hunt syndrome.",
        "Otalgia with a normal ear: look for referred pain (dental, TMJ, pharyngeal or laryngeal cancer in smokers)."
      ],
      kalbarri: [
        "Teach ear-drying after swimming and to avoid cotton buds."
      ],
      procedures: [],
      sources: [
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" },
        { title: "RCH Melbourne – Acute otitis media CPG", url: "https://www.rch.org.au/clinicalguide/guideline_index/Acute_otitis_media/" }
      ]
    },

    {
      id: "epistaxis",
      title: "Epistaxis",
      category: "Eye & ENT",
      tags: ["nosebleed", "Little's area", "cautery", "nasal packing", "anticoagulants"],
      overview: "Most nosebleeds are anterior and stop with correct first aid. Posterior bleeds in older, hypertensive or anticoagulated patients can be life-threatening.",
      patho: "About 90% arise from Kiesselbach's plexus (Little's area) on the anterior septum, where several arterial supplies meet under thin mucosa. Dry air, nose-picking, URTIs and anticoagulants are common causes. Posterior bleeds come from sphenopalatine artery branches.",
      keyFacts: [
        "First aid: sit up, lean forward, pinch the soft part of the nose firmly for 10–15 min without releasing; ice to the neck or mouth.",
        "Then: vasoconstrictor/anaesthetic spray (e.g. co-phenylcaine) on cotton pledgets for 10 min, look with a headlight and speculum.",
        "Visible anterior bleeding point: silver nitrate cautery, one side of the septum only (bilateral cautery risks septal perforation).",
        "Persistent bleeding: anterior pack (e.g. expanding sponge or balloon); bleeding from both nostrils or down the throat despite anterior pack suggests posterior bleed: ETS and transfer.",
        "Topical tranexamic acid is an option on pledgets."
      ],
      approach: [
        "Side, duration, volume, previous episodes, anticoagulants/antiplatelets, bleeding disorders, hypertension, trauma, nasal spray use."
      ],
      exam: [
        "Obs (tachycardia, hypotension), anterior rhinoscopy after clearing clots, oropharynx for posterior bleeding."
      ],
      investigations: [
        "FBC and coags/INR if heavy, recurrent or anticoagulated; group and hold if significant."
      ],
      management: [
        "First aid, topical vasoconstrictor, cautery or packing; packs stay 24–48 h with ENT review; treat significant hypertension once bleeding controlled.",
        "Prevention: nasal moisturiser (e.g. petroleum jelly or saline gel) twice daily for 1–2 weeks."
      ],
      redFlags: [
        "Haemodynamic instability, posterior bleed, bleeding on anticoagulants not controlled, recurrent unilateral bleeding with obstruction in adolescent males (angiofibroma)."
      ],
      pearls: [
        "Most patients release pressure too early or pinch the bony bridge: show them where to press.",
        "Don't cauterise both sides of the septum at the same visit."
      ],
      kalbarri: [
        "A posterior bleed needs transfer: keep the patient upright, packed, and with IV access during the trip."
      ],
      procedures: ["nasal-packing"],
      sources: [
        { title: "NSW ACI Emergency Care Institute – clinical tools (epistaxis)", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" },
        { title: "Therapeutic Guidelines (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "back-pain",
      title: "Acute low back pain",
      category: "Musculoskeletal",
      tags: ["red flags", "cauda equina", "imaging", "opioids"],
      overview: "Screen for serious pathology, avoid routine imaging, and promote activity. The ACSQHC Low Back Pain Clinical Care Standard sets national expectations.",
      patho: "Most acute low back pain is non-specific (soft tissue, facet or disc-related) and improves within weeks. Radicular pain comes from nerve-root irritation by a disc herniation. Cauda equina syndrome is compression of the lumbosacral roots below the conus.",
      keyFacts: [
        "Cauda equina: saddle anaesthesia, urinary retention (post-void residual >200 mL is suggestive) or incontinence, faecal incontinence, bilateral or progressive leg weakness: same-day MRI.",
        "No imaging for non-specific low back pain without red flags in the first 6 weeks.",
        "Most improve substantially within 6 weeks.",
        "Opioids give little benefit for acute low back pain; if used, short course and review."
      ],
      approach: [
        "Red flags: cancer history, weight loss, fever, IV drug use, immunosuppression, trauma, osteoporosis/steroids, age >50 with new pain, night pain, AAA risk."
      ],
      exam: [
        "Lower limb neuro (power, reflexes, sensation), straight leg raise, saddle sensation, bladder scan if retention suspected, abdomen (AAA), spine tenderness."
      ],
      investigations: [
        "None for non-specific pain. Red flags: bloods (FBC, CRP/ESR), imaging per suspicion; urgent MRI (transfer) for cauda equina."
      ],
      management: [
        "Reassurance, stay active, heat, simple analgesia/NSAID if suitable, physiotherapy-guided exercise, safety-net advice."
      ],
      redFlags: [
        "Saddle anaesthesia, retention or incontinence, progressive weakness, fever, cancer history, significant trauma, new severe pain over 50, pulsatile abdominal mass."
      ],
      pearls: [
        "Back pain in a 60-year-old smoker with hypotension is a ruptured AAA until proven otherwise.",
        "Ask about sexual dysfunction and bladder sensation: early cauda equina is subtle."
      ],
      kalbarri: [
        "Suspected cauda equina needs same-day MRI: urgent transfer, don't wait and see."
      ],
      procedures: [],
      sources: [
        { title: "ACSQHC – Clinical care standards (Low Back Pain)", url: "https://www.safetyandquality.gov.au/standards/clinical-care-standards" }
      ]
    },

    {
      id: "hot-joint",
      title: "Acute hot swollen joint",
      category: "Musculoskeletal",
      tags: ["septic arthritis", "gout", "CPPD", "aspiration", "colchicine"],
      overview: "Septic arthritis until proven otherwise: it can destroy cartilage within days. Aspirate before antibiotics where possible.",
      patho: "Septic arthritis: haematogenous or direct inoculation (S. aureus commonest; gonococcus in young sexually active adults); bacterial enzymes and inflammation destroy cartilage. Gout: monosodium urate crystals trigger the NLRP3 inflammasome and IL-1 release. CPPD: calcium pyrophosphate crystals, often knee or wrist in older adults.",
      keyFacts: [
        "Synovial WCC >50 × 10⁹/L strongly suggests septic arthritis, but lower counts don't exclude it; crystals can coexist with infection.",
        "Gout crystals are needle-shaped and negatively birefringent; CPPD crystals are rhomboid and positively birefringent.",
        "Serum urate can be normal during an acute gout flare.",
        "Gout flare: colchicine 1 mg then 0.5 mg 1 h later (max 1.5 mg on day 1), or NSAID, or prednisolone (e.g. 30–35 mg daily for 5 days) per eTG.",
        "Children: Kocher criteria (non-weight-bearing, fever >38.5, ESR >40, WCC >12) help predict septic hip."
      ],
      approach: [
        "Onset, trauma, previous gout, fever, skin breaks, prosthetic joint, immunosuppression, IV drug use, sexual history, diuretics."
      ],
      exam: [
        "Effusion, warmth, range of movement (pain on small passive movement suggests septic), other joints, tophi, skin, temperature."
      ],
      investigations: [
        "Joint aspirate: Gram stain, culture, cell count, crystals; FBC, CRP, urate, blood cultures; X-ray if available."
      ],
      management: [
        "Suspected septic arthritis: aspirate the joint first (Gram stain, culture, cell count, crystals), then start empirical antibiotics and arrange urgent orthopaedic referral for washout. Adult: flucloxacillin 2 g (child 50 mg/kg up to 2 g) IV 6-hourly; add vancomycin 25–30 mg/kg IV if MRSA risk, severe penicillin allergy or a prosthetic joint; add ceftriaxone 2 g IV daily if gonococcal or Gram-negative cover is needed (young sexually active, elderly, immunocompromised).",
        "Gout: treat the flare; start or adjust urate-lowering therapy with flare prophylaxis once settled (allopurinol is no longer routinely delayed)."
      ],
      redFlags: [
        "Fever, systemically unwell, prosthetic joint, child refusing to bear weight, immunosuppression."
      ],
      pearls: [
        "Never inject steroid into a joint you haven't excluded infection in.",
        "Gout is very rare in premenopausal women: reconsider the diagnosis."
      ],
      kalbarri: [
        "If you can't aspirate and get timely microscopy, transfer rather than treat blindly."
      ],
      procedures: ["knee-injection"],
      sources: [
        { title: "Therapeutic Guidelines – Rheumatology / Antibiotic (eTG complete)", url: "https://www.tg.org.au" },
        { title: "RCH Clinical Practice Guidelines – bone and joint infection (children)", url: "https://www.rch.org.au/clinicalguide/" }
      ]
    },

    {
      id: "shoulder",
      title: "Shoulder pain and dislocation",
      category: "Musculoskeletal",
      tags: ["subacromial", "rotator cuff", "frozen shoulder", "dislocation", "reduction"],
      overview: "Separate traumatic presentations (dislocation, fracture, acute cuff tear) from atraumatic pain (subacromial pain, adhesive capsulitis, OA, referred pain).",
      patho: "Subacromial pain syndrome: rotator cuff tendinopathy or bursitis under the coracoacromial arch. Adhesive capsulitis: capsular inflammation then fibrosis (freezing, frozen, thawing), commoner in diabetes. Anterior dislocation (about 95%): fall on an abducted, externally rotated arm; risk of axillary nerve injury and Bankart lesion.",
      keyFacts: [
        "Painful arc (60–120° abduction) and pain on resisted abduction/external rotation suggest subacromial pain; global loss of passive external rotation suggests frozen shoulder or OA.",
        "Subacromial corticosteroid injection gives short-term relief; combine with exercise-based physiotherapy.",
        "Anterior dislocation: check axillary nerve (regimental badge area sensation) and radial pulse before and after reduction.",
        "Reduction techniques without heavy sedation: Cunningham, external rotation, FARES, scapular manipulation; intra-articular lidocaine helps.",
        "Older patients after dislocation: test for rotator cuff tear at follow-up."
      ],
      approach: [
        "Mechanism, night pain, stiffness vs weakness, previous dislocations, neck symptoms, diabetes, chest/abdominal symptoms (referred)."
      ],
      exam: [
        "Inspection (loss of deltoid contour), active and passive range, cuff strength tests, impingement signs, neurovascular exam, cervical spine."
      ],
      investigations: [
        "X-ray for trauma (AP and lateral/Y view) where available; ultrasound for suspected full-thickness cuff tear."
      ],
      management: [
        "Dislocation: analgesia, gentle reduction, post-reduction neurovascular check, X-ray, sling briefly, physiotherapy.",
        "Subacromial pain: activity modification, exercise programme, injection for persistent pain."
      ],
      redFlags: [
        "Neurovascular deficit, fracture-dislocation, posterior dislocation (seizure, electrocution), left shoulder pain with exertion (cardiac), fever (septic joint)."
      ],
      pearls: [
        "Posterior dislocations are easily missed: the arm is held internally rotated and can't externally rotate.",
        "Diaphragmatic irritation (splenic or hepatic injury, subphrenic abscess) refers to the shoulder tip."
      ],
      kalbarri: [
        "Without local X-ray, discuss with ETS whether a clinically obvious recurrent dislocation can be reduced before transfer."
      ],
      procedures: ["subacromial-injection", "shoulder-reduction"],
      sources: [
        { title: "Therapeutic Guidelines – Rheumatology/Musculoskeletal (eTG complete)", url: "https://www.tg.org.au" },
        { title: "NSW ACI Emergency Care Institute – clinical tools (shoulder dislocation)", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    },

    {
      id: "knee-oa",
      title: "Knee pain and osteoarthritis",
      category: "Musculoskeletal",
      tags: ["osteoarthritis", "intra-articular injection", "Ottawa knee rule"],
      overview: "Most chronic knee pain in older adults is OA. Core treatment is education, exercise and weight management; injections are a short-term adjunct.",
      patho: "OA is whole-joint failure: cartilage loss, subchondral bone remodelling, osteophytes and low-grade synovitis. Pain correlates poorly with X-ray severity.",
      keyFacts: [
        "Clinical diagnosis: age ≥45, activity-related pain, morning stiffness ≤30 min. X-ray isn't needed to diagnose.",
        "Intra-articular corticosteroid: short-term relief (peak 1–2 weeks, lasting about 2–6 weeks), e.g. triamcinolone 20–40 mg or methylprednisolone 40–80 mg.",
        "Post-injection flare occurs in 2–25% and settles in 1–2 days.",
        "Avoid injection within 3 months before joint replacement (periprosthetic infection risk). Repeated injections may accelerate cartilage loss.",
        "Ottawa knee rule (trauma): X-ray if age ≥55, isolated patellar tenderness, fibular head tenderness, can't flex to 90°, or can't bear weight 4 steps."
      ],
      approach: [
        "Pain pattern, stiffness, locking/giving way (mechanical), swelling, function, weight, previous injury, hip or back source."
      ],
      exam: [
        "Effusion, crepitus, range, joint line tenderness, ligament stability, hip exam (referred pain)."
      ],
      investigations: [
        "Weight-bearing X-ray only if diagnosis unclear or considering surgery; aspirate any hot effusion."
      ],
      management: [
        "Education, strengthening and aerobic exercise, weight loss, topical NSAID; oral NSAID short-term if safe; injection for flares; orthopaedic referral for severe disease."
      ],
      redFlags: [
        "Hot swollen joint with fever, inability to bear weight after trauma, locked knee, night pain with weight loss."
      ],
      pearls: [
        "Hip OA often presents as knee pain: always examine the hip.",
        "Arthroscopy doesn't help degenerative knee OA."
      ],
      kalbarri: [
        "GLA:D-style group exercise or telehealth physio suits small communities."
      ],
      procedures: ["knee-injection"],
      sources: [
        { title: "CMAJ – Intra-articular glucocorticoid injections for knee OA (2026)", url: "https://www.cmaj.ca/content/198/3/E88" },
        { title: "NPS MedicineWise – Triamcinolone, cartilage loss and knee pain", url: "https://www.nps.org.au/news/triamcinolone-cartilage-loss-and-knee-pain-in-osteoarthritis" }
      ]
    },

    {
      id: "hypertension",
      title: "Hypertension",
      category: "Chronic disease",
      tags: ["ABPM", "home BP", "CVD risk", "primary aldosteronism"],
      overview: "Confirm with out-of-clinic readings, treat by absolute cardiovascular risk, and look for secondary causes. The national guideline (2016) is due for a 2026 update.",
      patho: "Essential hypertension involves increased vascular resistance, sodium retention and sympathetic and RAAS activity. Primary aldosteronism is commoner than once thought (about 5–10% of hypertension) and causes more cardiovascular damage for the same BP.",
      keyFacts: [
        "Hypertension thresholds: clinic ≥140/90; home ≥135/85; ABPM daytime ≥135/85 or 24 h ≥130/80.",
        "Use the Australian CVD risk calculator (2023 guideline) for absolute risk.",
        "Screen for primary aldosteronism (aldosterone/renin ratio) in early-onset, resistant or hypokalaemic hypertension.",
        "First-line drugs: ACEi/ARB, dihydropyridine CCB, thiazide-like diuretic; combinations at low dose beat monotherapy at high dose.",
        "Hypertensive emergency (with acute end-organ injury) needs controlled reduction in hospital; asymptomatic high readings don't need rapid lowering."
      ],
      approach: [
        "Measurement technique, home readings, lifestyle (salt, alcohol), NSAIDs/decongestants/OCP/liquorice, OSA symptoms, family history."
      ],
      exam: [
        "Correct cuff size, both arms, BMI/waist, heart, pulses (radiofemoral delay in young), fundi for severe cases."
      ],
      investigations: [
        "UEC/eGFR, urine ACR, lipids, HbA1c, ECG; aldosterone/renin ratio when indicated."
      ],
      management: [
        "Lifestyle for all; medication based on absolute risk and BP level; titrate every 4–6 weeks to target; check adherence before adding drugs."
      ],
      redFlags: [
        "BP ≥180/110 with headache, chest pain, neuro signs, AKI, papilloedema or pregnancy (pre-eclampsia)."
      ],
      pearls: [
        "Up to a third of 'resistant hypertension' is white-coat effect or non-adherence.",
        "ACEi/ARB raise creatinine up to 30% acceptably; more needs review."
      ],
      kalbarri: [
        "Home BP monitoring suits patients living out of town and reduces visits."
      ],
      procedures: [],
      sources: [
        { title: "Heart Foundation – Hypertension", url: "https://www.heartfoundation.org.au/for-professionals/hypertension" },
        { title: "Australian Prescriber – Hypertension: a major modifiable and undertreated risk factor", url: "https://australianprescriber.tg.org.au/articles/hypertension-a-major-modifiable-and-undertreated-risk-factor.html" }
      ]
    },

    {
      id: "t2dm",
      title: "Type 2 diabetes review",
      category: "Chronic disease",
      tags: ["HbA1c", "cycle of care", "SGLT2", "GLP-1", "CKD"],
      overview: "Individualise glycaemic targets and prioritise agents with cardiorenal benefit. The RACGP/Diabetes Australia handbook (2024, updated 2025) is the GP reference.",
      patho: "Insulin resistance (liver, muscle, fat) plus progressive beta-cell failure. Hyperglycaemia damages small vessels (retina, kidney, nerves) and accelerates atherosclerosis.",
      keyFacts: [
        "General HbA1c target ≤53 mmol/mol (7%); individualise (tighter if young and safe, looser if frail or hypo-prone).",
        "SGLT2 inhibitor for CKD or heart failure; SGLT2i or GLP-1 RA with proven benefit for established cardiovascular disease, independent of HbA1c.",
        "Metformin: reduce dose when eGFR <45; stop when eGFR <30.",
        "Annual: HbA1c (3–6-monthly), urine ACR, eGFR, lipids, BP, foot check; retinal screening every 1–2 years.",
        "GP management plan and team care arrangements fund allied health (dietitian, podiatry, diabetes educator)."
      ],
      approach: [
        "Glycaemia and hypos, weight, CVD/CKD/HF status, feet, eyes, mood, sleep, medicine adherence and cost, driving (hypos)."
      ],
      exam: [
        "BP, weight/waist, feet (monofilament, pulses, skin, deformity), injection sites."
      ],
      investigations: [
        "HbA1c, lipids, UEC/eGFR, urine ACR, LFT; retinal photos."
      ],
      management: [
        "Lifestyle, metformin plus cardiorenal agents per algorithm; statin and BP control; sick day plan, especially for SGLT2i."
      ],
      redFlags: [
        "Foot ulcer or infection (urgent), rapid eGFR decline, recurrent hypos, ketones with symptoms."
      ],
      pearls: [
        "Remission is possible with significant early weight loss.",
        "SGLT2i cause genital thrush and euglycaemic DKA: warn patients."
      ],
      kalbarri: [
        "Find out visiting diabetes educator, podiatry and retinal screening dates and build recalls around them."
      ],
      procedures: [],
      sources: [
        { title: "RACGP – Management of type 2 diabetes: handbook for general practice", url: "https://www.racgp.org.au/clinical-resources/clinical-guidelines/key-racgp-guidelines/view-all-racgp-guidelines/management-of-type-2-diabetes/introduction" },
        { title: "RACGP – Updates in this edition (Aug 2025)", url: "https://www.racgp.org.au/clinical-resources/clinical-guidelines/key-racgp-guidelines/view-all-racgp-guidelines/management-of-type-2-diabetes/updates-in-this-edition" }
      ]
    },

    {
      id: "ingrown-nail",
      title: "Ingrown toenail",
      category: "Skin",
      tags: ["onychocryptosis", "wedge resection", "phenol"],
      overview: "Common in adolescents and young adults. Conservative care for mild cases; partial nail avulsion with phenol matrixectomy for moderate, severe or recurrent cases.",
      patho: "The lateral nail plate pierces the nail fold (often from cutting nails curved or short, tight shoes, sweating), causing inflammation, granulation tissue and secondary infection.",
      keyFacts: [
        "Stage 1 (redness, swelling): warm soaks, lift the nail edge with cotton or dental floss, cut nails straight across.",
        "Stage 2–3 (infection, granulation) or recurrent: partial nail avulsion plus chemical matrixectomy with phenol (lowest recurrence).",
        "Antibiotics don't improve outcomes after avulsion unless there is spreading cellulitis.",
        "Relative contraindications to phenol: peripheral arterial disease, poorly controlled diabetes with neuropathy/ischaemia."
      ],
      approach: [
        "Duration, previous procedures, footwear, diabetes, PVD, anticoagulants."
      ],
      exam: [
        "Nail fold inflammation, granulation, discharge, perfusion of the toe."
      ],
      investigations: [
        "None usually."
      ],
      management: [
        "Conservative for mild; wedge resection with phenol for moderate/severe; dressing and review."
      ],
      redFlags: [
        "Ischaemic foot, spreading cellulitis, osteomyelitis suspicion (diabetic foot)."
      ],
      pearls: [
        "Remove the full length of the lateral strip including the part under the cuticle, or a spike will regrow."
      ],
      kalbarri: [
        "A common procedure that saves patients a trip; keep phenol stock within date."
      ],
      procedures: ["ingrown-toenail", "digital-block"],
      sources: [
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    }
  ]
};
