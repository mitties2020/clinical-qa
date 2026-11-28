/*
 * Vivid Medi – Procedures library (Education > Resources).
 * Step-by-step teaching guides for common GP / rural generalist procedures.
 * Educational only: learn under supervision, follow your practice and WACHS policies,
 * and check doses against the current product information or eTG.
 * Fields: indications, contraindications, equipment, steps, aftercare, pitfalls, sources.
 */
window.VIVID_PROCEDURES = {
  reviewed: "2026-11-29",

  general: [
    "Consent: explain the procedure, benefits, risks (pain, bleeding, infection, scarring, nerve injury, failure/recurrence) and alternatives; document it.",
    "Time-out: right patient, site, side and procedure; allergies (local anaesthetic, chlorhexidine, latex, tape); anticoagulants.",
    "Local anaesthetic maximum doses (infiltration): lidocaine 3 mg/kg plain, 7 mg/kg with adrenaline; bupivacaine 2 mg/kg. 1% = 10 mg/mL, so 70 kg × 3 mg/kg = 210 mg = 21 mL of 1% plain lidocaine.",
    "Less painful local: warm it, buffer lidocaine (1 mL 8.4% bicarbonate per 10 mL), use a 27–30G needle, inject slowly, inject through wound edges rather than intact skin.",
    "Know LAST: perioral tingling, tinnitus, confusion, seizures, arrhythmia. Stop injecting, call for help, airway, benzodiazepine for seizures, 20% lipid emulsion for cardiovascular toxicity."
  ],
  generalSources: [
    { title: "Austin Health – Local anaesthetic toxicity (maximum doses, LAST management)", url: "https://austin.org.au/Assets/Files/Local%20Anaesthetics.July%202023[1].pdf" },
    { title: "RCH CPG – Local anaesthetic poisoning", url: "https://rch.org.au/clinicalguide/guideline_index/Local_anaesthetic_poisoning" }
  ],

  categories: ["Joints & soft tissue", "Skin", "Wounds & foreign bodies", "Eye & ENT", "Emergency"],

  items: [
    {
      id: "knee-injection",
      title: "Knee aspiration and corticosteroid injection",
      category: "Joints & soft tissue",
      tags: ["arthrocentesis", "triamcinolone", "effusion", "OA", "gout"],
      summary: "Aspirate a knee effusion for diagnosis (septic arthritis, crystals) or symptom relief, and/or inject corticosteroid for short-term OA pain relief.",
      indications: [
        "Diagnostic: hot swollen knee (septic arthritis, gout, CPPD), unexplained effusion.",
        "Therapeutic: tense effusion; OA flare not settling with core treatment (steroid is a short-term adjunct)."
      ],
      contraindications: [
        "Overlying cellulitis or broken skin; suspected septic joint (aspirate but never inject steroid); prosthetic joint (refer to orthopaedics); acute fracture.",
        "Joint replacement planned within 3 months (no steroid). Anticoagulation is not an absolute contraindication."
      ],
      equipment: [
        "Sterile gloves, chlorhexidine 2% in alcohol, sterile drape, gauze.",
        "Aspiration: 18–21G needle, 20–50 mL syringe, sterile pots (MC&S, crystals, cell count).",
        "Injection: 21–23G needle; triamcinolone 20–40 mg (or methylprednisolone 40–80 mg) ± 2–5 mL 1% lidocaine.",
        "Lidocaine 1% with 25G needle for skin, plaster."
      ],
      steps: [
        "Position supine with the knee extended (or slightly flexed on a towel) and quadriceps relaxed.",
        "Landmark the superolateral approach: 1 cm above and 1 cm lateral to the superolateral corner of the patella. Mark with a pen cap.",
        "Clean widely and let it dry; use a no-touch technique after this point.",
        "Infiltrate skin and track with 1% lidocaine.",
        "Insert the needle aiming under the patella, angled about 45° toward the centre of the joint, aspirating as you advance.",
        "When fluid returns, aspirate fully; milking the suprapatellar pouch toward the needle helps. Change syringes by holding the hub still.",
        "Inspect fluid: clear yellow (non-inflammatory), cloudy (inflammatory/septic), blood (trauma, haemarthrosis, anticoagulation). Send for Gram stain, culture, cell count and crystals.",
        "If injecting (non-infective fluid, no contraindication), attach the steroid syringe to the same needle, confirm free flow without resistance, inject, then withdraw.",
        "Apply pressure and a dressing; flex and extend the knee a few times to spread the injectate."
      ],
      aftercare: [
        "Relative rest for 24–48 h; ice for flare.",
        "Warn about post-injection flare (2–25%, settles within 1–2 days), transient rise in glucose (diabetes) and BP, facial flushing.",
        "Return immediately for fever, increasing pain, redness or swelling after 48 h (infection).",
        "Limit repeat steroid injections (generally no more than 3–4 per joint per year)."
      ],
      pitfalls: [
        "Resistance on injecting means you're not in the joint: reposition.",
        "Dry tap: the needle may be in fat pad or synovium; redirect slightly under the patella.",
        "Never inject steroid into a possibly infected joint: wait for the Gram stain and clinical picture."
      ],
      sources: [
        { title: "CMAJ – Intra-articular glucocorticoid injections for knee OA (2026)", url: "https://www.cmaj.ca/content/198/3/E88" },
        { title: "NPS MedicineWise – Triamcinolone, cartilage loss and knee pain", url: "https://www.nps.org.au/news/triamcinolone-cartilage-loss-and-knee-pain-in-osteoarthritis" },
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    },

    {
      id: "subacromial-injection",
      title: "Subacromial (shoulder) injection",
      category: "Joints & soft tissue",
      tags: ["rotator cuff", "bursitis", "impingement", "corticosteroid"],
      summary: "Corticosteroid and local anaesthetic into the subacromial bursa for subacromial pain syndrome not settling with exercise-based treatment.",
      indications: [
        "Subacromial pain (painful arc, pain on resisted abduction) limiting rehabilitation."
      ],
      contraindications: [
        "Local or systemic infection, suspected full-thickness cuff tear in a young active patient (image first), allergy, uncontrolled diabetes (relative)."
      ],
      equipment: [
        "Chlorhexidine, gloves, 21–23G 38 mm needle (longer in large patients), 5 mL syringe.",
        "Triamcinolone 40 mg or methylprednisolone 40 mg plus 4 mL 1% lidocaine (total about 5 mL)."
      ],
      steps: [
        "Seat the patient with the arm hanging relaxed by the side (traction opens the subacromial space).",
        "Palpate the posterolateral corner of the acromion. Entry point: 2–3 cm below and 1 cm medial to it (the 'soft spot').",
        "Clean and allow to dry.",
        "Aim the needle anteriorly and slightly upward toward the coracoid process, passing under the acromion.",
        "Aspirate to exclude a vessel, then inject: it should flow easily with little resistance. Resistance suggests tendon; withdraw slightly.",
        "Withdraw and apply a dressing.",
        "Re-examine after 5–10 min: improvement in the painful arc supports the diagnosis (an 'impingement test')."
      ],
      aftercare: [
        "Avoid heavy overhead loading for about 1 week, then continue the physiotherapy programme.",
        "Explain the anaesthetic wears off in hours; steroid effect begins in days.",
        "Return for fever, increasing pain or redness."
      ],
      pitfalls: [
        "Injecting into the tendon (high resistance) risks tendon damage.",
        "Repeat injections give diminishing returns: limit and focus on rehabilitation."
      ],
      sources: [
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" },
        { title: "Therapeutic Guidelines – Rheumatology/Musculoskeletal (eTG complete)", url: "https://www.tg.org.au" }
      ]
    },

    {
      id: "shoulder-reduction",
      title: "Anterior shoulder dislocation reduction",
      category: "Joints & soft tissue",
      tags: ["Cunningham", "FARES", "external rotation", "intra-articular lidocaine"],
      summary: "Gentle, low-force techniques often succeed without procedural sedation, especially if started early with a relaxed patient.",
      indications: [
        "Anterior dislocation without fracture (confirmed on X-ray, or clinically clear recurrent dislocation after ETS discussion where X-ray is unavailable)."
      ],
      contraindications: [
        "Fracture-dislocation (especially humeral neck), neurovascular compromise needing urgent specialist care (discuss), posterior dislocation (different technique)."
      ],
      equipment: [
        "Analgesia (methoxyflurane, IV opioid), optional intra-articular lidocaine (e.g. 10–20 mL of 1% via lateral approach under the acromion), sling, monitoring if sedating."
      ],
      steps: [
        "Document distal pulses, hand function and axillary nerve sensation (regimental badge area).",
        "Give analgesia; consider intra-articular lidocaine. Wait for it to work and coach the patient to relax.",
        "External rotation method: patient supine, elbow flexed 90° and adducted to the side; slowly externally rotate the forearm over 5–10 min, pausing with any spasm. Reduction often occurs at 70–110°.",
        "Cunningham method (seated): patient sits upright, shoulders back; doctor kneels beside and rests the patient's forearm on their shoulder; massage trapezius, deltoid and biceps while the patient keeps shoulders back and relaxed.",
        "FARES: supine; hold the wrist with the arm straight in neutral, apply gentle traction and small vertical oscillations (5 cm, 2–3/s) while slowly abducting; externally rotate at about 90° abduction; reduction usually by 120°.",
        "Feel for the 'clunk', restored contour and ability to touch the opposite shoulder.",
        "Re-check neurovascular status and get a post-reduction X-ray."
      ],
      aftercare: [
        "Sling for comfort (short period), early physiotherapy-guided range of motion.",
        "Over 40: assess rotator cuff at 2–3 weeks; young athletes: discuss recurrence risk and orthopaedic referral."
      ],
      pitfalls: [
        "Forcing reduction or using heavy traction risks fracture and nerve injury.",
        "Missed posterior dislocation (arm locked in internal rotation)."
      ],
      sources: [
        { title: "NSW ACI Emergency Care Institute – clinical tools (shoulder dislocation)", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    },

    {
      id: "digital-block",
      title: "Digital nerve block (finger or toe)",
      category: "Joints & soft tissue",
      tags: ["ring block", "local anaesthetic", "nail", "finger"],
      summary: "Anaesthetise a whole digit for nail procedures, laceration repair, fish hooks and paronychia drainage.",
      indications: [
        "Procedures on the finger or toe distal to the web space."
      ],
      contraindications: [
        "Allergy to local anaesthetic; caution with adrenaline in severe peripheral vascular disease or digital ischaemia."
      ],
      equipment: [
        "1% or 2% lidocaine (with or without adrenaline), 5 mL syringe, 25–27G needle, chlorhexidine."
      ],
      steps: [
        "Check and document sensation and perfusion first.",
        "Two-injection dorsal technique: insert the needle at the dorsal base of the digit on one side, raise a wheal, then advance toward the palmar side and inject 1–1.5 mL near the palmar digital nerve, plus 0.5 mL dorsally as you withdraw. Repeat on the other side.",
        "Single palmar (transthecal/subcutaneous) alternative for fingers: inject 2–3 mL subcutaneously at the palmar digital crease in the midline.",
        "Toe: same dorsal approach; the great toe may need a full ring around the base.",
        "Wait 5–10 min and test with a sharp object before starting."
      ],
      aftercare: [
        "Protect the numb digit from burns and injury until sensation returns."
      ],
      pitfalls: [
        "Large volumes in a tight ring can compress vessels: use small volumes.",
        "Lidocaine with adrenaline is safe for digits in most healthy patients; it reduces bleeding and the need for a tourniquet."
      ],
      sources: [
        { title: "Austin Health – Local anaesthetic maximum doses", url: "https://austin.org.au/Assets/Files/Local%20Anaesthetics.July%202023[1].pdf" },
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    },

    {
      id: "laceration",
      title: "Laceration repair (sutures, glue, strips)",
      category: "Wounds & foreign bodies",
      tags: ["suturing", "simple interrupted", "glue", "tetanus"],
      summary: "Clean, explore and close a laceration to restore function and give the best cosmetic result.",
      indications: [
        "Clean or cleaned wounds suitable for primary closure (most within 12–24 h; face up to 24 h or more)."
      ],
      contraindications: [
        "Heavily contaminated wounds, most bites (except face), puncture wounds, wounds needing specialist repair (tendon, nerve, eyelid margin, lip vermilion beyond your skill)."
      ],
      equipment: [
        "Irrigation (tap water or saline, 20–60 mL syringe or tap), local anaesthetic, sterile suture set (needle holder, toothed forceps, scissors), sutures (face 5-0/6-0 non-absorbable; hands 4-0/5-0; limbs/trunk 4-0; scalp 3-0/4-0 or staples), deep absorbable (4-0 polyglactin/poliglecaprone), tissue glue, adhesive strips."
      ],
      steps: [
        "Assess neurovascular status and tendon function before anaesthesia.",
        "Anaesthetise by infiltrating through the wound edges (or use a regional block).",
        "Irrigate thoroughly; explore in a bloodless field (tourniquet for fingers) for foreign bodies and deep injury; debride devitalised tissue.",
        "Choose closure: glue for straight, low-tension wounds <5 cm; strips for superficial low-tension wounds; sutures for tension, irregular edges or mobile areas.",
        "Simple interrupted suture: enter at 90° about 2–3 mm from the edge, follow the curve of the needle so the bite is as wide at the base as at the surface (evertion), exit symmetrically. Instrument tie 3–4 throws, knot off the wound line.",
        "Space sutures about as far apart as their distance from the edge. Close the middle first in long wounds (halving) and align landmarks (vermilion border, skin creases) first.",
        "Use deep absorbable sutures to reduce tension in deep wounds; vertical mattress sutures help evert edges in thick or lax skin.",
        "Clean, dress, and give tetanus prophylaxis if indicated."
      ],
      aftercare: [
        "Keep dry 24–48 h, then gentle washing.",
        "Removal: face 3–5 days, scalp 7–10, trunk and arms 7–10, back 10–14, legs 10–14, joints and hands 10–14.",
        "Return for redness, swelling, pus, fever or wound breakdown; sun protection for scars for 12 months."
      ],
      pitfalls: [
        "Tying knots too tight causes strangulation and 'railroad track' marks: approximate, don't blanch.",
        "Missing a tendon injury: test each tendon against resistance before closing hand wounds.",
        "Gluing over hair-bearing or mobile skin, or letting glue into the wound."
      ],
      sources: [
        { title: "Australian Immunisation Handbook – tetanus", url: "https://immunisationhandbook.health.gov.au" },
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    },

    {
      id: "excision",
      title: "Elliptical skin excision",
      category: "Skin",
      tags: ["ellipse", "melanoma", "BCC", "SCC", "margins"],
      summary: "Full-thickness excision of a skin lesion for diagnosis (excisional biopsy) or definitive treatment, closed primarily.",
      indications: [
        "Suspected melanoma (2 mm margin excisional biopsy), BCC/SCC with appropriate margins, symptomatic benign lesions."
      ],
      contraindications: [
        "Lesions on sites needing flaps or grafts (central face, eyelids, nose tip, ear helix) unless trained; uncontrolled anticoagulation; poor healing sites (lower leg in elderly) need care."
      ],
      equipment: [
        "Skin marker, ruler, lidocaine 1% with adrenaline, sterile set (scalpel size 15, toothed forceps or skin hook, needle holder, scissors), diathermy or cautery, deep absorbable suture (4-0), skin suture (4-0/5-0), specimen pot."
      ],
      steps: [
        "Measure the lesion and mark the margin around it (e.g. 2 mm for suspected melanoma, per guideline for definitive KC treatment).",
        "Draw an ellipse about 3 times as long as wide with 30° corner angles, along relaxed skin tension lines (or lymphatic drainage on limbs for suspected melanoma).",
        "Infiltrate local anaesthetic with adrenaline around the ellipse; wait 7–10 min for vasoconstriction.",
        "Incise perpendicular to the skin, full thickness to subcutaneous fat, in one confident stroke per side, meeting cleanly at the corners.",
        "Lift one corner with a skin hook and excise at a uniform depth in the fat plane.",
        "Mark orientation (e.g. suture at 12 o'clock) if margins matter and send to pathology with clinical details and diagnosis.",
        "Achieve haemostasis; undermine edges in the fat plane if there is tension.",
        "Close with deep absorbable buried sutures then skin sutures (or subcuticular)."
      ],
      aftercare: [
        "Dressing for 24–48 h, then wash gently; removal per site.",
        "Follow up histology and margins; arrange re-excision or referral as needed.",
        "Warn about scar length (about 3× lesion plus margin) and spreading on backs and shoulders."
      ],
      pitfalls: [
        "Short ellipses with wide angles create 'dog ears' at the ends.",
        "Shallow excision leaves deep margins involved: go into fat.",
        "Not checking histology is a common source of harm. Use a results recall system."
      ],
      sources: [
        { title: "Cancer Council – Melanoma clinical practice guidelines", url: "https://cancer.org.au/clinical-guidelines/skin-cancer/melanoma" },
        { title: "Cancer Council – Keratinocyte cancer guidelines", url: "https://cancer.org.au/clinical-guidelines/skin-cancer/keratinocyte-cancer" },
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    },

    {
      id: "punch-biopsy",
      title: "Punch biopsy",
      category: "Skin",
      tags: ["biopsy", "BCC", "rash", "inflammatory dermatosis"],
      summary: "A quick full-thickness cylindrical sample for diagnosing suspected BCC/SCC subtypes, inflammatory rashes and some lesions where excision isn't yet appropriate.",
      indications: [
        "Confirm suspected BCC or SCC before definitive treatment; diagnose rashes (biopsy an established, untreated lesion)."
      ],
      contraindications: [
        "Suspected melanoma (excise completely instead), infection at site."
      ],
      equipment: [
        "Disposable punch (3–4 mm usual), lidocaine with adrenaline, forceps, curved scissors or scalpel, suture (4-0/5-0) or haemostatic agent, specimen pot."
      ],
      steps: [
        "Choose the most representative area (for tumours, the thickest part; for rashes, an established edge).",
        "Infiltrate local anaesthetic.",
        "Stretch the skin perpendicular to the relaxed skin tension lines so the hole becomes an ellipse when released.",
        "Press the punch down and rotate in one direction until it gives way into fat (about the full blade depth on most sites).",
        "Lift the core gently by its base (don't crush the specimen) and snip it off at the fat.",
        "Close with a single suture (for ≥3 mm) or let small punches heal by secondary intention with haemostasis."
      ],
      aftercare: [
        "Dressing 24 h; suture removal per site; follow up histology."
      ],
      pitfalls: [
        "Crushing the specimen with forceps causes artefact.",
        "Too shallow a punch misses the depth needed for diagnosis (e.g. infiltrative BCC)."
      ],
      sources: [
        { title: "Cancer Council – Keratinocyte cancer guidelines", url: "https://cancer.org.au/clinical-guidelines/skin-cancer/keratinocyte-cancer" },
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    },

    {
      id: "shave-biopsy",
      title: "Shave biopsy",
      category: "Skin",
      tags: ["shave", "seborrhoeic keratosis", "BCC", "SCC"],
      summary: "Removes a raised lesion at the level of the dermis for diagnosis or treatment of benign lesions.",
      indications: [
        "Raised lesions suspected to be BCC, SCC in situ, seborrhoeic keratosis or benign naevus (cosmetic)."
      ],
      contraindications: [
        "Suspected melanoma (shaving can transect it and make Breslow thickness impossible to measure); flat lesions needing depth."
      ],
      equipment: [
        "Lidocaine with adrenaline, flexible razor blade or size 15 scalpel, aluminium chloride or cautery, specimen pot."
      ],
      steps: [
        "Infiltrate local anaesthetic under the lesion to raise it.",
        "Hold the blade almost parallel to the skin (flex a razor blade into a curve) and cut through the base of the lesion into the mid-dermis in one smooth motion.",
        "Achieve haemostasis with aluminium chloride or light cautery.",
        "Send the specimen with clinical details."
      ],
      aftercare: [
        "Moist dressing until healed (1–2 weeks); expect a flat, slightly pale scar."
      ],
      pitfalls: [
        "Cutting too deep creates a depressed scar; too superficial misses the diagnosis.",
        "Never shave a suspicious pigmented lesion."
      ],
      sources: [
        { title: "Cancer Council – Melanoma clinical practice guidelines", url: "https://cancer.org.au/clinical-guidelines/skin-cancer/melanoma" },
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    },

    {
      id: "cryotherapy",
      title: "Cryotherapy (liquid nitrogen)",
      category: "Skin",
      tags: ["actinic keratosis", "warts", "seborrhoeic keratosis", "liquid nitrogen"],
      summary: "Freezing to destroy benign or pre-malignant surface lesions with a confident clinical diagnosis.",
      indications: [
        "Actinic keratoses, viral warts, seborrhoeic keratoses, some superficial lesions with a confirmed diagnosis."
      ],
      contraindications: [
        "Undiagnosed or suspicious lesions (no histology is obtained); cold urticaria, cryoglobulinaemia; caution in darker skin (hypopigmentation), over superficial nerves (sides of fingers) and on lower legs of elderly (slow healing)."
      ],
      equipment: [
        "Liquid nitrogen spray canister (or cotton bud), shields/cones, eye protection."
      ],
      steps: [
        "Confirm the diagnosis and explain blistering and pigment change.",
        "Spray from about 1–1.5 cm until a white ice ball forms with a 1–2 mm halo of normal skin.",
        "Typical freeze times: actinic keratosis about 5–10 s single cycle; seborrhoeic keratosis about 5–10 s; plantar warts longer or double freeze-thaw cycles after paring.",
        "Allow a full thaw between cycles if a second freeze is needed."
      ],
      aftercare: [
        "Expect redness, swelling and blistering within 24 h, healing in 1–3 weeks; keep clean, don't de-roof large blisters.",
        "Review lesions that don't resolve: biopsy anything persistent."
      ],
      pitfalls: [
        "Over-freezing causes scarring and permanent hypopigmentation; under-freezing leads to recurrence.",
        "A 'wart' that keeps recurring may be an SCC."
      ],
      sources: [
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    },

    {
      id: "abscess",
      title: "Incision and drainage of abscess",
      category: "Wounds & foreign bodies",
      tags: ["abscess", "I&D", "MRSA", "packing"],
      summary: "Drainage is the key treatment for a skin abscess; antibiotics are an adjunct only in selected cases.",
      indications: [
        "Fluctuant skin abscess (bedside ultrasound helps confirm pus)."
      ],
      contraindications: [
        "Abscesses in high-risk areas (deep neck, perianal/ischiorectal, breast in lactation, hand pulp/palm spaces, face near the nose) beyond your skill: refer; suspected aneurysm (pulsatile)."
      ],
      equipment: [
        "Lidocaine (field block around the abscess), scalpel size 11 or 15, curved haemostat, saline and syringe for irrigation, swab, gauze; packing ribbon only for large cavities."
      ],
      steps: [
        "Anaesthetise with a field block around and under the abscess (local anaesthetic works poorly in acidic pus); consider additional analgesia.",
        "Make a linear incision along skin lines over the most fluctuant point, long enough to drain freely (often the length of the cavity).",
        "Swab the pus for culture.",
        "Gently break up loculations with a haemostat, sweeping the cavity.",
        "Irrigate with saline until clear.",
        "Pack only large cavities (evidence for packing small abscesses is weak); otherwise apply an absorbent dressing."
      ],
      aftercare: [
        "Warm soaks/showers, dressing changes; review in 24–48 h (remove packing).",
        "Antibiotics per eTG if surrounding cellulitis, systemic features, immunocompromise, face/hand or recurrent MRSA.",
        "Recurrent abscesses: consider decolonisation per eTG."
      ],
      pitfalls: [
        "Incision too small, so it seals and re-forms.",
        "Missing an abscess deep to cellulitis: use ultrasound if available."
      ],
      sources: [
        { title: "Therapeutic Guidelines – Antibiotic (eTG complete)", url: "https://www.tg.org.au" },
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    },

    {
      id: "fish-hook",
      title: "Fish hook removal",
      category: "Wounds & foreign bodies",
      tags: ["fish hook", "string-yank", "advance and cut", "barb"],
      summary: "Choose the technique based on hook size, barb depth and site. Anaesthetise first.",
      indications: [
        "Embedded fish hook in skin."
      ],
      contraindications: [
        "Hook in or near the eye (refer urgently), near major vessels or nerves, or deep in a joint or tendon sheath."
      ],
      equipment: [
        "Lidocaine, wire cutters, 18G needle, strong string or fishing line (string-yank), forceps, irrigation."
      ],
      steps: [
        "Anaesthetise locally or with a digital block. Cut off any attached line, lures or extra hooks first.",
        "Retrograde (barbless or very superficial hooks): press down on the hook shank and back it out along its entry path.",
        "String-yank (small/medium hooks in fixed tissue, not face, ears or loose skin): loop string around the bend of the hook; press the shank down against the skin to disengage the barb; yank sharply in line with the shank. Everyone stands clear of the hook's path; eye protection on.",
        "Needle cover: slide an 18G needle along the entry path to sheath the barb, then withdraw hook and needle together.",
        "Advance and cut (barb close to the surface, large or multi-barbed hooks): push the point through the skin, cut off the barb with wire cutters, then back the hook out; or cut the eye end and pull the hook through.",
        "Irrigate and dress; tetanus as indicated."
      ],
      aftercare: [
        "Keep clean; review if redness spreads. Antibiotics only if contaminated or high-risk per eTG."
      ],
      pitfalls: [
        "String-yank on loose tissue (ears, face) tears tissue.",
        "Failing to cut the barb off before backing out causes further damage."
      ],
      sources: [
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" },
        { title: "Australian Immunisation Handbook – tetanus", url: "https://immunisationhandbook.health.gov.au" }
      ]
    },

    {
      id: "corneal-fb",
      title: "Corneal foreign body removal",
      category: "Eye & ENT",
      tags: ["corneal foreign body", "rust ring", "fluorescein", "slit lamp"],
      summary: "Remove superficial corneal foreign bodies under topical anaesthetic with magnification; refer deep, central or penetrating ones.",
      indications: [
        "Superficial corneal foreign body with no penetrating injury."
      ],
      contraindications: [
        "Suspected penetrating injury (high-velocity mechanism, Seidel positive, irregular pupil): shield and refer; deep or central-visual-axis FB if inexperienced; uncooperative patient."
      ],
      equipment: [
        "Topical anaesthetic (e.g. oxybuprocaine or tetracaine), fluorescein, slit lamp or loupes with good light, 25G needle on a syringe or cotton bud, chloramphenicol ointment."
      ],
      steps: [
        "Check and record visual acuity.",
        "Instil topical anaesthetic; evert the upper lid to look for subtarsal foreign bodies.",
        "Try irrigation or a moistened cotton bud first for loose particles.",
        "Stabilise the head on the slit lamp chin rest; rest your hand on the patient's cheek.",
        "Approach tangentially with the needle bevel up, coming from the side (not straight at the eye), and lift the foreign body out.",
        "Stain with fluorescein to assess the remaining abrasion; a small rust ring can be left for 24–48 h to soften (or removed with a burr if trained/referred).",
        "Apply chloramphenicol."
      ],
      aftercare: [
        "Chloramphenicol 4 times daily for about 5 days; oral analgesia; review in 24 h (sooner if worsening).",
        "Never give topical anaesthetic drops to take home (delays healing, masks injury).",
        "Safety glasses for grinding or hammering."
      ],
      pitfalls: [
        "Missing an intraocular foreign body after hammering metal on metal: X-ray/CT orbit.",
        "Pushing straight toward the eye: always come in tangentially."
      ],
      sources: [
        { title: "NSW ACI – Eye Emergency Manual (3rd edition, 2023)", url: "https://aci.health.nsw.gov.au/__data/assets/pdf_file/0013/155011/eye_manual.pdf" }
      ]
    },

    {
      id: "ingrown-toenail",
      title: "Wedge resection with phenol (ingrown toenail)",
      category: "Skin",
      tags: ["partial nail avulsion", "phenol", "matrixectomy"],
      summary: "Partial nail avulsion with chemical matrixectomy for moderate, severe or recurrent ingrown toenails.",
      indications: [
        "Stage 2–3 or recurrent ingrown toenail."
      ],
      contraindications: [
        "Peripheral arterial disease or ischaemic toe, poorly controlled diabetes with neuropathy/ischaemia (relative), phenol allergy."
      ],
      equipment: [
        "Digital block (lidocaine), tourniquet (glove finger or rubber), nail elevator, straight scissors or nail splitter, artery forceps, curette, 80–89% phenol with cotton-tipped applicators, alcohol/saline to flush, paraffin gauze dressing."
      ],
      steps: [
        "Perform a digital block and check anaesthesia; apply a tourniquet for a bloodless field.",
        "Free the lateral 3–4 mm of nail from the bed and nail fold with the elevator, right back under the cuticle.",
        "Cut the nail longitudinally from the free edge to beyond the cuticle with straight scissors or a splitter.",
        "Grasp the strip with artery forceps and remove it with a rolling motion toward the nail edge, including the root.",
        "Curette away granulation tissue.",
        "Apply phenol to the exposed nail matrix with a twisting cotton tip, typically 3 applications of 30 s each, protecting surrounding skin with paraffin.",
        "Flush with alcohol or saline, remove the tourniquet, check perfusion, and dress."
      ],
      aftercare: [
        "Elevate for 24 h; simple analgesia; daily salt-water soaks and dressing changes until healed (2–4 weeks; drainage is normal).",
        "Open-toed or roomy shoes; cut nails straight across."
      ],
      pitfalls: [
        "Leaving a spicule of nail root causes recurrence: remove the full strip.",
        "Forgetting to remove the tourniquet."
      ],
      sources: [
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    },

    {
      id: "epley",
      title: "Epley manoeuvre (posterior canal BPPV)",
      category: "Eye & ENT",
      tags: ["BPPV", "Dix-Hallpike", "canalith repositioning"],
      summary: "Moves displaced otoconia out of the posterior semicircular canal back into the utricle.",
      indications: [
        "Positive Dix-Hallpike: torsional upbeating nystagmus after a few seconds' latency, lasting <60 s, toward the affected (lower) ear."
      ],
      contraindications: [
        "Cervical spine instability or severe neck disease, carotid/vertebral disease concerns, unstable cardiac disease; atypical nystagmus (central cause) needs assessment instead."
      ],
      equipment: [
        "Examination couch where the head can extend over the end or a pillow under the shoulders."
      ],
      steps: [
        "Confirm the affected side with the Dix-Hallpike test (described here for the right ear).",
        "Patient sits on the couch; turn the head 45° to the right.",
        "Lie the patient back quickly with the head extended about 20° below horizontal, still turned right. Hold 30–60 s (until nystagmus and vertigo settle).",
        "Turn the head 90° to the left (now 45° left), keeping the neck extended. Hold 30–60 s.",
        "Roll the patient onto the left side, turning the head a further 90° so they look toward the floor. Hold 30–60 s.",
        "Bring the patient up to sitting with the head still turned left and chin slightly down.",
        "Repeat once or twice in the same session if symptoms persist. For the left ear, mirror every step."
      ],
      aftercare: [
        "Expect mild imbalance for a day or two; nausea may occur.",
        "Teach home Epley or Brandt-Daroff if recurrent; vestibular physiotherapy if persistent."
      ],
      pitfalls: [
        "Treating the wrong side: confirm with Dix-Hallpike first.",
        "Horizontal canal BPPV needs a different manoeuvre (e.g. barbecue roll)."
      ],
      sources: [
        { title: "John Murtagh's General Practice / Murtagh's Practice Tips (textbooks)", url: "" }
      ]
    },

    {
      id: "nasal-packing",
      title: "Anterior epistaxis: cautery and nasal packing",
      category: "Eye & ENT",
      tags: ["epistaxis", "silver nitrate", "nasal tampon", "Rapid Rhino"],
      summary: "Stepwise control of anterior epistaxis: first aid, vasoconstrictor, cautery, then packing.",
      indications: [
        "Anterior epistaxis not controlled by first aid."
      ],
      contraindications: [
        "Cautery: no visible bleeding point, active brisk bleeding (cautery won't work), cauterising both sides of the septum at once."
      ],
      equipment: [
        "Headlight, nasal speculum, suction, co-phenylcaine or other topical vasoconstrictor/anaesthetic, cotton pledgets, silver nitrate sticks, nasal tampon or balloon pack, PPE with eye protection."
      ],
      steps: [
        "PPE on; patient sitting up, leaning forward; blow nose to clear clots.",
        "Spray topical vasoconstrictor/anaesthetic and insert soaked pledgets for 10 min while applying pressure.",
        "Remove pledgets and inspect Little's area with headlight and speculum.",
        "Cautery: roll silver nitrate on the bleeding point for a few seconds, then in a ring around it, working from the periphery inwards. Only one side of the septum.",
        "If still bleeding: lubricate a nasal tampon or balloon pack, insert along the floor of the nose (parallel to the palate, not upward), then expand it (saline for tampons, air for balloons, per product).",
        "Tape the string to the cheek; check the oropharynx for ongoing posterior bleeding."
      ],
      aftercare: [
        "Packs usually stay 24–48 h with ENT advice; antibiotics not routinely needed.",
        "No nose blowing, heavy lifting or hot drinks for a few days; nasal moisturiser twice daily for 1–2 weeks."
      ],
      pitfalls: [
        "Inserting packs upward instead of along the floor of the nose.",
        "Missing a posterior bleed: blood down the throat despite an anterior pack means ETS and transfer."
      ],
      sources: [
        { title: "NSW ACI Emergency Care Institute – clinical tools (epistaxis)", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools" }
      ]
    },

    {
      id: "pib",
      title: "Pressure immobilisation bandage (snakebite)",
      category: "Emergency",
      tags: ["PIB", "snakebite", "first aid"],
      summary: "Slows lymphatic spread of venom until the patient reaches care that can give antivenom.",
      indications: [
        "Suspected bite from an Australian venomous snake (also funnel-web spider, blue-ringed octopus, cone shell)."
      ],
      contraindications: [
        "None in suspected snakebite; don't apply to the neck or torso."
      ],
      equipment: [
        "Broad elastic (preferably with pressure indicator) bandages 10–15 cm wide, splint, marker pen."
      ],
      steps: [
        "Keep the patient still and calm; don't wash the bite site.",
        "Apply a firm bandage over the bite site first, then starting at the fingers or toes, wrap upward covering the whole limb, as firm as for a sprained ankle (you should just be able to slip a finger under it).",
        "Mark the bite site on the bandage.",
        "Splint the limb to prevent movement; immobilise the whole patient (carry, stretcher).",
        "Check distal circulation; note the time applied."
      ],
      aftercare: [
        "Leave the PIB on until the patient is in a facility that can give antivenom and the decision is made with ETS/toxicology."
      ],
      pitfalls: [
        "Bandage too loose (ineffective) or only around the bite (not the whole limb).",
        "Letting the patient walk 'to the car'."
      ],
      sources: [
        { title: "WACHS Snakebite Management Guideline (v7.03, 2024)", url: "https://www.wacountry.health.wa.gov.au/~/media/WACHS/Documents/About-us/Policies/Snakebite-Management-Guideline.pdf" },
        { title: "Isbister et al. Snakebite in Australia (MJA 2013)", url: "https://www.mja.com.au/journal/2013/199/11/snakebite-australia-practical-approach-diagnosis-and-treatment" }
      ]
    },

    {
      id: "hot-water",
      title: "Hot water immersion (marine stings and spines)",
      category: "Emergency",
      tags: ["bluebottle", "stingray", "stonefish", "hot water"],
      summary: "Heat denatures heat-labile marine venoms and gives rapid pain relief.",
      indications: [
        "Bluebottle stings; stingray, venomous fish and sea urchin spine injuries."
      ],
      contraindications: [
        "Reduced sensation (diabetic neuropathy) unless temperature is measured carefully; unconscious patient."
      ],
      equipment: [
        "Basin or bucket, thermometer, hot water source."
      ],
      steps: [
        "Bluebottle: remove tentacles and rinse with seawater (not vinegar).",
        "Fill a basin with water at about 45°C; test with the patient's unaffected hand (or your own) to ensure it's tolerable.",
        "Immerse the affected part: bluebottle about 20 min; stingray/venomous fish/sea urchin up to 90 min, topping up hot water.",
        "If no immersion is possible, use a hot shower at a tolerable temperature.",
        "Add analgesia or a regional block if pain persists; then manage the wound (explore, irrigate, remove spines)."
      ],
      aftercare: [
        "Wound review at 48 h for spine injuries (infection risk); tetanus."
      ],
      pitfalls: [
        "Scalding: always check the temperature, especially in numb limbs or children."
      ],
      sources: [
        { title: "NSW ACI ECI – Non-venomous marine stings", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools/non-venomous-marine-stings" },
        { title: "NSW ACI ECI – Venomous marine stings", url: "https://aci.health.nsw.gov.au/networks/eci/clinical/tools/venomous-marine-stings" }
      ]
    },

    {
      id: "cold-water-immersion",
      title: "Cold water immersion for heat stroke",
      category: "Emergency",
      tags: ["heat stroke", "cooling", "taco method", "body bag"],
      summary: "The fastest field method to cool a patient with heat stroke. Cool first, transport second.",
      indications: [
        "Suspected heat stroke: hyperthermia with CNS dysfunction (confusion, collapse, seizure)."
      ],
      contraindications: [
        "None that outweigh untreated heat stroke; protect the airway in reduced consciousness."
      ],
      equipment: [
        "Body bag, large tarp or tub ('taco' method), ice and cold water, rectal thermometer, monitoring."
      ],
      steps: [
        "Move into shade/air conditioning; call for help and ETS.",
        "Lay the patient on a tarp or in a body bag; lift the edges to form a trough ('taco').",
        "Fill with ice and cold water to cover the body from the neck down; keep the head supported above water.",
        "Stir the water continuously; monitor rectal temperature every few minutes.",
        "Stop cooling at about 38.5–39°C, then dry the patient and monitor for rebound.",
        "Treat seizures and shivering with a benzodiazepine; check glucose and sodium."
      ],
      aftercare: [
        "Transfer for monitoring of rhabdomyolysis, AKI, liver injury and coagulopathy."
      ],
      pitfalls: [
        "Delaying cooling to transport.",
        "Relying on oral, tympanic or axillary temperatures, which underestimate core temperature."
      ],
      sources: [
        { title: "National Trauma Research Institute – Exertional heat stroke treatment in austere settings (ANZCOR 2020)", url: "https://nationaltraumacentre.gov.au/news/exertional-heat-stroke-treatment-in-austere-settings/" }
      ]
    },

    {
      id: "io-access",
      title: "Intraosseous (IO) access",
      category: "Emergency",
      tags: ["IO", "EZ-IO", "resuscitation", "proximal tibia"],
      summary: "Rapid vascular access in arrest or shock when IV access fails (within about 90 s or 2 attempts).",
      indications: [
        "Cardiac arrest, shock, status epilepticus or other emergencies where IV access is delayed."
      ],
      contraindications: [
        "Fracture in the bone, previous IO in the same bone within 48 h, infection over the site, prosthesis at the site."
      ],
      equipment: [
        "Powered IO driver (e.g. EZ-IO) with appropriately sized needle (by weight and tissue depth), chlorhexidine, 10 mL saline flush, extension set, lidocaine (2% preservative-free) for conscious patients, dressing/stabiliser."
      ],
      steps: [
        "Proximal tibia (adults): on the flat anteromedial surface about 2 cm medial to the tibial tuberosity (roughly 3 cm below the patella). Children: 1–2 cm below and just medial to the tuberosity. Alternatives: proximal humerus (adults), distal tibia above the medial malleolus.",
        "Clean the site; stabilise the limb (don't put your hand behind it).",
        "Insert the needle at 90° to the bone until it touches bone; check that at least one black line on the needle is visible (enough length).",
        "Squeeze the trigger and advance with gentle pressure until a loss of resistance; remove the stylet.",
        "Confirm placement (needle stands firm, aspirate marrow if possible); in conscious patients, slowly give lidocaine through the line before flushing.",
        "Flush with 10 mL saline (adults) to open the marrow space, then connect fluids under pressure; secure."
      ],
      aftercare: [
        "Check for extravasation (calf swelling) regularly; remove within 24 h once IV access is established."
      ],
      pitfalls: [
        "Needle too short in obese patients, or through the back of the bone in small children.",
        "Forgetting to flush: flow will be poor without it."
      ],
      sources: [
        { title: "RCH Clinical Practice Guidelines (resuscitation, IO access)", url: "https://www.rch.org.au/clinicalguide/" }
      ]
    }
  ]
};
