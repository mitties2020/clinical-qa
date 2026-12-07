// Reference rules for the Kalbarri PFP profile only. Amounts are MBS benefits.
(() => {
  const cues = [
    [/biops|punch sample/i, '30071', 'Skin biopsy mentioned. Was an independent diagnostic skin biopsy performed and the specimen sent to pathology? A planned biopsy or a pathology result alone is insufficient.'],
    [/cryotherap|solar keratos|actinic keratos/i, '30192', 'Ablation mentioned. Confirm the diagnosis, sites and number actually treated. This item requires at least ten premalignant lesions.'],
    [/spirometr/i, '11505', 'Diagnostic spirometry: check the indication, permanent pre/post-bronchodilator trace, three or more recordings and 12-month limit.'],
    [/spirometr/i, '11506', 'For monitoring or other qualifying spirometry, check this alternative descriptor and the recorded pre/post-bronchodilator measurements.'],
    [/chronic.{0,20}plan|care plan|GPCCMP/i, '392', 'Was an eligible chronic condition plan actually prepared? Check usual practice, MyMedicare registration, timing and required plan elements before choosing the specific service.'],
    [/chronic.{0,20}plan|care plan|GPCCMP/i, '393', 'If an existing plan was reviewed, check review eligibility and documented changes. Preparation and review are alternatives. Do not add the ordinary attendance for the same work.'],
    [/\bECG\b|electrocardiogra/i, '11714', 'ECG mentioned. This trace-and-clinical-note item excludes an associated attendance item.'],
  ];
  const dialog = document.querySelector('#mbsReview');
  const form = document.querySelector('#mbsForm');
  const results = document.querySelector('#mbsResults');
  function line(message, item) {
    const p = document.createElement('p');
    if (item) {
      const link = document.createElement('a');
      link.href = 'https://www9.health.gov.au/mbs/fullDisplay.cfm?type=item&q=' + item;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.textContent = 'MBS ' + item;
      p.append(link, ' — ');
    }
    p.append(message);
    results.append(p);
  }
  document.querySelector('#openMbs').addEventListener('click', () => {
    form.reset();
    results.replaceChildren();
    dialog.showModal();
  });
  document.querySelector('#closeMbs').addEventListener('click', () => dialog.close());
  form.addEventListener('input', () => results.replaceChildren());
  form.addEventListener('submit', event => {
    event.preventDefault();
    results.replaceChildren();
    const fields = form.elements;
    const minutes = fields.minutes.valueAsNumber;
    const bulk = fields.billing.value === 'bulk';
    if (fields.eligible.checked && Number.isFinite(minutes) && minutes > 5) {
      const tiers = [[25,'185',35.95], [45,'189',69.70], [60,'203',102.65], [Infinity,'301',166.30]];
      const [,item,benefit] = tiers.find(([limit]) => minutes <= limit);
      line('Attendance candidate. Medicare benefit $' + benefit.toFixed(2) + '.', item);
      if (bulk) line('Eligible MM6 attendance incentive $40.65. Combined benefit $' + (benefit + 40.65).toFixed(2) + '.', '75875');
      else line('Private billing: the benefit is the patient rebate. No bulk-billing incentive applies to this attendance.');
    } else if (fields.eligible.checked && Number.isFinite(minutes) && minutes > 0) {
      line('Brief attendance candidate. Verify the full descriptor.', '179');
      if (bulk) line('Check the standard MM6 incentive for an eligible bulk-billed brief attendance.', '75857');
    } else line('An attendance candidate needs confirmed eligibility and actual attendance minutes.');
    const note = document.querySelector('#clinicalInput').value;
    const matches = cues.filter(([pattern]) => pattern.test(note));
    if (matches.length) {
      line('Review prompts from the note. These may describe previous, planned or excluded services. Confirm what occurred today.');
      for (const [,item,prompt] of matches) line(prompt,item);
      line('For each distinct eligible bulk-billed service, check its own incentive and same-day exclusions. Procedure time cannot count towards attendance minutes.', '75857');
    } else line('No additional prompts matched the current consult text. This review covers selected MBS items only.');
  });
})();
