// Shared by the consultation and patient list pages.
(function () {
  // Messages the app itself writes into the output box. They are not notes, so they
  // must never be saved as one or moved back over what the clinician typed.
  const STATUS_TEXT = /^(Output will appear here|Generating\.\.\.|Please enter clinical information|Select (or add )?a patient|Consult started|Output moved back|Saved note moved back|No output generated|Your session has expired)/;

  function isStatusText(text) {
    const value = String(text || "").trim();
    return !value || STATUS_TEXT.test(value);
  }

  async function convertNotes(clinicalData, type, buildTemplate) {
    let reason = "the server could not be reached";
    try {
      const res = await fetch("/convert-notes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ clinical_data: clinicalData, note_type: "consultation_note", consult_type: type })
      });
      if (res.status === 401) return "Your session has expired. Open the login page in another tab, log in, then convert again. Your input is still here.";
      const data = await res.json().catch(() => ({}));
      if (res.ok) return data.clinical_notes || data.output || "No output generated.";
      reason = data.error || `error ${res.status}`;
    } catch (_) { /* keep the default reason */ }
    return [
      `WARNING: AI NOTE GENERATION FAILED (${reason}).`,
      "The text below is a blank template with your input pasted in. Its wording is standard text, NOT a record of what happened. Check every line before use.",
      "",
      buildTemplate()
    ].join("\n");
  }

  window.VividNoteSafety = { isStatusText, convertNotes };
})();
