---
name: resume-parser
description: Parse resumes (PDF, DOCX, PNG/JPG scans, MP3/WAV spoken resumes) into validated structured JSON with Full Name, Email, Phone Number, Education and Qualifications. Use whenever the user gives you a resume or CV file, asks to extract candidate details, screen applicants, build a candidate list, or turn a resume into JSON/CSV, even if they don't say "parse".
---

# Resume Parser

Turns a resume file into strict, validated JSON. You (the agent) do the
understanding; the bundled scripts do text extraction and schema validation.
No external API key is needed.

## Setup (once)

```bash
pip install -r requirements.txt
# Only if needed:
pip install -r requirements-ocr.txt     # scanned images / image-only PDFs
pip install -r requirements-audio.txt   # MP3 / WAV spoken resumes
```

## Workflow

1. **Extract raw text**
   ```bash
   python scripts/extract_text.py <path-to-resume> > resume.txt
   ```
   Supported: `.pdf .docx .png .jpg .jpeg .mp3 .wav`. Max 15 MB. Text is capped
   at 12,000 characters. Errors go to stderr with a non-zero exit code.
   - If the file is an image and you can view images natively, read it
     directly instead of running OCR.
   - If the script reports no text for a PDF, it is probably scanned: install
     the OCR extra and retry, or rasterize and read the pages visually.

2. **Fill the schema yourself.** Read `resume.txt` and write JSON with
   EXACTLY these keys (see `references/schema.md` for details):
   `"Full Name"` (string), `"Email"` (string), `"Phone Number"` (string),
   `"Education"` (list of strings), `"Qualifications"` (list of strings).
   Use `""` or `[]` when something is absent. Never invent information.

3. **Validate**
   ```bash
   python scripts/validate_resume.py resume.json
   ```
   Prints the normalized JSON on success. On failure it prints the validation
   errors; fix the JSON and re-run (one or two retries is enough).

4. **Deliver** the validated JSON to the user. If they want a spreadsheet,
   convert it to CSV. Batch jobs: loop over files, then merge the results.

## Notes

- Noisy OCR or transcripts: normalize obvious errors (e.g. spaces inside an
  email) only when the intent is unambiguous; otherwise leave the text as is.
- Resumes contain personal data. Keep it local; don't upload it anywhere.
