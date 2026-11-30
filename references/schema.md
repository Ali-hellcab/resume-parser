# Output schema

| Key | Type | Notes |
|---|---|---|
| Full Name | string | As written on the resume |
| Email | string | Primary email only |
| Phone Number | string | Keep original formatting |
| Education | list[string] | One entry per degree/school, e.g. "B.Sc. Computer Science, MIT, 2020" |
| Qualifications | list[string] | Skills, certifications, key experience highlights |

No extra keys are allowed. Missing data: `""` or `[]`.

Example:
```json
{
  "Full Name": "Jane Doe",
  "Email": "jane@example.com",
  "Phone Number": "+1 555 123 4567",
  "Education": ["B.Sc. Computer Science, MIT, 2020"],
  "Qualifications": ["Python", "AWS Certified Developer", "3 years backend experience"]
}
```
