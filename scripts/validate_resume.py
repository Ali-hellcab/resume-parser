#!/usr/bin/env python3
"""Validate resume JSON against the strict schema and print normalized JSON.

Usage: python validate_resume.py <resume.json>   (or '-' for stdin)
"""
import json
import sys
from typing import List

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ResumeData(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    full_name: str = Field("", alias="Full Name")
    email: str = Field("", alias="Email")
    phone_number: str = Field("", alias="Phone Number")
    education: List[str] = Field(default_factory=list, alias="Education")
    qualifications: List[str] = Field(default_factory=list, alias="Qualifications")


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: validate_resume.py <resume.json | ->", file=sys.stderr)
        return 2
    raw = sys.stdin.read() if sys.argv[1] == "-" else open(sys.argv[1], encoding="utf-8").read()
    try:
        result = ResumeData.model_validate_json(raw)
    except ValidationError as e:
        print(f"INVALID:\n{e}", file=sys.stderr)
        return 1
    print(json.dumps(result.model_dump(by_alias=True), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
