#!/usr/bin/env python3
# fs_dynamic_subject_keyword_revised.py
# Classifies files by deriving ONE broad, academic-style subject keyword
# using a single, enhanced prompt with a preferred list and few-shot examples.
# After classification, consolidates similar keywords into fewer folders via LLM.
# Finally, creates a "clean" folder and moves files into respective subfolders,
# handling duplicate filenames by appending _n.

import sys
import re
import json
from pathlib import Path
import requests

# --- Config ---
BASE_URL = "http://localhost:11434"
MODEL = "mistral:7b-instruct-v0.3-q5_1"  # 32k context instruct model
TIMEOUT = 120
FALLBACK = "_uncategorized"
MAX_CONTENT_CHARS = 30000  # Trim content to ~30k chars to fit context
TEMPERATURE = 0.0

# A curated list to guide the LLM towards academic-style keywords.
# This list prevents overly generic or niche terms.
# You can customize this list with your preferred subjects.
APPROVED_SUBJECTS = [
    "mathematics", "computer_science", "physics", "chemistry", "biology",
    "medicine", "psychology", "sociology", "economics", "political_science",
    "history", "philosophy", "literature", "linguistics", "art_history",
    "engineering", "environmental_science", "geology", "astronomy",
    "law", "business", "education"
]

def _trim_content(s: str, limit: int) -> str:
    """Trims a string to a max character limit, preserving the start and end."""
    if len(s) <= limit:
        return s
    head = s[: int(limit * 0.75)]
    tail = s[-int(limit * 0.15):]
    return f"{head}\n...\n{tail}"

def _chat(prompt: str) -> str:
    """Sends a prompt to the Ollama chat API and returns the response."""
    url = f"{BASE_URL.rstrip('/')}/api/chat"
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": TEMPERATURE, "top_p": 0.9, "num_ctx": 32000},
    }
    r = requests.post(url, json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    return ((data.get("message") or {}).get("content") or "").strip()

def _build_prompt(filename: str, content: str, existing_keywords: list[str]) -> str:
    """Builds a single, comprehensive prompt for subject keyword classification."""
    
    # Dynamically build the sections for existing keywords and the approved list
    existing_keywords_text = (
        f"You have already used the following keywords: {', '.join(existing_keywords)}\n"
        "If the file content clearly matches one of these, please reuse it EXACTLY.\n\n"
        if existing_keywords else ""
    )

    approved_subjects_text = (
        "Here is a list of PREFERRED academic subjects. Choose from this list if possible:\n"
        f"{', '.join(APPROVED_SUBJECTS)}\n\n"
    )

    # The core prompt with clear instructions, rules, and few-shot examples
    prompt = f"""
Your task is to classify the following file by determining its primary academic subject area.
Output ONE keyword representing a broad, university-level discipline.

**Rules:**
1.  Base your decision on the file's CONTENTS, not its filename.
2.  The keyword must be a single lowercase word or two words in snake_case (e.g., `computer_science`).
3.  Choose the most general subject that accurately describes the material. Avoid overly specific terms (like 'neurons' when 'biology' is better) and overly generic terms (like 'science' or 'research').
4.  If the content doesn't fit a preferred subject, you may create a new one, but it MUST follow the format and spirit of the list (e.g., `urban_planning`).

{existing_keywords_text}
{approved_subjects_text}
**Examples of correct classification:**
-   **File Content:** "A Python script for data analysis..." -> **Keyword:** `computer_science`
-   **File Content:** "An essay on the fall of the Roman Empire..." -> **Keyword:** `history`
-   **File Content:** "Research paper on cellular mitosis..." -> **Keyword:** `biology`

**File to Classify:**
-   **Filename:** `{filename}`
-   **Content:**
---
{content}
---

Output ONLY the single, final keyword and nothing else.
"""
    return prompt

def _sanitize_keyword(raw_output: str) -> str:
    """Cleans and validates the LLM's output to extract a valid keyword."""
    # Convert to lowercase and search for the first valid-looking keyword
    # A keyword is defined as one or more lowercase letters and underscores
    # bounded by non-word characters (or start/end of string).
    clean_output = raw_output.lower().strip()
    match = re.search(r"\b[a-z_]+\b", clean_output)

    if match:
        return match.group(0)
    
    # Fallback if no valid keyword is found
    return FALLBACK

def get_subject_keyword(filepath: Path, existing_keywords: list[str]) -> str:
    """Processes a single file to get its subject keyword."""
    try:
        content_raw = filepath.read_bytes().decode("utf-8", errors="replace")
        content = _trim_content(content_raw, MAX_CONTENT_CHARS)
        if not content.strip():
            return FALLBACK
    except Exception as e:
        print(f"[ERROR] Could not read file {filepath.name}: {e}", file=sys.stderr)
        return FALLBACK

    try:
        prompt = _build_prompt(filepath.name, content, existing_keywords)
        raw_result = _chat(prompt)
        keyword = _sanitize_keyword(raw_result)
        return keyword
    except requests.exceptions.ConnectionError:
        print("[ERROR] Could not connect to Ollama /api/chat. Is it running?", file=sys.stderr)
        # Exit if the server is down, as no further files can be processed.
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] API call failed for {filepath.name}: {e}", file=sys.stderr)
        return FALLBACK

def _build_consolidation_prompt(keywords: list[str]) -> str:
    """Builds a prompt for consolidating similar keywords into fewer categories."""
    keywords_text = ', '.join(keywords)
    approved_subjects_text = (
        "Here is a list of PREFERRED academic subjects for guidance:\n"
        f"{', '.join(APPROVED_SUBJECTS)}\n\n"
    )

    prompt = f"""
Your task is to review a list of subject keywords derived from file classifications and suggest consolidations.
Group similar or overlapping keywords into a single, broader category. Leave unique ones as-is.

**Rules:**
1. Groups should only be formed if keywords are thematically similar (e.g., 'programming' and 'computer_science' -> 'computer_science').
2. For each group (including singles), suggest ONE consolidated keyword in snake_case (lowercase, underscores for multi-word).
3. Prefer broader, academic-style terms from the preferred list if possible.
4. Output ONLY valid JSON in this exact format:
{{
    "groups": [
        {{"consolidated": "keyword1", "originals": ["kwA", "kwB"]}},
        {{"consolidated": "keyword2", "originals": ["kwC"]}},
        ...
    ]
}}
No additional text.

Keywords to consolidate: {keywords_text}

{approved_subjects_text}
"""
    return prompt

def _parse_consolidations(raw_output: str, original_keywords: list[str]) -> dict[str, str]:
    """Parses the LLM's consolidation output into a mapping: original -> consolidated."""
    mapping = {kw: kw for kw in original_keywords}  # Default: no change
    
    try:
        # Extract JSON from output
        json_match = re.search(r'\{.*\}', raw_output, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            groups = data.get("groups", [])
            for group in groups:
                consolidated = group.get("consolidated", "").strip().lower()
                originals = [o.strip().lower() for o in group.get("originals", [])]
                # Sanitize consolidated
                if re.match(r'^[a-z_]+$', consolidated):
                    for orig in originals:
                        if orig in original_keywords:
                            mapping[orig] = consolidated
    except (json.JSONDecodeError, KeyError, ValueError):
        print("[WARNING] Could not parse consolidation response. No changes applied.", file=sys.stderr)
    
    return mapping

def consolidate_keywords(keywords: list[str]) -> dict[str, str]:
    """Uses LLM to consolidate similar keywords and returns mapping: original -> consolidated."""
    if len(keywords) <= 1:
        return {kw: kw for kw in keywords}
    
    try:
        prompt = _build_consolidation_prompt(keywords)
        raw_result = _chat(prompt)
        mapping = _parse_consolidations(raw_result, keywords)
        return mapping
    except requests.exceptions.ConnectionError:
        print("[ERROR] Could not connect to Ollama for consolidation. Using originals as-is.", file=sys.stderr)
        return {kw: kw for kw in keywords}
    except Exception as e:
        print(f"[ERROR] Consolidation failed: {e}. Using originals as-is.", file=sys.stderr)
        return {kw: kw for kw in keywords}

def process_path(target: Path):
    """Processes all files in a directory or a single file, classifies, consolidates keywords,
    and moves files into a 'clean' folder structure."""
    file_keywords: dict[Path, str] = {}
    keywords_found: list[str] = []

    if target.is_file():
        clean_dir = target.parent / "clean"
        files_to_process = [target]
    else:
        clean_dir = target / "clean"
        files_to_process = [item for item in sorted(target.iterdir()) if item.is_file()]

    print("=== File Classification Phase ===")
    for file_path in files_to_process:
        print(f"Processing: {file_path.name}")
        # Use current keywords_found as existing for reuse
        keyword = get_subject_keyword(file_path, keywords_found)
        print(f" -> Initial Keyword: {keyword}\n---")

        file_keywords[file_path] = keyword
        if keyword not in keywords_found:
            keywords_found.append(keyword)
    
    print(f"\nUnique initial keywords: {', '.join(keywords_found) or 'None'}\n")

    print("=== Consolidation Phase ===")
    consolidated_mapping = consolidate_keywords(keywords_found)
    
    # Track consolidations: group by consolidated
    consolidation_groups = {}
    for orig, cons in consolidated_mapping.items():
        if cons not in consolidation_groups:
            consolidation_groups[cons] = []
        consolidation_groups[cons].append(orig)
    
    # Print consolidation summary
    print("Consolidation Mapping:")
    for cons, origs in sorted(consolidation_groups.items()):
        if len(origs) > 1:
            print(f"  Consolidated '{cons}' <- {', '.join(origs)}")
        else:
            print(f"  Kept as-is: '{cons}'")
    
    final_folders = list(consolidation_groups.keys())
    print(f"\nFinal unique folder names: {', '.join(sorted(final_folders)) or 'None'}\n")

    print("=== Final File Assignments ===")
    for file_path in sorted(file_keywords.keys()):
        orig_kw = file_keywords[file_path]
        final_folder = consolidated_mapping[orig_kw]
        print(f"File: {file_path.name} -> Folder: {final_folder}")

    print("\n=== File Organization Phase ===")
    clean_dir.mkdir(exist_ok=True)
    for folder_name in final_folders:
        subfolder = clean_dir / folder_name
        subfolder.mkdir(exist_ok=True)

    moves_summary = []
    for file_path in sorted(file_keywords.keys()):
        orig_kw = file_keywords[file_path]
        final_folder = consolidated_mapping[orig_kw]
        dest_dir = clean_dir / final_folder

        dest_name = file_path.name
        dest_path = dest_dir / dest_name
        counter = 1
        while dest_path.exists():
            if '.' in dest_name:
                name, ext = dest_name.rsplit('.', 1)
                new_name = f"{name}_{counter}.{ext}"
            else:
                new_name = f"{dest_name}_{counter}"
            dest_path = dest_dir / new_name
            dest_name = new_name
            counter += 1

        print(f"Moving: {file_path.name} -> {final_folder}/{dest_name}")
        file_path.rename(dest_path)
        moves_summary.append((file_path.name, final_folder, dest_name))

    print(f"\nAll files moved to: {clean_dir}")
    print("Processing complete.")

def main():
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <file_or_directory_path>", file=sys.stderr)
        sys.exit(1)
    
    p = Path(sys.argv[1]).expanduser()
    if not p.exists():
        print(f"[ERROR] Path does not exist: {p}", file=sys.stderr)
        sys.exit(1)
        
    process_path(p)

if __name__ == "__main__":
    main()
