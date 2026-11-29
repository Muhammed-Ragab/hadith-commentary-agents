"""Parse the OpenITI text of Ṣaḥīḥ al-Bukhārī into the JSON the Query-Agent reads.

Source: OpenITI 0256MuhammadBukhari.Sahih, version JK000110 (see data/README.md). Usage, from the repository root:

    python scripts/parse_bukhari.py path/to/bukhari.txt [--out data/bukhari_raw.json]

The parsing functions are unchanged from the script that built the released runs' file.
"""
import re
import json

def parse_bukhari_text(input_text):
    # Initialize data structure
    data = {
        "book_name": "صحيح البخاري",
        "chapters": []
    }
    
    # Compile regex patterns
    chapter_pattern = re.compile(r"^### \| \((.*?)\)")
    subchapter_pattern = re.compile(r"^### \|\| \((.*?)\)")
    
    # Modified hadith pattern to capture multiline content
    hadith_start_pattern = re.compile(r"^# (\d+)\s+(.*?)$")
    
    current_chapter = None
    current_subchapter = None
    current_hadith = None
    
    lines = input_text.split('\n')
    i = 0
    
    while i < len(lines):
        line = lines[i].strip()
        
        # Check for chapter
        if chapter_match := chapter_pattern.match(line):
            current_chapter = {
                "chapter_name": chapter_match.group(1),
                "sub_chapters": []
            }
            data["chapters"].append(current_chapter)
            current_subchapter = None
        
        # Check for subchapter
        elif subchapter_match := subchapter_pattern.match(line):
            if current_chapter is not None:
                current_subchapter = {
                    "sub_chapter_name": subchapter_match.group(1),
                    "hadiths": []
                }
                current_chapter["sub_chapters"].append(current_subchapter)
        
        # Check for hadith
        elif hadith_match := hadith_start_pattern.match(line):
            if current_subchapter is not None:
                hadith_number = hadith_match.group(1)
                hadith_content = [hadith_match.group(2)]
                
                # Collect all lines of the hadith until next hadith or chapter/subchapter
                j = i + 1
                while j < len(lines):
                    next_line = lines[j].strip()
                    if (next_line.startswith('# ') or 
                        next_line.startswith('### |')):
                        break
                    if next_line:  # Only append non-empty lines
                        hadith_content.append(next_line)
                    j += 1
                
                # Join all lines and split into isnad and matn
                full_content = ' '.join(hadith_content)
                parts = full_content.split('*', 1)
                
                isnad = parts[0].strip()
                matn = parts[1].strip() if len(parts) > 1 else ""
                
                hadith_entry = {
                    "hadith_number": hadith_number,
                    "isnad": isnad,
                    "matn": matn
                }
                current_subchapter["hadiths"].append(hadith_entry)
                i = j - 1  # Adjust index to account for processed lines
        
        i += 1
    
    return data


def main():
    import argparse
    import sys
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description="Parse the OpenITI text of Ṣaḥīḥ al-Bukhārī into data/bukhari_raw.json.")
    p.add_argument("input", help="the OpenITI text file")
    p.add_argument("--out", default="data/bukhari_raw.json")
    args = p.parse_args()
    with open(args.input, 'r', encoding='utf-8') as file:
        input_text = file.read()
    parsed_data = parse_bukhari_text(input_text)
    with open(args.out, 'w', encoding='utf-8') as outfile:
        json.dump(parsed_data, outfile, ensure_ascii=False, indent=2)
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
