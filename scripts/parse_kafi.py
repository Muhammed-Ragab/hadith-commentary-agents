"""Parse the OpenITI text of al-Kulaynī, al-Kāfī into the JSON the Query-Agent reads.

Source: OpenITI al-Kāfī, version Shia001122Vols (see data/README.md). Usage, from the repository root:

    python scripts/parse_kafi.py path/to/kulaini.txt [--out data/kafi_raw.json]

The parsing functions are unchanged from the script that built the released runs' file.
"""
import re
import json

def parse_kulaini_text(input_text):
    # Initialize data structure
    data = {
        "book_name": "الكافي - الكليني",
        "chapters": []
    }
    
    # Compile regex patterns
    chapter_pattern = re.compile(r"^### \| \((.*?)\)", re.MULTILINE)
    hadith_start_pattern = re.compile(r"^# (\d+)\s*-\s*(.*)$", re.MULTILINE)
    
    current_chapter = None
    global_hadith_number = 1  # Global counter for hadith numbering
    
    # Split the text into lines for processing
    lines = input_text.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # Check for chapter
        chapter_match = chapter_pattern.match(line)
        if chapter_match:
            current_chapter = {
                "chapter_name": chapter_match.group(1),
                "hadiths": []
            }
            data["chapters"].append(current_chapter)
            i += 1
            continue
        
        # Check for hadith
        hadith_match = hadith_start_pattern.match(line)
        if hadith_match:
            hadith_number = global_hadith_number  # Use the global counter for hadith numbering
            global_hadith_number += 1  # Increment the global hadith number
            
            hadith_content = [hadith_match.group(2)]
            
            # Collect all lines of the hadith until the next hadith or chapter
            j = i + 1
            while j < len(lines):
                next_line = lines[j]
                next_line_stripped = next_line.strip()
                
                # Check for the start of the next hadith or chapter
                if (chapter_pattern.match(next_line_stripped) or
                    hadith_start_pattern.match(next_line_stripped)):
                    break
                
                # Append non-empty lines to hadith content
                hadith_content.append(next_line.strip())
                j += 1
            
            # Join all lines into a single string
            full_content = ' '.join(hadith_content)
            
            # Split isnad and matn
            isnad_matn_split = re.split(r'(?<=:)\s+', full_content, maxsplit=1)
            if len(isnad_matn_split) == 2:
                isnad = isnad_matn_split[0].strip()
                matn = isnad_matn_split[1].strip()
            else:
                isnad = full_content.strip()
                matn = ""
            
            # Create the hadith entry
            hadith_entry = {
                "hadith_number": hadith_number,
                "isnad": isnad,
                "matn": matn
            }
            if current_chapter is not None:
                current_chapter["hadiths"].append(hadith_entry)
            
            i = j  # Move the index to the line where we stopped
            continue
        
        i += 1  # Move to the next line if no matches found
    
    return data


def main():
    import argparse
    import sys
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description="Parse the OpenITI text of al-Kulaynī, al-Kāfī into data/kafi_raw.json.")
    p.add_argument("input", help="the OpenITI text file")
    p.add_argument("--out", default="data/kafi_raw.json")
    args = p.parse_args()
    with open(args.input, 'r', encoding='utf-8') as file:
        input_text = file.read()
    parsed_data = parse_kulaini_text(input_text)
    with open(args.out, 'w', encoding='utf-8') as outfile:
        json.dump(parsed_data, outfile, ensure_ascii=False, indent=2)
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
