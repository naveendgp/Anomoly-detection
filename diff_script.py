import difflib

with open('extracted_notebook.py', 'r', encoding='utf-8') as f1:
    text1 = f1.readlines()

with open('new_anomaly_extracted.py', 'r', encoding='utf-8') as f2:
    text2 = f2.readlines()

diff = list(difflib.unified_diff(text1, text2, fromfile='old', tofile='new'))

# Print first 50 lines of diff
print(''.join(diff[:50]))
if len(diff) > 50:
    print(f"... and {len(diff) - 50} more lines of changes.")
