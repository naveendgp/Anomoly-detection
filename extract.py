import json

with open('generalist_anomaly.ipynb', 'r', encoding='utf-8') as f:
    notebook = json.load(f)

with open('extracted_notebook.py', 'w', encoding='utf-8') as f:
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            f.write(''.join(cell['source']))
            f.write('\n\n')
