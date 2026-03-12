import json
with open('New Anomoly.ipynb', encoding='utf-8') as f:
    nb = json.load(f)
with open('new_anomaly_extracted.py', 'w', encoding='utf-8') as out:
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'code':
            out.write(''.join(cell.get('source', [])))
            out.write('\n\n')
