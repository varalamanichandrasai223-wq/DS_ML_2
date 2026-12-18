import xml.etree.ElementTree as ET
from pathlib import Path
import csv,json
p=Path('simulation/demo/traffic.rou.xml')
root=ET.parse(p).getroot()
routes={r.get('id') for r in root.findall('route')}
rows=[r.attrib for r in root.findall('vehicle')]
ids=set()
for row in rows:
 assert row['id'] not in ids and row['route'] in routes and row['type'] in ('car','heavy') and 0<=int(row['depart'])<300
 ids.add(row['id'])
with open('reports/demand.csv','w',newline='') as f:
 w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
Path('reports/quality.json').write_text(json.dumps(dict(vehicles=len(rows),routes=len(routes),trucks=sum(r['type']=='heavy' for r in rows),duplicate_ids=len(rows)-len(ids),source='synthetic demo, seed 1'),indent=2))
