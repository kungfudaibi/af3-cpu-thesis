from runtime import event, remote, save, s
from pathlib import Path
import json
v1 = json.loads(Path('../thesis-grid/state.json').read_text())
assert len(v1['history']) == 3
assert min(v1['history'], key=lambda h:h['score'])['rows']==256
save()
event('保留 V1 三轮结果，V2 开始采集 256 行对照的 CPU 热点。')
print(remote('256_where_245'))

