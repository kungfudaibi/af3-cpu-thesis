import os, sys, subprocess, json, datetime
from pathlib import Path
os.umask(0o077)
os.chdir(Path(__file__).resolve().parent)
cmd=os.environ.get('SSH_ORIGINAL_COMMAND') or ' '.join(sys.argv[1:])
import re
cmd=cmd.removeprefix('/usr/bin/python3 -I /root/private_data/thesis-cpu/gate.py ')
if not re.fullmatch(r'model-status|model-run (?:sdpa|chunk32|k[0-9.]{1,16})|status|explore [k0-9.\-]{1,48}|(?:test|run) [357]{3}',cmd):
    sys.exit('denied')
if cmd.startswith('model-'):
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from model_gate import full
    full(cmd)
    sys.exit(0)
if cmd!='status':
    action,os.environ['EXTRAS']=cmd.split()
    day=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).date()
    import fcntl
    lock=open('dispatch.lock','a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(75)
    if action == 'explore':
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from gate_loop import dispatch
        dispatch(os.environ['EXTRAS'])
        sys.exit(0)
    marker=Path(action+'-'+os.environ['EXTRAS']+'.json')
    if marker.exists():
        print(marker.read_text())
        sys.exit(0)
    if Path('STOP').exists():
        sys.exit(75)
    if not marker.exists():
        with open('runner.log','a') as log:
            result=subprocess.run(['/usr/bin/nice','-n','15','/usr/bin/timeout','600','/usr/bin/python3','-u','bench.py'],stdout=log,stderr=log)
        if result.returncode:
            sys.exit('benchmark failed or yielded')
if Path('latest').exists():
    state=json.loads((Path(Path('latest').read_text())/'state.json').read_text())
    if cmd!='status':
        if state['status']!='complete' or state['extras']!=os.environ['EXTRAS']:
            sys.exit('unexpected result')
        tmp=marker.with_suffix('.tmp')
        tmp.write_text(json.dumps(state))
        tmp.replace(marker)
    print(json.dumps(state))
else:
    print('{"status":"ready"}')

