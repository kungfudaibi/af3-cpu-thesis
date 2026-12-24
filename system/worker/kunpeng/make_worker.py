"""Generate ARM variant alongside the unchanged live x86 runner."""
from pathlib import Path
import tarfile, shutil

here=Path(__file__).resolve().parent
root=here.parents[1]/'scnet'
out=here/'bundle'
env=out/'xfold-env'
env.mkdir(exist_ok=True,parents=True)
def adapt(name, changes, dest=out, source=root):
    s=(source/name).read_text(encoding='utf8')
    for old,new in changes:
        if old not in s: old=old.replace(chr(34),chr(39))
        assert old in s,old
        s=s.replace(old,new)
    (dest/name).write_text(s,encoding='utf8',newline='\n')

memory=[("int(Path('/sys/fs/cgroup/memory.current').read_text())>45*2**30",
         "__import__('resources_arm').pressure()"),
        ("Path('/sys/fs/cgroup/cpu.max').read_text().split()","__import__('resources_arm').quota()")]
adapt('bench.py',memory+[("int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])/1e6",
                         "int(Path('/sys/fs/cgroup/cpuacct/cpuacct.usage').read_text())/1e9")])
adapt('cpu_select.py',[('int(dict(x.split() for x in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())["usage_usec"])',
                        'int(Path("/sys/fs/cgroup/cpuacct/cpuacct.usage").read_text())//1000')],env)
adapt('full_eval.py',[('int(Path("/sys/fs/cgroup/memory.current").read_text())>45*2**30',"__import__('resources_arm').pressure()"),
                      ('Path("/sys/fs/cgroup/cpu.max").read_text().split()', "__import__('resources_arm').quota()"),
                      ('state=dict(job=', 'state=dict(arch="aarch64",job='),
                      ('10800)', '18000)')],env)
adapt('instrument.py',[],env)
adapt('build_scnet.sh',[('building_x86','building_arm'),('py="$PWD/.venv/bin/python"', 'export PATH="$PWD/.venv/bin:$PATH"\npy="$PWD/.venv/bin/python"'),
                         ('CMAKE_BUILD_PARALLEL_LEVEL=8','CMAKE_BUILD_PARALLEL_LEVEL=5')],env)
adapt("native_kernel.py",[('"-march=native"','"-march=armv8.2-a+sve", "-msve-vector-bits=256"'),
                          ('("xmm","ymm","zmm")','("z0.","z1.","p0/","v0.")'),('asm.count("%"+reg)','asm.count(reg)')])
adapt("hardware.py",[('!= "x86_64"','!= "aarch64"'),('syscall(298','syscall(241'),('Linux x86_64','Linux ARM64')])
adapt('gate_loop.py',[('"/usr/bin/python3"','str(Path("xfold-env/.venv/bin/python").resolve().parent.parent / "bin/python")' if False else '"xfold-env/.venv/bin/python"')])
for f in ['evidence.py','recipes.py']:
    adapt(f,[])
for f in ['resources_arm.py','worker.py']:
    adapt(f,[],source=here)
with tarfile.open(here/'worker.tar.gz','w:gz') as tf:
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in (".py",".sh"):
            tf.add(p,p.relative_to(out),recursive=False)

