import json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import controller as c
from summary import collect

class Queue(unittest.TestCase):
    def setUp(self):
        old=Path.cwd()
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir,old)
        os.chdir(temp.name)
        Path('explore').mkdir()
        self.state=dict(job="chunk32-20261222T024725Z",program="chunk32",status="running",cases={})

    def heartbeat(self,state):
        c.save_json(Path('heartbeat.json'),state)
        c.tick()

    def test_start(self):
        self.heartbeat(dict(status='ready'))
        self.assertEqual(c.read(c.NEXT)["key"],"full:chunk32")
        self.heartbeat(self.state)
        self.assertFalse(c.NEXT.exists())
        self.heartbeat(dict(self.state,status="failed"))
        self.assertFalse(c.NEXT.exists())
        self.state["cases"]["583aa_1CF3"]=[dict(program="stock",verified=True)]
        self.heartbeat(dict(self.state,status="complete"))
        self.assertEqual(c.read(c.NEXT)["key"],"calibrate")

    def test_wrong_device(self):
        with self.assertRaises(ValueError):
            c.consume({"key":"calibrate"},dict(arch="x86_64",experiment="calibrate"))

    def test_stop(self):
        Path("STOP").touch()
        self.heartbeat(dict(status="ready"))
        self.assertFalse(c.NEXT.exists())

    def test_bad_id(self):
        with self.assertRaises(ValueError):
            self.heartbeat(dict(self.state,job="../bad"))

    def test_independent(self):
        for name,v in [("thesis-scnet",200),("thesis-kunpeng",300)]:
            path=Path(name)/"explore/model/a.json"
            path.parent.mkdir(parents=True)
            self.state["cases"]={"long":[dict(program="stock",verified=True,elapsed_s=v)],
                                 "bad":[dict(program="stock",verified=False,elapsed_s=10)]}
            c.save_json(path,self.state)
        result=collect(Path("."))
        self.assertEqual(len(result),2)
        self.assertEqual(result[("鲲鹏","long")][0]["elapsed_s"],300)
        self.assertEqual(result[("海光","long")][0]["elapsed_s"],200)

