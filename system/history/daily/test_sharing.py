import unittest
from unittest.mock import patch
from sharing import pressure
from screen_cpu import shortlist


class Sharing(unittest.TestCase):
    def check(self,usage,own):
        zero=dict.fromkeys(range(128),0)
        a=(0,zero,0)
        b=(1,{**zero,**usage},own)
        with patch("sharing.os.sysconf",return_value=100,create=True):
            return pressure(a,b,own is not None)[0]

    def test_own(self):
        self.assertEqual(self.check(dict.fromkeys(range(10),100),10),"")
        self.assertEqual(self.check({0:90},0),"target_cpu")

    def test_unrelated(self):
        self.assertEqual(self.check({50:100},0),"")
        self.assertEqual(self.check({64:90},0),"SMT")
        self.assertEqual(self.check({1:30},None),"target_cpu")
        self.assertEqual(self.check(dict.fromkeys(range(128),90),8),"host_cpu")

    @patch("sharing.os.sysconf",return_value=100,create=True)
    def test_missing_accounting(self,_):
        self.assertEqual(pressure((0,dict.fromkeys(range(128),0),None),
                                  (1,dict.fromkeys(range(128),0),None),True)[0],"accounting")

    def test_shortlist(self):
        item=dict(host="lab-p800",gcc=True,arch="x86_64",busy_pct=1,free_gib=64,
                  idle_threads=16,load=1,cpus=32,runner=False)
        self.assertEqual(shortlist([item,dict(item,busy_pct=75),dict(item,free_gib=1),
                                    dict(host="lab-s60",error="denied")]),[item])
