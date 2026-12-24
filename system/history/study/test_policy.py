import unittest
from policy import choices, gate, summarize, ROOT


def fixture(ratio):
    return dict(job=ROOT, cases=[dict(axis=a,mask=m,pairs_ms=[[100,100*ratio]]*4,
        profile_ms=[["aten::where",9]],kernel="aten::_scaled_dot_product_flash_attention_for_cpu",
        max_error=0) for a in (False,True) for m in ("mixed","padded","full")])


class Tests(unittest.TestCase):
    def test_profile(self):
        for field, value in (("profile_ms",[]), ("kernel","wrong"), ("pairs_ms",[])):
            data = fixture(.7)
            data["cases"][0][field] = value
            with self.assertRaises(ValueError):
                summarize(ROOT,data)

    def test_gates(self):
        a = summarize(ROOT,fixture(.7))
        b = summarize(ROOT,fixture(.65))
        self.assertTrue(gate(a,b))
        self.assertFalse(gate(a,a))
        b["cases"]["full0"]["ms"] = 80
        self.assertFalse(gate(a,b))

    def test_seen(self):
        seen = {ROOT,"64_where_245","256_pack_245"}
        opts = choices(ROOT,seen)
        self.assertFalse(seen.intersection(opts["layout"]+opts["blocking"]))
        self.assertTrue(set(opts["layout"]).isdisjoint(opts["blocking"]))

