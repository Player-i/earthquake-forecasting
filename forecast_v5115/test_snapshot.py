import unittest
from datetime import timedelta
from forecast_v5115.snapshot import BLOCKS,audit,clock,boundary_tree,sanitized_entry,commit_url

def s(i): return f"{i:040x}"
def row(i, d, t="09:00:00", p=None):
    stamp = f"{d}T{t}Z"
    return {"sha":s(i),"tree":s(i+100),"parent":s(i-1 if p is None else p),
            "author":stamp,"committer":stamp,"signature_verified":False}

class SnapshotTest(unittest.TestCase):
    def test_url_frozen(self):
        self.assertIn("sha=514b3bde75fadad773bbb38c880a3a25fa0671c2",commit_url(BLOCKS[0]))
    def test_gap_multiple_noon_and_late(self):
        r = audit(BLOCKS[0],[row(1,"2024-07-01"),row(2,"2024-07-01","10:00:00"),
                        row(3,"2024-07-02","12:00:00"),row(4,"2024-07-03","12:01:00")])
        self.assertEqual(r["covered_slots"],1)
        self.assertEqual(r["required_daily_slots"],56)
        self.assertEqual(r["multiple_preissue_days"],["2024-07-01"])
        self.assertEqual(r["exact_noon_ties"],1)
        self.assertEqual(r["after_noon_commits"],1)
        self.assertEqual(r["selected"][0]["commit"],s(2))
        self.assertFalse(r["public_availability_proven"])
    def test_noncontiguous_or_repeat_fails(self):
        for rows in ([row(1,"2024-07-01"),row(3,"2024-07-02")],
                     [row(1,"2024-07-01")]*2,
                     [row(1,"2024-07-01"),row(2,"2024-07-01")]):
            with self.assertRaises(ValueError): audit(BLOCKS[0],rows)
    def test_utc_and_author(self):
        for v in ("2024-07-01T09:00:00+01:00","2024-07-01","2024-07-01T09:00:00.1Z"):
            with self.assertRaises(ValueError): clock(v)
        r=row(1,"2024-07-01"); r["author"]="2024-07-01T10:00:00Z"
        with self.assertRaises(ValueError): audit(BLOCKS[0],[r])
    def test_pagination_fails(self):
        with self.assertRaises(ValueError): audit(BLOCKS[0],[row(1,"2024-07-01")]*100)
    def test_sanitize_does_not_read_extra_fields(self):
        r=row(1,"2024-07-01")
        v=sanitized_entry({"sha":r["sha"],"parents":[{"sha":r["parent"]}],
             "commit":{"tree":{"sha":r["tree"]},"author":{"date":r["author"]},
                       "committer":{"date":r["committer"]},"verification":{"verified":False},
                       "message":"ignored"}, "files":"ignored"})
        self.assertEqual(r,v)
    def test_boundary_tree_exact(self):
        r=audit(BLOCKS[0],[row(1,"2024-07-01")])
        root={"sha":s(101),"truncated":False,"tree":[{"path":"EHP_CSV","type":"tree","sha":s(200)}]}
        tree={"sha":s(200),"truncated":False,"tree":[{"path":"2024.ehpcsv","type":"blob","sha":s(300),"size":10}]}
        self.assertEqual(boundary_tree(r,"2024-07-01",root,tree)["blob"],s(300))
        with self.assertRaises(ValueError): boundary_tree(r,"2024-08-25",root,tree)
        with self.assertRaises(ValueError): boundary_tree(r,"2024-07-01",{**root,"truncated":True},tree)
        with self.assertRaises(ValueError): boundary_tree(r,"2024-07-01",root,{**tree,"sha":s(5)})

if __name__ == "__main__": unittest.main()
