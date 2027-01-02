import unittest
from forecast_v5117.maturity import PILOT_DAY, classify_push, REPO, extend, PUSH_SQL
HEAD="b90b4fc64f10651c9956f0527a47a9001e527923"

def prior():
    return {"blocks":[{"selected":[{"day":PILOT_DAY,"clock":PILOT_DAY+"T09:01:18Z","commit":HEAD}]}]}
def row(t="09:15:00",head=HEAD,ident="123"):
    return {"event_id":ident,"repo_name":REPO,"public":True,"created_at":PILOT_DAY+"T"+t+"Z",
            "ref":"refs/heads/master","head_sha":head,"before_sha":"7"*40}

class MaturityTest(unittest.TestCase):
    def test_exact_match_only_candidate_until_attested(self):
        x=classify_push([row()],prior())
        self.assertEqual(len(x["necessary_exact_head_clock_matches"]),1)
        self.assertEqual(x["public_receipt_candidates_if_attested"],0)
        self.assertFalse(x["complete_daily_public_receipt_inventory"])
    def test_attested_mapping_still_not_full_inventory(self):
        x=classify_push([row()],prior(),True)
        self.assertEqual(x["public_receipt_candidates_if_attested"],1)
        self.assertFalse(x["complete_daily_public_receipt_inventory"])
    def test_wrong_time_head(self):
        rs=[row(t="09:01:17",ident="1"),row(t="10:00:00",ident="2"),row(head="1"*40,ident="3")]
        self.assertEqual(classify_push(rs,prior(),True)["public_receipt_candidates_if_attested"],0)
    def test_truncation_wrong_scope_or_fields(self):
        for rows in ([row()]*20,[dict(row(),repo_name="other")],[dict(row(),raw="forbidden")],
                     [dict(row(),ref="other")],[dict(row(),public=False)],[row(),row()]):
            with self.assertRaises(ValueError): classify_push(rows,prior())
    def test_modified_pilot_clock_rejected(self):
        p=prior();p["blocks"][0]["selected"][0]["clock"]=PILOT_DAY+"T08:00:00Z"
        with self.assertRaises(ValueError): classify_push([row()],p,True)
    def test_prior_digest_fail(self):
        with self.assertRaises(ValueError): extend({},b"{}")
    def test_query_scope(self):
        self.assertIn("2025-01-01-9.json.gz",PUSH_SQL)
        self.assertIn("payload.head AS head_sha",PUSH_SQL)
        self.assertNotIn("actor",PUSH_SQL)
        self.assertIn("LIMIT 20",PUSH_SQL)

if __name__=="__main__": unittest.main()
