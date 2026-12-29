"""Synthetic necessary-provenance checks; no target data or forecasts."""
from dataclasses import replace
import unittest

from .operational import (
    DAY_MS, LEAD_MS, TARGET_START, ReleaseFacts, Version,
    alias_values, check_release,
)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.start = TARGET_START
        self.deadline = self.start - LEAD_MS
        self.origin = self.start - 61 * DAY_MS
        self.release = Version('us', 'oaf', 'mock1', 'UPDATE',
                               self.deadline - LEAD_MS, self.deadline,
                               self.deadline, 'a' * 64)
        self.facts = ReleaseFacts(
            ('mock1', 'mockalias'), self.release, self.origin,
            self.origin + 60*DAY_MS, self.origin + 60*DAY_MS,
            self.start, self.start + 30*DAY_MS,
            'b'*64, 'c'*64, 'd'*64,
        )
        self.prior = frozenset({'prior1'})

    def screen(self, facts=None, history=None, prior=None, **overrides):
        facts = facts if facts is not None else self.facts
        history = history if history is not None else (facts.release,)
        prior = prior if prior is not None else self.prior
        opts = dict(prior_provenance_complete=True,
                    history_provenance_complete=True)
        opts.update(overrides)
        return check_release(facts, history, prior, **opts)

    def test_exact_boundary_is_structure_only(self):
        self.assertEqual(self.screen(), 'necessary_original_clock_structure_pass_only')

    def test_public_receipt_is_required_even_with_index(self):
        release = replace(self.release, public_receipt_ms=None,
                          publication_receipt_sha256=None)
        self.assertEqual(self.screen(replace(self.facts, release=release)),
                         'unproved_index_and_public_receipt_by_deadline')

    def test_late_by_one_millisecond(self):
        for key in ('public_receipt_ms', 'index_ms'):
            release = replace(self.release, **{key: self.deadline + 1})
            self.assertEqual(self.screen(replace(self.facts, release=release)),
                             'unproved_index_and_public_receipt_by_deadline')

    def test_impossible_receipt(self):
        release = replace(self.release, public_receipt_ms=self.release.update_ms - 1)
        self.assertEqual(self.screen(replace(self.facts, release=release)),
                         'unproved_index_and_public_receipt_by_deadline')

    def test_incomplete_prior_or_history(self):
        self.assertEqual(self.screen(prior_provenance_complete=False),
                         'missing_complete_prior_provenance')
        self.assertEqual(self.screen(history_provenance_complete=False),
                         'missing_complete_version_history')
        self.assertEqual(self.screen(prior=frozenset()),
                         'missing_complete_prior_provenance')

    def test_reservation_alias_intersection(self):
        self.assertEqual(self.screen(prior=frozenset({'mockalias'})),
                         'prior_alias_reserved')

    def test_duplicate_alias_and_version(self):
        self.assertEqual(self.screen(replace(self.facts, aliases=('mock1', 'mock1'))),
                         'malformed_release_aliases')
        self.assertEqual(self.screen(history=(self.release, self.release)),
                         'missing_or_duplicate_release_in_history')

    def test_known_revision_available_at_deadline(self):
        for status in ('DELETE', 'UPDATE'):
            later = replace(self.release, update_ms=self.release.update_ms + 1,
                            status=status, publication_receipt_sha256='e'*64)
            self.assertEqual(self.screen(history=(self.release, later)),
                             'superseded_or_deleted_by_deadline')

    def test_later_version_after_cutoff_does_not_retroactively_remove(self):
        later = replace(self.release, update_ms=self.deadline+1, index_ms=None,
                        public_receipt_ms=None, publication_receipt_sha256=None,
                        status='DELETE')
        self.assertEqual(self.screen(history=(self.release, later)),
                         'necessary_original_clock_structure_pass_only')

    def test_impossible_later_version_does_not_bypass_clock_check(self):
        later = replace(self.release, update_ms=self.deadline+1,
                        index_ms=self.deadline, public_receipt_ms=None,
                        publication_receipt_sha256=None, status='DELETE')
        self.assertEqual(self.screen(history=(self.release, later)),
                         'ambiguous_later_version_at_deadline')
        later = replace(later, index_ms=None, public_receipt_ms=self.deadline,
                        publication_receipt_sha256='e'*64)
        self.assertEqual(self.screen(history=(self.release, later)),
                         'ambiguous_later_version_at_deadline')

    def test_missing_later_archival_proof_is_ambiguous(self):
        later = replace(self.release, update_ms=self.release.update_ms+1,
                        public_receipt_ms=None, publication_receipt_sha256=None)
        self.assertEqual(self.screen(history=(self.release, later)),
                         'ambiguous_later_version_at_deadline')

    def test_original_period_history_creation_and_hashes(self):
        self.assertEqual(self.screen(replace(self.facts, end_ms=self.facts.end_ms+1)),
                         'original_window_mismatch')
        self.assertEqual(self.screen(replace(self.facts, catalog_end_ms=self.facts.catalog_end_ms-1)),
                         'original_history_cutoff_or_chronology')
        self.assertEqual(self.screen(replace(self.facts, creation_ms=self.facts.creation_ms+1)),
                         'not_integer_day_creation_age')
        self.assertEqual(self.screen(replace(self.facts, technical_sha256=self.facts.forecast_sha256)),
                         'nonseparate_content_hashes')

    def test_prior_alias_encodings(self):
        self.assertEqual(alias_values({'aliases': 'abc|def', 'ms_id': 'xyz',
                                       'all_ids': '["abc","ghi"]'}),
                         {'abc', 'def', 'xyz', 'ghi'})
        with self.assertRaises(ValueError):
            alias_values({'all_ids': '{"abc":"def"}'})


if __name__ == '__main__':
    unittest.main()
