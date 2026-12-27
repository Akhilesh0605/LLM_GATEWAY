import unittest

from app.cache_verification_v3 import verify


class VerifierV3Tests(unittest.TestCase):
    def test_protected_spelling(self):
        for a, b in [
            ('What does PATH contain?', 'What does path contain?'),
            ('What does make -C do?', 'What does make -c do?'),
            ('Explain MB.', 'Explain Mb.'),
            ('What is the User_ID field?', 'What is the user_id field?'),
            ('Explain Result::Ok.', 'Explain Result::ok.'),
            ('Show the token x+y.', 'Show the token x-y.'),
            ('Shorten this text: Keep API.', 'Shorten this text: Keep Api.'),
        ]:
            with self.subTest(a=a, b=b):
                self.assertFalse(verify(a, b))

    def test_prose_and_typed_paraphrases(self):
        for a, b in [
            ('What causes rain?', 'what causes rain?'),
            ('What is an API?', 'define API'),
            ('How can I make text bold in Markdown?', 'How do I bold text in Markdown?'),
            ('Exclude archived rows from the report.', 'Leave archived rows out of the report.'),
            ('Which is larger, Mars or Mercury?', 'Which is larger, Mercury or Mars?'),
            ('2+2', 'Calculate 2 plus 2'),
        ]:
            with self.subTest(a=a, b=b):
                self.assertTrue(verify(a, b))

    def test_constraints(self):
        for a, b in [
            ('Copy from staging to production.', 'Copy from production to staging.'),
            ('Explain deadlocks.', 'Do not explain deadlocks.'),
            ('Exclude archived rows from the report.', 'Exclude report from the archived rows.'),
            ('Which is larger, Mars or Mercury?', 'Which is smaller, Mercury or Mars?'),
            ('Convert 5 m to cm.', 'Convert 5 cm to m.'),
            ('Explain Python 3.10.', 'Explain Python 3.11.'),
        ]:
            with self.subTest(a=a, b=b):
                self.assertFalse(verify(a, b))


if __name__ == '__main__':
    unittest.main()
