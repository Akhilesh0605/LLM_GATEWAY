import unittest
from app.cache_verification import arithmetic, verify

class VerificationTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertTrue(verify('2+2','Calculate 2 plus 2'))
        for a,b in [('2+2','2-2'),('10-5','5-10'),('2*(3+4)','2*3+4')]:
            self.assertFalse(verify(a,b))
    def test_constraints(self):
        for a,b in [('What is Python 2?','What is Python 3?'),('Convert 10 km to miles','Convert 10 miles to km'),('Enable logging','Do not enable logging'),('Alice follows Bob','Bob follows Alice')]:
            self.assertFalse(verify(a,b))
    def test_paraphrase(self):
        self.assertTrue(verify('What is an API?','Define API'))
    def test_unsupported(self):
        for q in ['2**100000','f(2)','x+2','2//3']:
            self.assertIsNone(arithmetic(q))
    def test_exact(self):
        self.assertTrue(verify('unsupported x=2','unsupported x=2'))

if __name__=='__main__': unittest.main()
