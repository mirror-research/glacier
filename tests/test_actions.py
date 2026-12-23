import unittest
from glacier.actions import parse,native_score
class TestActions(unittest.TestCase):
 def test_click(self): self.assertTrue(parse("thoughts: test\nactions:\nCLICK [[500, 600]]")["valid"])
 def test_invalid(self):
  for raw in ["CLICK", "actions: CLICK [[-1, 501]]","actions: OPEN_APP []","actions: WAIT extra"]:
   self.assertFalse(parse(raw)["valid"])
 def test_ground(self):
  r={"operation":"CLICK","gold":"CLICK [[500, 500]]","coordinate":[500,500]}
  self.assertTrue(native_score("actions: CLICK [[600, 500]]",r)["joint_strict"])
  self.assertFalse(native_score("actions: CLICK [[700, 500]]",r)["joint_strict"])
 def test_literal(self):
  r={"operation":"TYPE","gold":"TYPE [example text]"}
  self.assertTrue(native_score("actions: TYPE [example text]",r)["joint_strict"])
  self.assertFalse(native_score("actions: TYPE [example]",r)["joint_strict"])
