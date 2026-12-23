# Tiny snippet only: the full DSPy demo is examples/dspy_helpdesk.py
import dspy
class Priority(dspy.Signature):
    ticket: str = dspy.InputField()
    priority: str = dspy.OutputField(desc='high, medium or low')
