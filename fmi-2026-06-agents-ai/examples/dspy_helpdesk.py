"""Complete local DSPy classifier + evaluation + optimization demo.

Run: python examples/dspy_helpdesk.py --optimizer bootstrap
MIPROv2 (longer): python examples/dspy_helpdesk.py --optimizer mipro
Quick baseline: python examples/dspy_helpdesk.py --optimizer none
Needs Ollama local model, installed DSPy, no hosted API.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from statistics import mean
import dspy
from agentic_local_lab.config import load_env_file, home

VALID={'high','medium','low'}

class TicketPriority(dspy.Signature):
    """Classify helpdesk ticket urgency. high = broad outage/security incident;
    medium = user-limited or operationally important issue;
    low = cosmetic or routine request. Return one lower-case label only."""
    ticket: str = dspy.InputField(desc='Helpdesk ticket text')
    priority: str = dspy.OutputField(desc='Exactly one of: high, medium, low')

class HelpdeskClassifier(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify=dspy.Predict(TicketPriority)

    def forward(self,ticket: str):
        return self.classify(ticket=ticket)


def data(path: str) -> list[dspy.Example]:
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [dspy.Example(ticket=r['ticket'],priority=r['priority']).with_inputs('ticket') for r in rows]


def norm(value: str) -> str:
    return value.strip().lower().strip(' .!')


def exact_metric(example, pred, trace=None) -> float:
    return float(norm(str(pred.priority)) == norm(str(example.priority)))


def evaluate(program, testset):
    details=[]
    for ex in testset:
        try:
            pred=program(ticket=ex.ticket)
            label=norm(str(pred.priority))
        except Exception as error:
            label=f'<error:{type(error).__name__}>'
        details.append({'ticket':ex.ticket,'gold':ex.priority,'prediction':label,'correct':label==ex.priority})
    return {'accuracy':mean(float(d['correct']) for d in details),'examples':details}


def main():
    load_env_file()
    parser=argparse.ArgumentParser()
    parser.add_argument('--optimizer',choices=['none','bootstrap','mipro'],default='bootstrap')
    parser.add_argument('--output',default=None,help='Output directory')
    args=parser.parse_args()
    url=os.getenv('OLLAMA_URL','http://127.0.0.1:11434')
    model=os.getenv('OLLAMA_MODEL','qwen2.5:3b')
    # DSPy current Ollama adapter; no external API key needed.
    lm=dspy.LM(f'ollama_chat/{model}',api_base=url,api_key='',max_tokens=256,temperature=0)
    dspy.configure(lm=lm)
    train=data('data/helpdesk_train.jsonl')
    test=data('data/helpdesk_test.jsonl')
    student=HelpdeskClassifier()
    baseline=evaluate(student,test)
    print(f'Baseline accuracy: {baseline["accuracy"]:.1%}')
    optimized=student
    if args.optimizer=='bootstrap':
        # Shorter optimizer choice for a GTX 1080; can still require several model calls.
        optimizer=dspy.BootstrapFewShot(metric=exact_metric,max_bootstrapped_demos=2,max_labeled_demos=2,max_rounds=1)
        optimized=optimizer.compile(student,trainset=train)
    elif args.optimizer=='mipro':
        # Resource intensive: same local model proposes and evaluates candidates.
        optimizer=dspy.MIPROv2(metric=exact_metric,auto='light',num_threads=1)
        optimized=optimizer.compile(student,trainset=train,max_bootstrapped_demos=2,max_labeled_demos=2)
    after=evaluate(optimized,test)
    print(f'After {args.optimizer}: {after["accuracy"]:.1%}')
    for row in after['examples']:
        print(f"{'OK' if row['correct'] else 'FAIL':4} gold={row['gold']:<6} pred={row['prediction']:<6} {row['ticket']}")
    dest=Path(args.output or home()/'dspy')
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'metrics.json').write_text(json.dumps({'baseline':baseline,'optimized':after,'optimizer':args.optimizer},indent=2))
    if args.optimizer!='none':
        optimized.save(str(dest/'optimized.json'))
    print('Saved results to', dest)

if __name__=='__main__':
    main()
