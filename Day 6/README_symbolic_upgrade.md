# GlassBox symbolic extension for the uploaded pure-Python Transformer

This bundle modifies the actual `transformer (2).py` upload. It does not replace
it with a Hugging Face model or the earlier A100 notebook. The updated single file
is `transformer_symbolic.py`; it retains the original model and CLI and adds a
research-oriented neuro-symbolic layer. Python 3.10+; no third-party packages.

**The original is a CPU, Python-list reference implementation. This extension
is also CPU-only. Selecting an A100 runtime does not move these operations to
CUDA. No pretrained weights or tokenizer are downloaded.**

## Run

```bash
python transformer_symbolic.py selftest
python -m unittest -v test_symbolic
python transformer_symbolic.py logic-demo --json-out proof.json
python transformer_symbolic.py logic-verify \
  --program examples/membership.logic --certificate proof.json
python transformer_symbolic.py logic-solve \
  --program examples/reachability.logic --query 'path(a,d)' --json-out result.json
python transformer_symbolic.py logic-train-demo \
  --steps 40 --save symbolic_weights.json --json-out training.json
python example_usage.py
```

`logic-demo --json-out` writes a standalone certificate accepted by
`logic-verify`. `logic-solve --json-out` writes an answer/execution wrapper with
optional `positive_proof` and `negative_proof` certificates inside it. Extract the
relevant nested certificate before passing it to `logic-verify`.

All original `demo`, `train`, `generate`, `inspect`, `selftest`, and `benchmark`
commands remain available. Original checkpoint loading uses pickle: load only
trusted original checkpoints. The new `NeuroSymbolicModel.save/load` format is
JSON with name, shape and finiteness checks. It saves **inference weights only**,
not optimizer/scheduler/data-loader state. JSON avoids pickle code execution,
but do not treat untrusted, arbitrarily large configurations as resource-safe.

## What is actually implemented

### 1. Finite, function-free signed Horn logic

* Explicit atoms, substitutions, safe/range-restricted rules, and arity checks.
* Indexed joins, with smaller relations matched first.
* Semi-naive fixed-point evaluation: each derivation round is anchored by at
  least one newly derived fact, instead of recomputing all-old joins.
* Ground empty-body rules, repeated variables and recursive relations.
* Explicit limits on facts, rounds, join attempts and candidate-frontier size.
* Four evidence labels: `entailed`, `refuted`, `both`, and `unknown`, plus a
  separate `complete` flag and stop reason.

Example:

```text
member(unit7).
r1: registered(?x) :- member(?x).
r2: recorded(?x) :- registered(?x).
```

Terms beginning with `?` are variables. All other supported terms are opaque
constant symbols; numbers have no arithmetic meaning. Predicates are arity-checked,
not a full typed ontology. One fact or named rule per line; `#` comments and a
final period are supported. Parsing never uses `eval`.

`~p(a)` is an explicitly negative fact. It is NOT `not p(a)` and NOT default
negation. Contradictory evidence does not trigger explosion. There is no automatic
contraposition, equality, built-in arithmetic, existential quantification,
function term, aggregation or negation-as-failure.

`unknown` means neither signed atom has been derived. With `complete=false`,
even the closure is unfinished. A bounded search failure is not a disproof.
An `entailed` evidence label with incomplete closure does not exclude the later
discovery of negative evidence. Input facts and rules are assumptions, not
verified observations about reality.

### 2. Proof-carrying deductions and counterfactuals

Each accepted derived fact has a rule name, substitution and parent references.
The engine extracts a compact dependency DAG. A separate replay routine checks
each step against the caller-provided program, without using neural scores or
rerunning the forward-search algorithm.

Certificates include a hash of the canonical program. A changed assumption or
rule invalidates the old certificate. The hash binds a revision; it is not a
cryptographic signature or evidence that the input source is trustworthy.

`program.without_fact(...)` constructs a new program. Rebuild the engine and
rederive the closure; do not retain stale descendants. This conservative full
recomputation is NOT an incremental truth-maintenance algorithm. One derivation
is stored per established fact, not every possible proof or a minimal explanation.

### 3. Reduced ordered BDDs and exact weighted model counting

`BooleanTheory` accepts named Boolean variables and clauses in CNF. Literals
are signed, 1-based integer indices: `(-1, 2)` means `not x1 or x2`.
`compile()` builds a reduced ordered binary decision diagram (ROBDD) with
memoized Shannon expansion and a unique-node table.

A single compiled diagram supports:

* Weighted model counting under an explicitly factorized Bernoulli prior.
* Log-domain semantic loss and manual reverse-mode derivatives.
* Conditional Boolean marginals.
* Maximum-probability satisfying assignments, including variables skipped by
  reduced BDD edges.
* Countermodels to a named Boolean claim.

For logits z and p = sigmoid(z), the objective is:

```text
L_sem = -log sum_{x satisfies Phi} product_i p_i**x_i * (1-p_i)**(1-x_i)
dL_sem/dz_i = p_i - E[x_i | Phi]
```

This counts satisfying assignments once, rather than summing overlapping proof
probabilities as though they were independent. Log-domain evaluation avoids
underflow in the loss and gradient; the separately reported probability may still
underflow to zero for very unlikely events. Exactness here is relative to the
finite Boolean semantics and floating-point arithmetic.

BDD compilation is exponential in the worst case. The reference implementation
caps named variables at 128 and enforces node/state budgets. Large CNFs should
use a specialized compiled backend. Budget exhaustion is an error, never an
UNSAT answer. An actually unsatisfiable theory raises `UnsatisfiableConstraints`
for training instead of pretending a finite loss can repair its axioms.

`BooleanTheory.from_program` performs bounded active-domain grounding. Explicitly
negative atoms become separate Boolean evidence variables. Optional consistency
clauses prevent both signs from being true; they do not add excluded-middle or
closed-world assumptions.

**Crucial semantic distinction:** Horn implication constraints are not a
least-model encoding. For `p -> q` and `q -> p` without input facts, the exact
Datalog engine derives neither, but Boolean satisfying assignments include both
false and both true. Boolean marginals and MAP assignments must never be reported
as proof probabilities or established deductions.

Also, implication constraints alone can be satisfied vacuously by turning off
a premise. Ground-truth atom supervision or explicit input constraints are needed
when the premise must remain true. The demo deliberately exposes this behavior.

### 4. An actual trainable symbolic interface

`NeuroSymbolicModel` attaches a named predicate head to the final input token's
normalized hidden vector. Its `loss_backward` can combine:

```text
LM cross entropy + predicate-label BCE + semantic loss + original auxiliary losses
```

The semantic gradient flows through the head into the supplied Transformer's
attention, feed-forward blocks, normalization and token embeddings. It is not a
post-hoc explanation, an inference-only prompt, or a detached solver score.

Only two local changes are made to the original neural calculation:

1. Cache the final normalized hidden states in `ModernTransformer.forward`.
2. Allow `ModernTransformer.backward(..., g_hidden=...)` to add gradients at that
   interface before propagating through the existing manual backward pass.

Without an additional hidden gradient, original behavior is preserved. Existing
MoE/DSA auxiliary gradient behavior is retained. The wrapper rejects overwritten
manual-backprop caches and repeated backward calls without a fresh forward.
Do not interleave inference calls on the same model between forward and backward.

The head's named probabilities are **learned proposals**; they are never silently
inserted as facts. A named head makes its outputs inspectable, not every latent
neuron inside the Transformer mechanistically interpretable. Atom names/order
must match the Boolean theory exactly. The demonstration has a fixed predicate
vocabulary, not general open-vocabulary language-to-logic formalization.

The supplied 40-step example optimizes two token-level toy examples. It is a
pipeline test, not an accuracy or generalization benchmark. `example_usage.py`
shows joint LM and logic objectives and a separate proof-policy call.

### 5. Neural-guided, constrained proof actions

`TransformerProofPolicy` shows the goal, full known state, rules and applicable
inference candidates to the supplied Transformer. A prefix trie restricts the
output to one candidate index. `constrained_generate` supports any finite,
prefix-free whitelist, uses the original KV cache, and refuses oversized inputs
or lossy character tokenization instead of silently dropping symbolic content.

`guided_prove` applies the selected action only through the exact checking kernel.
There is no hidden fallback from an invalid neural answer to a successful oracle
answer. It reports `proved`, `not_derived`, `incomplete` or `rejected`.

Here “action” means a symbolic rule application. This release is not a browser,
filesystem, robotics or external-tool agent. The demonstration proof policy uses
random weights. Validity comes from the action constraint/checker; random legal
selection does not establish learned reasoning ability or efficient proof search.

The candidate enumeration is symbolic and can itself be expensive. This is a
bounded, forward-guided prototype, not MCTS, a full AlphaGeometry reproduction,
a SAT/SMT portfolio solver, or an unrestricted first-order theorem prover.

## Reproducible validation included

`tests_output.txt` records **48 new unittest methods passing**. The suite includes:

* 100 seeded random Boolean-theory comparisons against exhaustive enumeration,
  including weighted counts, MAP assignments, marginals and finite-difference
  gradients.
* 80 seeded signed ground-program comparisons against a naive fixpoint oracle.
* 30 seeded relational reachability comparisons against a separate closure oracle.
* Certificate tampering, untrusted axioms, future/cyclic parents, retractions,
  contradictory evidence, parser rejection and explicit resource-limit behavior.
* Integrated finite-difference checks for both GQA and MLA models, plus a
  semantic-loss-only check that the gradient reaches the input embeddings.
* Actual neural constrained decoding, invalid-policy rejection, tokenizer-loss
  rejection, and JSON weight roundtrip/shape checks.

`original_regression_output.txt` records all **8 original self-tests passing**,
including causality, cache equivalence, and original finite-difference checks.
These are tested properties, not a formal proof of implementation correctness.

`toy_training_metrics.json` and `toy_training_output.txt` record a 40-update
optimization check with seed 7: mean joint training loss decreased from about
0.898875 to 0.001794. This is training loss on TWO examples, with no held-out
performance claim. The small toy weights are included for inspection, not as a
useful language or reasoning model.

## Next research experiments

Keep the backbone, training data and total compute fixed and compare direct
answers, predicate supervision only, supervision plus semantic loss, and the
checked proof-action path. Evaluate formalization accuracy, proof completion,
invalid proposals, abstention, inference cost and unseen rule structures
separately. A legal-action mask can make accepted actions valid even with a weak
policy; report that distinction rather than crediting correctness entirely to
the learned model.

For A100-scale experiments or OLMo adaptation, port the neural side to a tensor
framework while retaining these bounded executors and proof formats. This file
does not load OLMo, convert its weights, or turn a CPU implementation into a GPU
training stack.

## Research grounding and scope of claims

These are established algorithms combined into a research prototype. “Modern
neuro-symbolic” does not mean every component was invented recently, and this
bundle makes no state-of-the-art or benchmark-leading claim.

1. Xu et al., *A Semantic Loss Function for Deep Learning with Symbolic
   Knowledge*, ICML 2018. The implemented Boolean objective follows this line of
   work; this is a small ROBDD/manual-gradient implementation, not its full code.
   https://proceedings.mlr.press/v80/xu18h.html
2. Bryant, *Graph-Based Algorithms for Boolean Function Manipulation*, 1986.
   ROBDDs are a classical foundation for the Boolean compilation here.
   https://www.cs.cmu.edu/~bryant/pubs.html
3. Souffle documentation: semi-naive evaluation and provenance.
   https://souffle-lang.org/synthesis
   https://souffle-lang.github.io/provenance
4. Scallop, NeurIPS 2021 / PLDI 2023: differentiable logic and provenance are
   relevant research context. This extension does NOT implement Scallop's
   top-k-proof provenance or claim its guarantees or performance.
   https://arxiv.org/abs/2304.04812
5. Scholak et al., *PICARD*, EMNLP 2021: relevant constrained-decoding precedent.
   The finite trie here is not a PICARD parser or a SQL grammar implementation.
   https://aclanthology.org/2021.emnlp-main.779/
6. Chervonyi et al., *Gold-medalist Performance in Solving Olympiad Geometry
   with AlphaGeometry2*, JMLR 2025: relevant neural-guided symbolic-search
   context, not a reproduced system or an accuracy comparison.
   https://www.jmlr.org/beta/papers/v26/25-1654.html

Original source supplied by the user; its existing comments and attribution are
preserved. No license for the original upload is invented by this bundle.
