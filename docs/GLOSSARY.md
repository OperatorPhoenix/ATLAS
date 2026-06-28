# Glossary — the program's terms in plain English

This is the on-ramp. It assumes you know nothing about this program's jargon and explains the
handful of words you'll keep running into, in ordinary language. Each entry is a couple of plain
sentences plus a one-line "why it matters." It is deliberately informal — for the formal,
canon-fluent definitions (charts, cones, the certificate law, the native syntax), see
**`../theory/THE_EXACT_READ.md`**.

---

### the fan (the signed fan)

A neural network's output is built up by adding together many small pushes — one from each piece of
the model (each attention head, each chunk of an MLP, and so on). The **fan** is the exact breakdown
of the output into those individual pushes, each with a sign: a *positive* push is a "writer" (it
votes for the answer), a *negative* push is a "suppressor" (it votes against). The point is that the
pushes add back up to the model's actual output *exactly* — nothing is left over and nothing is
estimated.

*Why it matters:* the fan is how the program locates which parts of a model do what — by reading the
pieces' signed contributions directly, instead of deleting pieces and guessing from the damage.

### gate

A built-in self-check that a reading has to pass before anyone is allowed to trust it. The instrument
ships with a suite of these (run with `--self-test`); each one re-derives a number a second,
independent way and refuses to continue if the two don't match to machine precision. The motto is
**"gates catch facts"** — if a claim is wrong, a gate is supposed to trip before the claim is banked.

*Why it matters:* it's the difference between "the code printed a number" and "the number is checked."
A result that hasn't passed its gate isn't a result yet.

### native read

Computing a quantity **exactly, straight from the model's weights** — re-doing the math the network
itself does, so the answer is the real answer and not an estimate. This is the program's only accepted
way of reading a model. It stands in contrast to the standard field techniques (deleting a component
and watching what breaks, or training a little probe to guess what a layer "represents"), which only
*approximate* the answer.

*Why it matters:* an approximation can be wrong and you'd never know; a native read is exact by
construction, so it can be checked against the model itself. Native reads are the only currency here.

### shadow

A collapsed or approximate number that *looks* like an answer but has thrown away the structure that
made it meaningful. Typically it's a single summary statistic standing in for a thing that actually
has many parts and directions. The classic mistake is taking a shadow for the read: you get a tidy
number, but it can't tell a "writer" from a "suppressor," or one carrier from a redundant backup,
because the collapsing erased exactly that.

*Why it matters:* shadows are the trap this program is built to avoid. The fix is always the same —
go back and read the full fan instead of the shadow.

### grain

The level of detail at which an "exact" claim is actually closed. The same model can be read exactly
at the level of whole components, or more finely at the level of individual neurons, or at the level
of how information is routed between layers. "Exact" is never an absolute — it always names a grain.
A claim can be perfectly exact at the component grain while a finer neuron-grain reading is still
owed.

*Why it matters:* it keeps everyone honest. Saying "exact" without saying *at what grain* hides
whether there's a finer question still open.

### residual closure (residual → 0)

After you add up every contribution the program has named, you check what's left over (the
"residual"). If the named pieces are the complete story, the leftover is **zero** — not "small," but
zero by the way the decomposition is constructed. That closing-to-zero *is itself the proof* that the
breakdown is complete; there's no separate experiment needed to confirm it.

*Why it matters:* it's how the program knows it hasn't missed anything. A non-zero residual is a
to-do list — it means there's a contributor you haven't accounted for yet.

### planted ground truth

A small model the program **builds on purpose**, with a known answer key — you decide in advance what
algorithm it computes and how. You then point an instrument at it and check that the instrument
recovers the answer you already know. Only after an instrument passes on these built-to-spec models is
it trusted on a real model whose inner workings are *not* known in advance (like GPT-2).

*Why it matters:* it's how a reading tool earns trust. If a tool can't recover the truth on a model
where the truth is written down, its readings of an unknown model mean nothing.

---

**For the formal definitions** — the geometric objects (chart, cone, fan, atlas), the native syntax
(letter, word, grammar, route), and the certificate law — see **`../theory/THE_EXACT_READ.md`**.
