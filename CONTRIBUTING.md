# Contributor guidelines

Thanks for your interest in contributing to ABCMB!  These guidelines are intended to help the process go smoothly.

# Contents<!-- omit from toc -->

- [The intended life-cycle of a contribution](#the-intended-life-cycle-of-a-contribution)
- [Philosophy and priorities of ABCMB](#philosophy-and-priorities-of-abcmb)
- [Docstring style](#docstring-style)
- [AI-assisted development](#ai-assisted-development)
</center>


# The intended life-cycle of a contribution
It's best if contributions start as issues.  This way we can discuss whether it's something we're looking to include 
with ABCMB before you go through all the trouble of prepping a PR.  An issue itself is a contribution--just bringing
something to our attention or requesting a feature is welcome!

If after discussion we decide the proposed change is something we'd like to include in ABCMB, we'll ask you to open
up a PR.  We have no formal timelines or deadlines in general, though if we want something included very quickly (e.g. 
a high-priority bug, or a fix with a potential for a big speedup), we'll let you know, or we may offer to put the PR
together ourselves.  

When you're putting a PR together, we'd very much appreciate it if you can break it down into modular chunks for review. 
At the time of this writing, every single line proposed to ABCMB is verified by a human, and so anything you can do to
assist that process will be appreciated.  If this means a couple of stacked PRs instead of one big PR, all the better;
every discrete feature or fix belongs in its own PR.

Once you mark the PR ready for review, request a review from Cara (cgiovanetti) and/or Tony (TonyZhou729).  We'll take
a look as soon as we can, and there may be some back-and-forth at this stage.  We may also commit changes we want to 
see directly to your PR; we'll probably ask you to give it another look if we change anything major.

When everything looks good to everyone, we'll merge it in!  We may hold some PRs for certain ABCMB releases, depending
on their contents, though we have no strict schedule we are following at the moment.


# Philosophy and priorities of ABCMB
ABCMB was written to fill a few gaps in existing Einstein-Boltzmann solvers:
1. We wanted something differentiable
2. We wanted something extensible
3. We wanted something analysis-ready

Any changes made to ABCMB should respect these principles.  Extensibility is usually the hardest to respect, because it
requires you first consider a wide range of physical scenarios and understand how your change might impact the calculation
well outside the bounds of LCDM.  Our extensibility strategy--being able to define fluids in modules outside the code, and
pass them in at initialization--is also quite precious to us, and so we're going to be resistant to any changes that 
threaten it (and we're very excited for contributions that can make ABCMB even more extensible!).

Performance is also very important to us: if you're proposing changes, you should provide a few performance benchmarks 
like compile/warm run time, compile/warm time for a forward jvp, and peak memory.  If your changes touch the batched path you should also demonstrate how your changes scale.  Let us know what hardware you ran on, and provide a comparison with the current ABCMB main branch.  We're much more concerned with our GPU warm run times than anything else, and we are very eager for contributions that can help us with this!  However, we don't like to sacrifice accuracy for speed (see point 3 above), except in very limited circumstances (e.g., ABCMB uses the Limber approximation down to low ell, which introduces error against other theory reference codes, but at multipoles that are cosmic-variance dominated).

ABCMB is meant to be accessible to physicists of various familiarity with python and JAX.  This is somewhat less important these days since many people are delegating software-related tasks to LLMs, but we feel strongly that our code should be human-readable and interpretable without LLM assistance.  For the parts that are exposed to the user--like the `Fluid` modules, `main.py`, and the output tables--this is especially true, and these should stay as simple and accessible as possible to someone who has no formal computer science training (many physicists, including one of the ABCMB authors, are entirely self-taught!).

The following items are NOT priorities for ABCMB:
1. Whitespace and PEP-8 compliance.  Mostly laziness on our part, but don't go crazy with your whitespace, since we won't
be checking as long as we can more or less read it.
2. CPU support.  We may eventually be more focused on CPU development, but if your change sacrifices CPU performance 
(which isn't a check we even really require or suggest), we're still happy to merge it in.

# Docstring style
We insist on complete docstrings for every function, even "private" methods.  They should include a short description of
what the function does, followed by Parameters, followed by Returns.  Some functions also have Notes; usually this is
where we put our attributions, or any special instructions or interactions with other functions.  Please feel free to
leave an attribution to yourself in the Notes of any function you write!

Each of these headings must be formatted as 
```python
"""
Parameters:
-----------
param1 : dtype
  A short description of param1, with units for physical quantities.
param2 : dtype, Optional
  Another description, with a Default value indicated if it's optional.
...

Returns:
--------
dtype
  A description of the output.

Notes:
------
Contributed by you!
"""
```
Note those pesky colons at the end of each header.  They're not standard, one of these days they'll be scrubbed from 
ABCMB, but for now they are mandatory :)

There are similar guidelines for objects.  Check out the ABCMB source for more examples of how we like our docstrings.


# AI-assisted development
ABCMB v0.1 was nearly entirely human-written; LLMs were only really very good for syntax checks during most of ABCMB's 
development, and we also had an LLM write many of our original docstrings.  Since then, the landscape of programming
has changed a lot!  We're still figuring out how best to meet the moment with our development strategy.

Generally, _we should not have to spend more time reviewing your code than you spent writing it_.  We use LLMs ourselves
to develop now, but we review and justify every single line that makes it into our code.  For certain utilities we are 
happier to gloss over the details (invoking the time-tested truth, "if it works, it works"), but we are very much _not_ 
satisfied with that level of involvement for anything touching the physics or output of the code.  

To give some examples, we review things like changes to solvers, new approximations, or corrections or reorganization of calculations, with great scrutiny, at the level of the code (in other words, we are not happy to just run a few output checks).  This stubborn attitude has caught a great many bugs, flaws, or areas for improvement so far in proposed changes to ABCMB, and we hope you will treat your proposed changes with a similar amount of care! By contrast, changes to utilities for things like batching, sharding, or chunking will not receive the same level of detailed attention.  Performance benchmarks are usually a sufficient check, though we will still conduct a human review and ask for clarification or changes if it's not clear what's going on, and we prefer these changes to be as parsimonious as possible.

We also ask that you please summarize, in your own words, the changes you are proposing when you open a PR.  The PR can 
contain LLM-generated text if it's helpful, but it should at least start with a summary that you wrote yourself.
