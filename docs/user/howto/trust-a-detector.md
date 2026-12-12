# Decide how far to trust a detector

A detector is only as good as the examples it learned from. Point it at
pictures unlike any of them and it still gives an answer for every one; it
just has nothing to base it on. The result pane in Tune answers two
questions before you rely on it: how right its line is on *this* collection,
measured on pictures you answered yourself, and how often it is calling
pictures it has never seen the like of, so you know which calls to check by
hand.

This page picks up where [Step by step: your first search](../USER_GUIDE.md#step-by-step-your-first-search)
ends: the `Yellow Smileys` detector, trained on `drawings`, has just been run
over `drawings-new` with **Tune**. It is at its most useful for a detector
someone *else* trained, since you don't know what that one has seen. The red
numbers in each screenshot show where to click, in order.

## Step 1: Test the line

Tune opens on its **Autopilot** tab, which shows you pictures picked at random
from either side of the line, a round of five at a time. Answer each with
**Good** <picture><source media="(prefers-color-scheme: dark)" srcset="../assets/icon-good.dark.webp" /><img src="../assets/icon-good.light.webp" alt="The Good vote button" height="24" /></picture> or **Bad** <picture><source media="(prefers-color-scheme: dark)" srcset="../assets/icon-bad.dark.webp" /><img src="../assets/icon-bad.light.webp" alt="The Bad vote button" height="24" /></picture> (or `→` / `←`) until the
phases on the left read **Done!**: first **Check the matches** (pictures
above the line), then **Check the misses** (below it). A few dozen answers
is usual. The ranges on the right narrow as you go.

## Step 2: Read the two trust checks

With the verdict up, two checks in the result pane on the right say how far
the result carries:

1. **Compare against**: the dataset the detector was trained on
   (`drawings` here). VTSearch picks the loaded dataset that holds most of
   the detector's labelled examples; pick another if that is the wrong one.
2. **Training-domain overlap** says how much of *this* dataset looks unlike
   the one you picked: here "**3%** of this dataset looks atypical vs
   **drawings** — largely in-domain".
3. **Evidence coverage** says how much of the dataset sits farther from the
   detector's labelled examples than 95% of the dataset it was trained on
   does: "**1%** of this dataset sits farther from the detector's examples
   than 95% of **drawings** — as well covered as its training data". About
   5% is what the training data itself reads, so 1% means the detector
   knows these pictures at least as well as the ones it learned from. When the
   detector has no record of its training data to measure against (see
   below), the chip shows the share of the dataset in an evidence vacuum,
   "no verdict until you run Tune on the dataset the detector was trained
   on".

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/trust-stats.dark.webp" />
  <img src="../assets/trust-stats.light.webp" alt="Step 2: in the result pane, (1) Compare against the training dataset, (2) the share of this dataset that looks unlike it, (3) the share sitting farther from the detector's examples than its training data does" width="400" />
</picture>

The two checks answer the same question from different ends:

- **Training-domain overlap** compares the *pictures*. It needs the training
  dataset loaded, and it only lists datasets set up with the same embedder as
  this one; if there are none, the section is not shown. A large share means
  the detector is being asked about a different kind of picture from the
  ones it was trained on (domain shift).
- **Evidence coverage** compares the *detector's own examples* with this
  dataset. Its yardstick is how far the training data sat from those
  examples, which the detector records on the dataset it was trained on:
  as you train it there, shortly after your last answer, and whenever you
  run **Tune** there. So it works afterwards on this VTSearch even when the
  training data isn't loaded. A share well above 5% means many calls are
  guesses. Each answer changes the examples, so the yardstick is measured
  again as the list re-sorts. Until a detector has three Good and four Bad
  answers, training it records none, since Tune then scores it another
  way; run **Tune** on the training data for a verdict.

  The yardstick does not travel with exported labels. When you
  [move a detector to another VTSearch](move-a-detector.md), the file
  says only which pictures were marked Good or Bad, so the other end can
  rebuild the detector with any embedder; a distance measured in one
  embedder means nothing in another. The detector made from that file
  records its own yardstick the first time you run **Tune** there on the
  dataset holding most of its examples. That dataset then stands in for
  its training data, so the verdict is only as good as its likeness to
  the data the detector was first trained on.

The first check also runs earlier, on its own: the moment you pick a detector
and a dataset, before you test anything. When its verdict is *likely domain
shift*, a warning says so ("**31%** of this dataset looks atypical vs
**drawings**: likely domain shift"), and its **Tune it** button opens this
pane. It warns once for each detector and dataset, and never on **Train**:
the labels you add there are the examples from this dataset that the detector
is missing, so opening Train takes down a warning already up for that pair.

**Find** and **AutoFind** run the same check for every detector they run,
since that is where you lean on the detector's calls without checking them.
The **Find Results** dialog shows the warning under its summary, an AutoFind's
finished notice turns to a warning naming the detector, and the results it
exports carry the figure: the email exporter prints it under each detector
and adds "(domain warning)" to the subject.

The dataset the detector learned from need not be loaded. Once you have
trained or tuned the detector there, it remembers that dataset, and the check
reads it from disk when it is not loaded, so a run after a restart, or an
AutoFind on a dataset you just imported, still warns.

The verdict after each figure (*largely in-domain* or *likely domain shift*;
*as well covered as its training data* or *often calling without support*) is
VTSearch's reading of it. The line under each gives the numbers behind it.

## Step 3: Read what the picks said

Above the trust checks, the result reads the picks:

- **Right**: of the pictures the line keeps, the likely share that are
  matches, as a range; the picks above the line measured it.
- **Found**: of all the matches in the collection, the share the line keeps,
  in words; the picks below the line measured it, read against the
  detector's own estimate of what the deepest part of the list holds.
- **Balance (F-beta)**: the two weighed the way your Threshold weighs them.
- **Your checks** sets the detector's calls against your answers: matches you
  both agree on, wrong matches you took out, matches the detector missed and
  you rescued, and the agreement rate over the whole collection.

The ranges come from the random picks alone, never from the pictures the
detector chose to show you, which is what makes them honest about the
collection as a whole.

## Step 4: Act on it

- **Both shares small, the ranges high**: trust the unchecked calls. **Move
  to AutoFind** puts the detector on your AutoFind list, to ship its matches
  from every dataset like this one; or send these matches on
  ([Send your matches somewhere](export-matches.md)).
- **A range too low for what you will do with the matches**: **Lean the
  Threshold** shows what each balance would ship on this collection, from the
  same picks; pick one, and test again.
- **A large share atypical, or in an evidence vacuum**: the detector needs
  examples from this kind of picture. **Add Corrections and retrain** hands it
  the picks you disagreed with, and the pictures you check by hand on the
  **Review** tab; then run Tune again
  ([Check and correct a detector's calls](check-and-correct.md)). That
  teaches it more than moving the Threshold would.

Whichever you pick, the verdict stays with the detector: its **Stats** list it
under *Tested on*, and the Dashboard's AutoFind tab shows the latest under its
name, marked *out of date* once it is retrained. Test the same collection again
later, with nothing retrained, and the test resumes from the picks you already
took.

There is no way to list just the flagged pictures: the figures are a count,
not a selection. The pictures nearest the detector's line are the ones to
check first.

## Where next

- [Catch the borderline matches](borderline-matches.md): the precision chart
  in the same pane.
- [How far to trust the score](../USER_GUIDE.md#how-far-to-trust-the-score),
  in the user guide.
