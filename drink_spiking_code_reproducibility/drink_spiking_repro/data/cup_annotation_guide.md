# Annotation guide: `cup` (v1)

**Label every individually visible drinking vessel** with one tight box. Consistency matters more than any single rule, so when you hit a new edge case, decide once and add it here.

## What counts as `cup`
- Glasses of any shape: pint, highball, rocks/tumbler, wine/stemmed, cocktail/coupe/martini, shot, champagne flute.
- Cups and mugs, including paper and plastic cups.
- Empty, full or half-full; on a table, on the bar, in a hand, at someone's mouth.

## What does not (v1)
- Bottles, cans, jugs, pitchers, shakers, decanters. (Add a `bottle` class later if you need pouring-tool detection; the plan's M4 module will.)
- Glasses in printed posters, screens or obvious mirror reflections.
- Eyeglasses / sunglasses.

## Box rules
1. Box the **whole vessel**: rim to base, including stem and foot. Include foam and garnish that sits on the rim, but not straws sticking far out.
2. **Partially occluded** (hand, another glass): box only the visible part. Do not guess the hidden extent.
3. **In a hand**: box the vessel only, not the hand.
4. **At the frame edge**: box the visible part if at least about 1/4 of the vessel shows.
5. **Tiny or very blurry**: skip anything under about 10 px tall, or that you cannot tell is a vessel without zooming. Be consistent.
6. **Shelves of stored glassware behind the bar**: box them if you can separate individual glasses; if it is a dense wall of identical glasses, skip that region in all frames of that video. Note which videos you did this for.
7. **Transparent glass on a busy background**: follow the rim and base; it is fine for the box to include background.
8. A frame with no cups gets an empty label file. Keep these: they teach the model what is not a cup.

## Correction workflow
- Delete false boxes first (lamps, bottles, candles are the usual mistakes), then fix sizes, then add missed glasses.
- Check the back of the scene last: small distant glasses are where pre-labels miss most.
- Aim for ~20-40 s per frame. If a frame takes much longer, it is probably worth a note.
