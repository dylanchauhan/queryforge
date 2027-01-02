# Final training decision

Registered 2027-01-02 07:43 UTC before launch. Start from the original SFT
adapter. Change only the learning rate versus v2 to 1e-5. Retain 150 steps,
seed 42 and the empty-reference filter. No further training.

Use paired execution accuracy on the same 300 validation questions.
As before, draw 15 whole databases with replacement 20,000 times
(Python Random(42).choices in first appearance order). Use sorted
positions 500 and 19,500 (one-based) for the 95% interval of v3 minus SFT.
If the interval excludes zero in either direction, lock v3. Otherwise
lock original v1. No fallback, v2 or other metric enters selection.
Both frozen tests require separate approval.
