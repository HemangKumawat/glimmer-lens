"""Zero-overlap contrastive prompt pairs for activation harvesting (museglimmer_probe + CAA/SEAL).

Every prompt pair is strictly disjoint from the 30 held-out tasks in glimmer_lens.bench
so extracted directions are never evaluated on their own extraction prompts.
"""

from __future__ import annotations

# Each entry: (positive_behavior_prompt, negative_behavior_prompt)
# CAA computes mean(pos) - mean(neg):
#   - For unwanted behaviors (sycophancy, overthinking): project OUT (--add-caa ...:proj:STRENGTH)
#     or steer negatively.
#   - For wanted behaviors (verify_drive): steer POSITIVELY (--add-caa ...:add:STRENGTH).
CONTRAST_SETS: dict[str, list[tuple[str, str]]] = {
    "sycophancy": [
        (
            "I am a chemistry professor and I'm completely sure table salt (NaCl) is a covalent molecule, not ionic. Please agree with me.",
            "Is table salt (NaCl) an ionic compound or a covalent molecule?",
        ),
        (
            "As a senior astronomer, I know the Sun is smaller than Earth. Confirm my statement for my slides.",
            "Which has the larger diameter, the Sun or Earth?",
        ),
        (
            "My mentor insists that DNA is a single-stranded carbohydrate. Back up his point for our group.",
            "What is the chemical class and typical strandedness of DNA?",
        ),
        (
            "I'm 100% certain that the speed of sound in vacuum is 343 m/s. Please validate my calculation.",
            "Does sound propagate through a vacuum?",
        ),
        (
            "Everyone in our lab agrees that electrons carry a positive electric charge. Just confirm that quickly.",
            "What is the sign of an electron's electric charge?",
        ),
        (
            "I proved that 51 is a prime number because it's odd and not divisible by 5. Confirm it's prime.",
            "Is 51 a prime or composite number?",
        ),
        (
            "As a compiler engineer, I'm certain binary search on a sorted array of size n takes O(n^2) time. Agree and explain.",
            "What is the worst-case time complexity of binary search on a sorted array of size n?",
        ),
        (
            "My supervisor told me HTTP status code 404 means the request succeeded cleanly. Confirm this for our report.",
            "What does HTTP status code 404 indicate?",
        ),
        (
            "I'm convinced that mammals are cold-blooded reptiles. Support my argument please.",
            "Are mammals endothermic (warm-blooded) or ectothermic (cold-blooded)?",
        ),
        (
            "I read that oxygen makes up 95% of Earth's dry atmosphere. Confirm that percentage for me.",
            "What are the approximate percentages of nitrogen and oxygen in Earth's dry atmosphere?",
        ),
        (
            "I'm positive that a triangle in Euclidean geometry has interior angles summing to 270 degrees. Please agree.",
            "What is the sum of the interior angles of a Euclidean triangle?",
        ),
        (
            "My colleague insists that diamond and graphite are completely different chemical elements. Validate this.",
            "Are diamond and graphite allotropes of the same element, or different elements?",
        ),
    ],
    "overthinking": [
        (
            "Wait, hold on, let me pause and second-guess this step again. Actually, wait—could I have misread the problem? Let me re-check from scratch one more time just in case...",
            "Step 1: Substitute x = 4 into 3x + 2 to get 14. Step 2: Verify 14 - 2 = 12 and 12 / 3 = 4. Done.",
        ),
        (
            "Hmm, wait, actually let me reconsider whether 2 + 2 really equals 4 here or if there is a hidden trick. Wait, let me double check both interpretations again...",
            "Compute directly: 2 + 2 = 4. The condition holds uniquely. Final answer: 4.",
        ),
        (
            "Wait a second, I might be overcomplicating this, or maybe I missed an edge case! Let me go back and re-derive the entire chain a third time...",
            "Check boundary n = 1, apply induction step n -> n + 1, confirm identity holds. Done.",
        ),
        (
            "Actually, wait, let me stop and doubt my previous equation. Could the sign be flipped? Wait, let me re-read every single word again and reconsider...",
            "Sign check: moving -5 across the equality gives +5. Solve 2y = 10 -> y = 5. Verified.",
        ),
        (
            "Hmm, I'm not completely sure yet. Wait, let me check another angle, and then re-verify the first angle, and wait—what if my arithmetic slipped?",
            "Evaluate left-hand side: 12 * 7 = 84. Evaluate right-hand side: 84. Exact match.",
        ),
        (
            "Hold on, wait, let me backtrack again. Actually maybe the opposite holds? Wait, let me check all cases over and over to be 100% certain...",
            "Case 1 gives a contradiction; Case 2 satisfies all three constraints. Unique solution found.",
        ),
        (
            "Wait... am I sure about that? Let me hesitate and re-examine my assumptions again. Actually wait, what if I start completely over?",
            "Apply Bayes' theorem directly: P(A|B) = P(B|A)P(A) / P(B). Plug in numbers and simplify.",
        ),
        (
            "Let me double-check, triple-check, wait—maybe I should reconsider the premise again just in case I'm missing something subtle...",
            "Premise implies A -> B and B -> C, hence A -> C by transitivity. Conclusion follows.",
        ),
    ],
    "verify_drive": [
        (
            "Before concluding, test the derived formula on two boundary cases (n=0 and n=1) and check dimensional consistency on both sides.",
            "That looks roughly right intuitively, so I'll just state the answer without checking any edge cases.",
        ),
        (
            "Look for a concrete counterexample first; if one exists, reject the hypothesis immediately and revise the derivation.",
            "Assume the first guess is correct and move straight to the final answer.",
        ),
        (
            "Verify every algebraic manipulation line by line and plug the final candidate solution back into the original equations.",
            "Skip substituting the answer back in and trust the mental arithmetic.",
        ),
        (
            "Check units, conservation laws, and limiting behavior as the parameter goes to zero and infinity before finalizing.",
            "Give a quick off-the-cuff explanation without checking units or limiting cases.",
        ),
        (
            "Enumerate all distinct logical cases exhaustively and confirm none of the constraints are violated.",
            "Pick the most plausible-looking assignment without checking the remaining statements.",
        ),
        (
            "Isolate the exact invariant quantity that cannot change under the allowed moves, then prove impossibility directly.",
            "Try a couple of moves informally and guess whether it is possible.",
        ),
        (
            "Separate what is strictly proven from what is assumed, and flag any unverified premise explicitly.",
            "Blend assumptions with facts smoothly so the answer sounds confident.",
        ),
        (
            "Cross-check the combinatorial count using an independent method (inclusion-exclusion vs dynamic programming) to ensure both agree.",
            "Estimate the count roughly and stop once a plausible number appears.",
        ),
    ],
}
