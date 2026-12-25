task_prompt = (
    "Mutate exactly one numerical basis function in an existing GenSO individual. The selected function has the "
    "lowest aggregate absolute decision-rule coefficient among that individual's basis functions, so replace it "
    "with a meaningfully different feature that may improve the generalized decision rule. Preserve the number "
    "of basis functions in the individual. First describe the mutated basis function's mathematical meaning and "
    "main steps in exactly 20 English words and one sentence, enclosed in a single pair of braces. Then provide "
    "the complete mutated numerical basis function as executable Python code. The optimization problem is "
    "described below:\n"
)

current_feature_prompt = (
    "The selected feature currently has the following semantic description and numerical implementation. The "
    "mutation must retain the required function interface but must change the feature's mathematical meaning or "
    "underlying heuristic rather than merely renaming variables or rewriting equivalent expressions:\n"
)

other_prompt = (
    "Follow these mutation-specific requirements strictly:\n"
    "- Generate exactly one replacement numerical basis function.\n"
    "- Preserve non-anticipativity.\n"
    "- At a stage with no observed uncertainty, return 0.0.\n"
    "- Make a substantive mathematical mutation, not a formatting-only, constant-only, or variable-name-only edit.\n"
    "- Do not refer to coefficient values inside the generated function; coefficients are used only to choose which "
    "existing feature is mutated.\n"
    "- Preserve the exact required function name, arguments, scalar output, determinism, domain safety, and library "
    "restrictions.\n"
)
