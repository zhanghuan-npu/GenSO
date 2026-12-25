# Task prompt
task_prompt_1 = (
    "Design exactly one candidate basis function for the generalized decision rule in the multistage stochastic "
    "optimization problem below. The function should map the available uncertain input to a single scalar feature "
    "that captures meaningful problem structure and may improve the decision rule. First, describe the new basis "
    "function's mathematical meaning and main steps in exactly 20 words and one sentence. Enclose that description "
    "in a single pair of braces. Then, in the same response, provide the basis function as executable Python code "
    "using the specified interface. The problem is formally described as follows:\n"
)

task_prompt_2 = (
    "The recourse decisions made by the decision rule must maintain non-anticipativity, meaning they can only "
    "use information that is available at the time the decision is made. If no uncertainty has been observed at "
    "that stage, the decision is here-and-now and the function should return 0.0.\n "
)

task_prompt_3 = (
    "The following descriptions cover every existing H=1 individual in the current population. You must generate "
    "a new 20-word description and basis function whose mathematical meaning and underlying heuristic are different "
    "from all of them:\n"
)

# Additional generation requirements
other_prompt = (
    "Follow these requirements strictly:\n"
    "- Generate deterministic code: do not use random values, random seeds, or other external state.\n"
    "- Do not use direct or indirect recursion, and do not define or call auxiliary user-defined functions.\n"
    "- The only permitted libraries are NumPy and math. Do not import or use any other package unless it is "
    "explicitly authorized. Apart from the generated basis function itself, call functions only from NumPy or "
    "math; use Python operators and indexing for all other logic.\n"
    "- Import NumPy only as `import numpy as np` and math only as `import math`. Qualify every NumPy function or "
    "constant with `np.` and every math function or constant with `math.`; do not use `from ... import ...` or "
    "alternative aliases.\n"
    "- Use only the supplied arguments and respect all stated information-availability restrictions. Do not read "
    "files, access the network, launch processes, inspect the runtime environment, or use `eval` or `exec`.\n"
    "- Do not rely on global variables other than the explicitly permitted library namespaces. Any value not "
    "received through the function arguments must be defined locally inside the generated function before use.\n"
    "- Keep the function finite and well-defined over the full input support. Protect division, logarithms, roots, "
    "and other domain-sensitive operations, and avoid numerical overflow or unstable scaling.\n"
    "- Preserve the specified function name, signature, and scalar return format. Do not mutate the inputs or rely "
    "on mutable global state.\n"
    "- Follow the output format specified by the current task. Do not include Markdown fences, explanations, "
    "examples, or any unrequested text."
)

output_prompt = (
    "Return exactly two parts in this order:\n"
    "1. One single-line, exactly 20-word English sentence describing the feature's mathematical meaning and main "
    "steps, enclosed in one pair of braces: `{description}`.\n"
    "2. The complete executable Python function code immediately after the description, without a label or "
    "Markdown fence."
)


def get_function_signature(func_signature, inputs, joined_inputs, outputs, joined_outputs, inout_inf, examples):
    func = (
        f"You should implement a Python function in the format of: \n"
        f"{func_signature} \n"
        f"The function should accept {len(inputs)} inputs: {joined_inputs}, "
        f"and should return {len(outputs)} output: {joined_outputs}.\n"
        f"{inout_inf}"
        f"Example Code:\n {examples}"
    )
    return func
