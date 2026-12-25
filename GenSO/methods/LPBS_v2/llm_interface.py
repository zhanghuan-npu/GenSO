import ast
import random
import re
from ...llm.interface_api import InterfaceAPI
from .individual import Individual
from .prompts import initial_prompts as ip
from .prompts import mutation_prompts as mp


class Evolution:

    def __init__(self, api_endpoint, api_key, model_LLM, debug_mode, prompts):
        """
        初始化 Evolution 类。

        参数：
            api_endpoint (str): LLM API 地址
            api_key (str): API 密钥
            model_LLM (str): 使用的模型名称
            debug_mode (bool): 调试模式开关
            prompts (object): 提示词对象，提供问题相关描述与函数格式
        """
        # 设置提示接口
        self.prompt_problem_name = prompts.get_problem_name()
        self.prompt_problem_description = prompts.get_problem_description()

        # 设置函数信息
        self.prompt_func_name = prompts.get_func_name()
        self.prompt_func_inputs = prompts.get_func_inputs()
        self.prompt_func_outputs = prompts.get_func_outputs()
        self.prompt_func_signature = prompts.get_func_signature()
        self.prompt_inout_inf = prompts.get_inout_inf()
        self.prompt_func_examples = prompts.get_func_example()
        if len(self.prompt_func_inputs) > 1:
            self.joined_inputs = ", ".join("'" + s + "'" for s in self.prompt_func_inputs)
        else:
            self.joined_inputs = "'" + self.prompt_func_inputs[0] + "'"

        if len(self.prompt_func_outputs) > 1:
            self.joined_outputs = ", ".join("'" + s + "'" for s in self.prompt_func_outputs)
        else:
            self.joined_outputs = "'" + self.prompt_func_outputs[0] + "'"

        # 设置LLM
        self.api_endpoint = api_endpoint
        self.api_key = api_key
        self.model_LLM = model_LLM
        self.debug_mode = debug_mode  # close prompt checking

        self.interface_api = InterfaceAPI(self.api_endpoint, self.api_key, self.model_LLM, self.debug_mode)

    def get_init_prompt(self):
        # 任务描述
        task = f"[Task]: {ip.task_prompt_1} {self.prompt_problem_description} {ip.task_prompt_2}\n"

        # 函数描述
        func = (
            f"[Function I/O]: You should implement a Python function in the format of: \n"
            f"{self.prompt_func_signature} \n"
            f"The function should accept {len(self.prompt_func_inputs)} inputs: {self.joined_inputs}, "
            f"and should return {len(self.prompt_func_outputs)} output: {self.joined_outputs}.\n"
            f"{self.prompt_inout_inf}"
            f"Example Code:\n {self.prompt_func_examples}\n"
        )

        # 补充说明
        other = f"[Requirements]: {ip.other_prompt}\n{ip.output_prompt}\n"

        return task + func + other

    def get_seq_init_prompt(self, descriptions):
        # 任务描述
        task = f"[Task]: {ip.task_prompt_1} {self.prompt_problem_description} {ip.task_prompt_2}\n"

        # 禁止生成
        existing_descriptions = "\n".join(
            f"{index}. {{{description}}}"
            for index, description in enumerate(descriptions, start=1)
        )
        seq = (
            f"[Existing H=1 descriptions]: {ip.task_prompt_3}"
            f"{existing_descriptions}\n"
        )

        # 函数描述
        func = (
            f"[Function I/O]: You should implement a Python function in the format of: \n"
            f"{self.prompt_func_signature} \n"
            f"The function should accept {len(self.prompt_func_inputs)} inputs: {self.joined_inputs}, "
            f"and should return {len(self.prompt_func_outputs)} output: {self.joined_outputs}.\n"
            f"{self.prompt_inout_inf}"
            f"Example Code:\n {self.prompt_func_examples}\n"
        )

        # 补充说明
        other = f"[Requirements]: {ip.other_prompt}\n{ip.output_prompt}\n"

        return task + seq + func + other

    def get_mutation_prompt(self, individual, basis_index):
        description = individual.descriptions[basis_index]
        task = f"[Task]: {mp.task_prompt}{self.prompt_problem_description}\n"
        current_feature = (
            f"[Selected feature]: {mp.current_feature_prompt}"
            f"Description: {{{description}}}\n"
            f"Code:\n{individual.basis_codes[basis_index]}\n"
        )
        func = (
            f"[Function I/O]: You should implement a Python function in the format of: \n"
            f"{self.prompt_func_signature} \n"
            f"The function should accept {len(self.prompt_func_inputs)} inputs: {self.joined_inputs}, "
            f"and should return {len(self.prompt_func_outputs)} output: {self.joined_outputs}.\n"
            f"{self.prompt_inout_inf}"
            f"Example Code:\n {self.prompt_func_examples}\n"
        )
        other = (
            f"[Requirements]: {ip.other_prompt}\n"
            f"{mp.other_prompt}\n"
            f"{ip.output_prompt}\n"
        )
        return task + current_feature + func + other

    def get_repair_prompt(self, individual):
        return (
            "Repair the following numerical basis function for the GenSO decision rule. "
            "Preserve its interface, meaning, and information pattern.\n"
            f"{self.prompt_problem_description}\n{self.prompt_inout_inf}\n"
            f"Expected signature: {self.prompt_func_signature}\n"
            f"Error:\n{individual.traceback_message}\n"
            f"Code:\n{individual.basis_codes[individual.basis_error_index]}\n"
            f"{ip.other_prompt}\nReturn only the corrected Python function."
        )

    @staticmethod
    def _extract_function(candidate, expected_function_name=None):
        """Return one parseable top-level function, trimming trailing prose."""
        candidate = re.sub(
            r"^\s*(?:python\s+)?code\s*:\s*",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()
        if not candidate:
            return None

        lines = candidate.splitlines()
        for end in range(len(lines), 0, -1):
            snippet = "\n".join(lines[:end]).strip()
            if not snippet:
                continue
            try:
                tree = ast.parse(snippet)
            except SyntaxError:
                continue

            functions = [
                node
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if expected_function_name:
                functions = [
                    node
                    for node in functions
                    if node.name == expected_function_name
                ]
            if not functions:
                continue

            return ast.get_source_segment(snippet, functions[0])

        return None

    @staticmethod
    def _normalize_description(description):
        return " ".join(description.split())

    def _extract(self, response, expect_description=False,
                 expected_function_name=None):
        """Extract a semantic description and one validated Python function."""
        if not isinstance(response, str) or not response.strip():
            return None

        response = response.replace("\r\n", "\n").replace("\r", "\n")
        fence_pattern = re.compile(
            r"```[ \t]*(?P<label>[^\n`]*)[ \t]*\n"
            r"(?P<body>[\s\S]*?)```",
            re.IGNORECASE,
        )
        fence_matches = list(fence_pattern.finditer(response))

        selected_code = None
        code_start = None
        inline_description = None

        # Prefer Python-labelled fences, then unlabelled fences, and ignore
        # unrelated labelled blocks until all stronger candidates fail.
        ranked_fences = sorted(
            enumerate(fence_matches),
            key=lambda item: (
                0 if item[1].group("label").strip().lower() in {"python", "py"}
                else 1 if not item[1].group("label").strip()
                else 2,
                item[0],
            ),
        )
        for _, fence in ranked_fences:
            body = fence.group("body")
            candidate_inline_description = None
            leading_description = re.match(
                r"^\s*\{([^{}]+)\}\s*\n+", body, re.DOTALL
            )
            if leading_description:
                candidate_inline_description = leading_description.group(1)
                body = body[leading_description.end():]

            function_code = self._extract_function(
                body, expected_function_name=expected_function_name
            )
            if function_code:
                selected_code = function_code
                code_start = fence.start()
                inline_description = candidate_inline_description
                break

        if selected_code is None:
            if expected_function_name:
                start_pattern = re.compile(
                    rf"^[ \t]*(?:async[ \t]+def|def)[ \t]+"
                    rf"{re.escape(expected_function_name)}[ \t]*\(",
                    re.MULTILINE,
                )
            else:
                start_pattern = re.compile(
                    r"^[ \t]*(?:import[ \t]+|from[ \t]+|async[ \t]+def[ \t]+|"
                    r"def[ \t]+|class[ \t]+|@)",
                    re.MULTILINE,
                )

            start = start_pattern.search(response)
            if start:
                selected_code = self._extract_function(
                    response[start.start():],
                    expected_function_name=expected_function_name,
                )
                code_start = start.start()

        if selected_code is None:
            return None

        description = ""
        if expect_description:
            # Search only before the selected code, excluding earlier fenced
            # blocks, so Python dictionaries cannot be mistaken for a meaning.
            pre_code = response[:code_start]
            pre_code = fence_pattern.sub("", pre_code)
            description_matches = re.findall(
                r"\{([^{}]+)\}", pre_code, re.DOTALL
            )
            if description_matches:
                description = description_matches[0]
            elif inline_description:
                description = inline_description
            if description:
                description = self._normalize_description(description)

        return description, selected_code

    def _get_alg(self, user, temp=1.0, expect_description=False,
                 expected_function_name=None):
        """Call the LLM and extract one description/function pair."""
        response = self.interface_api.get_response(
            user_prompt=user, temperature=temp
        )
        if response is None:
            raise ConnectionError("The LLM API returned no response.")
        return self._extract(
            response,
            expect_description=expect_description,
            expected_function_name=expected_function_name,
        )

    def _generate_individual(self, prompt):
        result = self._get_alg(
            prompt, expect_description=True, expected_function_name=self.prompt_func_name
        )
        if result is None:
            return None
        description, code = result
        return Individual([description], [code])

    def new_individual(self):
        return self._generate_individual(self.get_init_prompt())

    def next_individual_of(self, population):
        descriptions = [
            individual.descriptions[0]
            for individual in population
            if individual.H == 1
        ]
        return self._generate_individual(self.get_seq_init_prompt(descriptions))

    @staticmethod
    def _basis_key(code):
        """Return a formatting-insensitive identity for one basis function."""
        try:
            return ast.dump(ast.parse(code), include_attributes=False)
        except (SyntaxError, TypeError):
            return " ".join(str(code).split())

    @staticmethod
    def _gene_at(individual, index):
        return individual.descriptions[index], individual.basis_codes[index]

    @staticmethod
    def _individual_from_genes(genes):
        return Individual([gene[0] for gene in genes], [gene[1] for gene in genes])

    def mutate_individual(self, parent, basis_index):
        result = self._get_alg(
            self.get_mutation_prompt(parent, basis_index),
            expect_description=True,
            expected_function_name=self.prompt_func_name,
        )
        if result is None:
            return None
        genes = [self._gene_at(parent, index) for index in range(parent.H)]
        genes[basis_index] = result
        return self._individual_from_genes(genes)

    def concat_individuals(self, parents, max_h=10):
        """Concatenate unique basis functions without calling the LLM."""
        genes = []
        seen = set()
        for parent in parents:
            for index in range(parent.H):
                key = self._basis_key(parent.basis_codes[index])
                if key in seen:
                    continue
                genes.append(self._gene_at(parent, index))
                seen.add(key)
                if len(genes) == max_h:
                    return self._individual_from_genes(genes)

        return self._individual_from_genes(genes)

    def crossover_individuals(self, parent_a, parent_b):
        """Swap independently indexed basis functions and return two children."""
        genes_a = [self._gene_at(parent_a, index) for index in range(parent_a.H)]
        genes_b = [self._gene_at(parent_b, index) for index in range(parent_b.H)]
        exchange_size = random.randint(1, min(parent_a.H, parent_b.H))
        indices_a = random.sample(range(parent_a.H), exchange_size)
        indices_b = random.sample(range(parent_b.H), exchange_size)

        selected_a = [genes_a[index] for index in indices_a]
        selected_b = [genes_b[index] for index in indices_b]
        for index, gene in zip(indices_a, selected_b):
            genes_a[index] = gene
        for index, gene in zip(indices_b, selected_a):
            genes_b[index] = gene

        def deduplicate(genes):
            unique_genes = []
            seen = set()
            for gene in genes:
                key = self._basis_key(gene[1])
                if key not in seen:
                    unique_genes.append(gene)
                    seen.add(key)
            return unique_genes

        return (
            self._individual_from_genes(deduplicate(genes_a)),
            self._individual_from_genes(deduplicate(genes_b)),
        )

    def repair(self, individual):
        result = self._get_alg(
            self.get_repair_prompt(individual), expected_function_name=self.prompt_func_name
        )
        if result is None:
            return None
        _, code = result
        individual.basis_codes[individual.basis_error_index] = code
        return individual
