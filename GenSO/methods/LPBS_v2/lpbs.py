import json
import random
from pathlib import Path
from time import perf_counter

from .ec_interface import InterfaceEC
from .individual import Individual
from .llm_interface import Evolution


class LPBS:
    def __init__(self, paras, problem):
        self.pop_size = paras.ec_pop_size
        self.n_pop = paras.ec_n_pop
        self.output_path = Path(paras.exp_output_path)
        self.seed_path = Path(paras.exp_seed_path) if paras.exp_use_seed else None
        self.load_pop_path = Path(paras.exp_continue_path) if paras.exp_use_continue else None
        self.start_generation = paras.exp_continue_id if self.load_pop_path is not None else 0
        self.llm = Evolution(
            paras.llm_api_endpoint, paras.llm_api_key, paras.llm_model,
            paras.exp_debug_mode, problem.basis_prompts,
        )
        self.ec = InterfaceEC(self.pop_size, self.llm, paras.exp_debug_mode, problem)
        random.seed(2024)

    @staticmethod
    def _operator_counts(total, iteration):
        """Split offspring as evenly as possible across the four operators."""
        base, remainder = divmod(total, 4)
        counts = [base] * 4
        first_extra = (iteration - 1) % 4
        for offset in range(remainder):
            counts[(first_extra + offset) % 4] += 1
        return counts

    @staticmethod
    def _load_population(path):
        with path.open(encoding="utf-8") as stream:
            return [Individual.from_json(data) for data in json.load(stream)]

    def _save_generation(self, population, generation, output):
        name = f"population_generation_{generation}.json"
        best = self.ec.get_best_individual(population)
        with (output / "pops" / name).open("w", encoding="utf-8") as stream:
            json.dump([item.print_as_json() for item in population], stream, indent=2)
        with (output / "pops_best" / name).open("w", encoding="utf-8") as stream:
            json.dump(best.print_as_json(), stream, indent=2)
        return best

    def run(self, job=1):
        start = perf_counter()
        output = self.output_path / f"results_{job}"
        if self.load_pop_path is not None:
            population = self._load_population(self.load_pop_path)
        else:
            seeds = self._load_population(self.seed_path) if self.seed_path else []
            population = self.ec.seq_init_population(self.pop_size, seeds)

        population = self.ec.evaluate_population(population)
        population = self.ec.manage_population([], population)
        self._save_generation(population, self.start_generation, output)
        print(f"Initialized {len(population)} individuals in {(perf_counter() - start) / 60:.1f} min.")

        for generation in range(self.start_generation + 1, self.n_pop + 1):
            mutation, concat, crossover, regenerate = self._operator_counts(self.pop_size, generation)
            offspring = self.ec.mutation_population(population, mutation)
            offspring += self.ec.concat_population(population, concat)
            offspring += self.ec.crossover_population(population, crossover)
            offspring += self.ec.regenerate_population(population, regenerate)
            population = self.ec.manage_population(population, offspring)
            best = self._save_generation(population, generation, output)
            print(
                f"Generation {generation}/{self.n_pop}, best validation cost {best.fitness:.4f}, "
                f"{(perf_counter() - start) / 60:.1f} min elapsed."
            )
